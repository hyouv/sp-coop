"""On-policy, room-level PPO with independent critic and complete checkpoints."""
from __future__ import annotations
import gc
import json
import os
from pathlib import Path
import random
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from stronghold_rl.model import amp_autocast


TENSOR_KEYS=('cat_ids','cont_feats','valid_mask','type_mask','src_mask','has_src',
             'band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt')
ACTION_KEYS=('a_type','a_src','a_tgt','a_opt')


def training_stage(update,args):
    if update<=args.warmup_updates:return 'critic'
    if update<=args.warmup_updates+args.adapter_updates:return 'adapter'
    return 'full'


def clip_gradients(groups,separate=False):
    """Measure independent branches; optional clipping removes critic/actor coupling."""
    present={name:[p for p in params if p.grad is not None] for name,params in groups.items()}
    norms={name:torch.linalg.vector_norm(torch.stack([p.grad.detach().norm(2) for p in params]),2)
           for name,params in present.items() if params}
    if not norms:raise RuntimeError('Optimizer has no gradients')
    total=torch.linalg.vector_norm(torch.stack(list(norms.values())),2)
    if not torch.isfinite(total):raise FloatingPointError('Nonfinite gradient')
    if separate:
        for params in present.values():
            if params:torch.nn.utils.clip_grad_norm_(params,.5)
    else:
        torch.nn.utils.clip_grad_norm_([p for params in present.values() for p in params],.5)
    return float(total),{name:float(norms[name]) if name in norms else 0. for name in groups}


def advantages(episodes):
    flat=[];adv=[];returns=[]
    for ep in episodes:
        if not ep or not ep[-1]['done']:raise ValueError('Only complete room trajectories are accepted')
        a=np.zeros(len(ep),np.float32);r=np.zeros_like(a)
        gae=mc=next_value=0.
        for i in reversed(range(len(ep))):
            t=ep[i];continuation=0. if t['done'] else 1.
            discount=t['discount']
            delta=t['reward']+discount*next_value*continuation-t['value']
            lam=.95 if t['round_end'] else 1.
            gae=delta+discount*lam*continuation*gae
            mc=t['reward']+discount*continuation*mc
            a[i]=mc-t['value'] if t['a_type'] in (14,16,17) else gae
            r[i]=a[i]+t['value']
            next_value=t['value']
        flat.extend(ep);adv.extend(a);returns.extend(r)
    adv=torch.tensor(np.asarray(adv),dtype=torch.float32)
    adv=(adv-adv.mean())/adv.std().clamp_min(1e-6)
    return flat,adv,torch.tensor(np.asarray(returns),dtype=torch.float32)


def minibatch(flat,indices,adv,returns,device='cuda'):
    rows=[flat[int(i)] for i in indices]
    b={k:torch.stack([t[k] for t in rows]).to(device,non_blocking=True) for k in TENSOR_KEYS}
    b['cat_ids']=b['cat_ids'].long()
    for k in ACTION_KEYS:b[k]=torch.tensor([t[k] for t in rows],dtype=torch.long,device=device)
    b['old_log_prob']=torch.tensor([t['old_log_prob'] for t in rows],device=device)
    b['old_values']=torch.tensor([t['value'] for t in rows],device=device)
    b['advantages']=adv[indices].to(device)
    b['returns']=returns[indices].to(device)
    return b


def save(path,model,optimizer,update,args,best,keep_previous=False):
    payload={'config':model.cfg.to_dict(),'state_dict':model.state_dict(),
             'coop':{'schema':1,'variant':model.variant,'observation_tokens':605,
                     'team_status_schema':2,
                     'actor_private_team_tokens':False,'critic_independent':True},
             'extra':{'update':update,'source_release':'v0.6.1','best_score':best},
             'optimizer':optimizer.state_dict(),'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             'rng':{'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),
                    'numpy':np.random.get_state(),'python':random.getstate()}}
    temp=path.with_suffix('.tmp')
    if keep_previous and path.exists():
        previous=path.with_name('previous_update.pt')
        previous_tmp=previous.with_suffix('.tmp')
        shutil.copy2(path,previous_tmp)
        previous_tmp.replace(previous)
    torch.save(payload,temp);temp.replace(path)


def train(model,catalog,pool,args,metadata,progress,result):
    from .experiment import atomic_json,emit
    groups={'actor':[],'adapter':[],'critic':[]}
    for name,p in model.named_parameters():
        if name.startswith('value_head.'):continue
        key='critic' if name.startswith(('critic_encoder.','critic_head.')) else 'adapter' if name.startswith('team_') else 'actor'
        groups[key].append(p)
    opt=torch.optim.AdamW([{'params':groups['actor'],'lr':args.actor_lr},
                          {'params':groups['adapter'],'lr':args.adapter_lr},
                          {'params':groups['critic'],'lr':args.critic_lr}],weight_decay=.01,eps=1e-5)
    first=1;best=-1.
    if args.resume:
        ckpt=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
        opt.load_state_dict(ckpt['optimizer'])
        first=int(ckpt['extra']['update'])+1;best=float(ckpt['extra'].get('best_score',-1))
        torch.set_rng_state(ckpt['rng']['torch']);torch.cuda.set_rng_state_all(ckpt['rng']['cuda'])
        np.random.set_state(ckpt['rng']['numpy']);random.setstate(ckpt['rng']['python'])
        if args.override_learning_rates:
            for group,lr in zip(opt.param_groups,(args.actor_lr,args.adapter_lr,args.critic_lr)):
                group['lr']=lr
    progress(dict(event='optimizer_configuration',starting_update=first,
        effective_learning_rates={name:group['lr'] for name,group in zip(groups,opt.param_groups)},
        learning_rates_overridden=bool(args.resume and args.override_learning_rates)))
    for update in range(first,args.train_updates+1):
        if (args.output/'stop.request').exists():
            atomic_json(args.output/'status.json',dict(phase='stopped_at_update_boundary',update=update-1,pid=os.getpid()))
            return
        stage=training_stage(update,args)
        model.configure_trainable(stage)
        rng=np.random.default_rng(20261201+update)
        modes=rng.choice(['mode_multi_normal','mode_multi_hard','mode_multi_abyss'],size=args.episodes_per_update,p=[.1,.5,.4])
        cases=[dict(mode=str(mode),seed=100000000+update*1000+i,split='train',update=update) for i,mode in enumerate(modes)]
        progress(dict(event='collecting',update=update,stage=stage,variant=model.variant))
        torch.cuda.reset_peak_memory_stats()
        episodes,results,rollout=pool.collect(model,cases,version=update,temperature=1.,cap=args.prep_cap,
            training=True,bf16=args.bf16,result_callback=result,progress_callback=lambda x:progress(dict(x,update=update,stage=stage)))
        rollout_peak=torch.cuda.max_memory_allocated()/2**30
        flat,adv,ret=advantages(episodes)
        del episodes
        progress(dict(event='optimizing',update=update,stage=stage,transitions=len(flat)))
        training_start=time.perf_counter();metrics=[];diagnostics=[];early=False
        torch.cuda.reset_peak_memory_stats()
        model.train()
        for epoch in range(args.epochs):
            order=torch.randperm(len(flat))
            for start in range(0,len(flat),args.minibatch):
                idx=order[start:start+args.minibatch]
                b=minibatch(flat,idx,adv,ret)
                opt.zero_grad(set_to_none=True)
                with amp_autocast('cuda',args.bf16):
                    out=model.evaluate_batch(b)
                    logratio=out['log_prob']-b['old_log_prob']
                    ratio=logratio.exp()
                    policy=-torch.min(ratio*b['advantages'],ratio.clamp(.8,1.2)*b['advantages']).mean()
                    value=F.mse_loss(out['value'],b['returns'])
                    entropy=(out['type_ent']+out['band_ent']+.5*out['src_ent']+.15*out['tgt_ent']+.15*out['opt_ent']).mean()
                    loss=.5*value if stage=='critic' else policy+.5*value-.002*entropy
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite PPO loss at update {update}')
                loss.backward()
                grad,branch_grads=clip_gradients(groups,args.separate_grad_clips)
                opt.step()
                with torch.no_grad():
                    kl=((ratio-1)-logratio).mean().item()
                    metrics.append([policy.item(),value.item(),entropy.item(),kl,float(grad)])
                    diagnostics.append([branch_grads[k] for k in ('actor','adapter','critic')]+[
                        ((ratio-1).abs()>.2).float().mean().item()])
                if stage!='critic' and kl>.04:
                    early=True;break
            if early:break
        avg=np.mean(metrics,axis=0).tolist()
        diag=np.mean(diagnostics,axis=0).tolist()
        old_values=torch.tensor([t['value'] for t in flat],dtype=torch.float32)
        target_var=ret.var(unbiased=False)
        explained=(1-(ret-old_values).var(unbiased=False)/target_var).item() if target_var>1e-8 else None
        report=dict(event='update',update=update,stage=stage,variant=model.variant,
                    transitions=len(flat),rollout=rollout,policy_loss=avg[0],value_loss=avg[1],entropy=avg[2],
                    approx_kl=avg[3],grad_norm=avg[4],early_stop=early,optimizer_seconds=time.perf_counter()-training_start,
                    peak_cuda_gb=max(rollout_peak,torch.cuda.max_memory_allocated()/2**30),
                    rollout_peak_cuda_gb=rollout_peak,optimizer_peak_cuda_gb=torch.cuda.max_memory_allocated()/2**30,
                    peak_cuda_scope='current_update',
                    effective_learning_rates={name:group['lr'] for name,group in zip(groups,opt.param_groups)},
                    branch_grad_norms=dict(zip(('actor','adapter','critic'),diag[:3])),
                    clip_fraction=diag[3],rollout_explained_variance=explained,
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                    separate_grad_clips=args.separate_grad_clips)
        with (args.output/'updates.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(report)+'\n')
        progress(report)
        save(args.output/'last.pt',model,opt,update,args,best,keep_previous=True)
        if update in (args.warmup_updates,args.warmup_updates+args.adapter_updates) or update%args.eval_every==0:
            save(args.output/f'update_{update:04d}.pt',model,opt,update,args,best)
        del flat,adv,ret,b,out,loss
        gc.collect()
        if update%args.eval_every==0 or update==args.train_updates:
            cases=[dict(mode=mode,seed=2200000+i,split='validation',update=update)
                   for i in range(args.eval_episodes_per_mode) for mode in ('mode_multi_hard','mode_multi_abyss')]
            _,evaluation,stats=pool.collect(model,cases,version=update,temperature=.7,cap=args.prep_cap,
                bf16=False,result_callback=result,progress_callback=lambda x:progress(dict(x,update=update,stage='validation')))
            stats['precision']='float32'
            stats.update(update=update,by_mode={m:{'games':sum(r['mode']==m for r in evaluation),
                'wins':sum(r['victory'] for r in evaluation if r['mode']==m)} for m in ('mode_multi_hard','mode_multi_abyss')})
            atomic_json(args.output/f'validation_{update:04d}.json',stats)
            score=stats['win_rate']
            if score>best:
                best=score;save(args.output/'best.pt',model,opt,update,args,best)
            save(args.output/'last.pt',model,opt,update,args,best)
            progress(dict(event='validation',**stats))
    atomic_json(args.output/'status.json',dict(phase='completed',update=args.train_updates,pid=os.getpid(),best_score=best,time=time.time()))
    emit(dict(event='training_completed',updates=args.train_updates,best_score=best))
