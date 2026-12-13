"""PPO for a mixture of economy actions and joint target-formation actions."""
import numpy as np
import torch
from torch.nn import functional as F
from . import runtime
from coop_local.train import advantages
from .observation import pack_observations,pad_pointer_mask

MASK_KEYS=('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt')
ACTION_KEYS=('a_type','a_src','a_tgt','a_opt')


def kl_limits(cfg):
    return {kind:cfg.get('target_kl_'+kind,cfg['target_kl']) for kind in ('economy','layout')}


def kl_exceeded(values,cfg):
    limits=kl_limits(cfg)
    return any(value>limits[kind] for kind,value in values.items())


class EpochPolicyStats:
    """Sample-weighted branch statistics over a complete pass of the rollout.

    Measurements are made before each minibatch update, as in strong-latest.
    They are not a fresh evaluation of the final epoch parameters. Joint layout
    probabilities remain joint; only the monitoring/early-stop boundary changes.
    """
    def __init__(self):
        self.kl_sums={};self.clip_sums={};self.counts={};self.minibatches=0

    def add(self,kl_sums,clip_sums,counts):
        self.minibatches+=1
        for kind,n in counts.items():
            if n<1:continue
            self.counts[kind]=self.counts.get(kind,0)+n
            self.kl_sums[kind]=self.kl_sums.get(kind,0.)+kl_sums[kind]
            self.clip_sums[kind]=self.clip_sums.get(kind,0.)+clip_sums[kind]

    def finish(self,number,cfg):
        kl={k:self.kl_sums[k]/n for k,n in self.counts.items()}
        clip={k:self.clip_sums[k]/n for k,n in self.counts.items()}
        exceeded=kl_exceeded(kl,cfg)
        return dict(epoch=number,samples=sum(self.counts.values()),minibatches=self.minibatches,
            branch_counts=dict(self.counts),kl=kl,clip_fraction=clip,threshold_exceeded=exceeded,
            stop_before_next_epoch=exceeded and number<cfg['epochs'])


def epoch_stop_fields(epochs,flat_size,cfg):
    stopped=epochs[-1]['stop_before_next_epoch']
    return dict(kl_stop_mode='epoch',epochs_completed=len(epochs),epochs_planned=cfg['epochs'],
        samples_processed=sum(e['samples'] for e in epochs),
        data_passes=sum(e['samples'] for e in epochs)/flat_size,epoch_statistics=epochs,
        early_stop=stopped,early_stop_trigger_kl=epochs[-1]['kl'] if stopped else None,
        early_stop_trigger_clip_fraction=epochs[-1]['clip_fraction'] if stopped else None,
        kl_limits=kl_limits(cfg))


def validate_kl_mode(cfg):
    if cfg.get('kl_stop_mode','epoch')!='epoch':raise ValueError('Only complete-epoch KL stopping is supported')


def parameter_groups(model,rates):
    groups={name:[] for name in ('actor','adapter','critic','layout')}
    for name,p in model.named_parameters():
        if name.startswith('value_head.'):continue
        group='layout' if name.startswith('layout_') else 'critic' if name.startswith(('critic_encoder.','critic_own_proj.','critic_team_proj.','critic_head.','critic_personal.')) else 'adapter' if name.startswith('team_') else 'actor'
        groups[group].append(p)
    return groups,[dict(params=params,lr=rates[name],name=name) for name,params in groups.items()]

def make_optimizer(model,cfg):
    groups,parameters=parameter_groups(model,cfg['learning_rates'])
    optimizer=torch.optim.AdamW(parameters,weight_decay=cfg['weight_decay'],eps=cfg['optimizer_eps'])
    if cfg.get('coop_aux'):
        from .aux_objective import build_heads
        # Sidecar heads share the optimizer, without changing deployable policy keys.
        with torch.random.fork_rng(devices=[]):
            optimizer.coop_heads=build_heads(model,next(model.parameters()).device)
        groups['coop_heads']=list(optimizer.coop_heads.parameters())
        optimizer.add_param_group(dict(params=groups['coop_heads'],name='coop_heads',
                                       lr=cfg['coop_aux']['lr'],weight_decay=0.))
    return optimizer,groups

def evaluate_rows(model,rows,device):
    outputs={}
    for kind in ('economy','layout'):
        indices=[i for i,r in enumerate(rows) if r['kind']==kind]
        if not indices:continue
        selected=[rows[i] for i in indices]
        packed=pack_observations([tuple(r[k] for k in ('cat_ids','cont_feats','valid_mask')) for r in selected])
        tensors={k:v.to(device) for k,v in zip(('cat_ids','cont_feats','valid_mask'),packed)}
        n=packed[0].shape[1]//5
        tensors['cat_ids']=tensors['cat_ids'].long()
        if kind=='layout':out=model.evaluate_layout(tensors['cat_ids'],tensors['cont_feats'],tensors['valid_mask'],[r['layout'] for r in selected])
        else:
            tensors.update({k:torch.stack([pad_pointer_mask(r[k],n) if k in ('src_mask','tgt_mask') else r[k] for r in selected]).to(device) for k in MASK_KEYS})
            tensors.update({k:torch.tensor([r[k] for r in selected],device=device) for k in ACTION_KEYS})
            out=model.evaluate_batch(tensors)
            out['entropy']=out['type_ent']+out['band_ent']+.5*out['src_ent']+.15*out['tgt_ent']+.15*out['opt_ent']
        for j,i in enumerate(indices):outputs[i]={k:out[k][j] for k in ('log_prob','entropy','value')}
    return {k:torch.stack([outputs[i][k] for i in range(len(rows))]) for k in ('log_prob','entropy','value')}

def objective(out,old_lp,old_value,adv,returns,cfg):
    logratio=out['log_prob']-old_lp
    ratio=logratio.exp()
    if not torch.isfinite(logratio).all() or not torch.isfinite(ratio).all():raise FloatingPointError('Nonfinite PPO ratio')
    eps=cfg['clip_epsilon']
    policy=-torch.minimum(ratio*adv,ratio.clamp(1-eps,1+eps)*adv).mean()
    value=F.mse_loss(out['value'],returns)
    entropy=out['entropy'].mean()
    loss=policy+cfg['value_coefficient']*value-cfg['entropy_coefficient']*entropy
    kl=((ratio-1)-logratio)
    return loss,dict(policy=policy,value=value,entropy=entropy,kl=kl,clip_fraction=(ratio.sub(1).abs()>eps).float().mean())

def update(model,optimizer,groups,episodes,cfg,device='cuda',reference=None,replay_buffer=None,room_results=None):
    if cfg.get('ppo_recipe')=='repository-normal-v1':
        from .repository_ppo import update as repository_update
        return repository_update(model,optimizer,groups,episodes,cfg,device,reference,replay_buffer=replay_buffer,room_results=room_results)
    validate_kl_mode(cfg)
    if cfg.get('prepared_ppo') or cfg.get('microbatch',cfg['minibatch'])<cfg['minibatch']:
        return microbatched_update(model,optimizer,groups,episodes,cfg,device)
    from stronghold_rl.model import amp_autocast
    flat,adv,returns=advantages(episodes)
    if not flat:raise ValueError('No complete trajectories')
    model.train();metrics=[];epoch_statistics=[]
    for epoch in range(cfg['epochs']):
        epoch_stats=EpochPolicyStats()
        for start in range(0,len(flat),cfg['minibatch']):
            if start==0:order=torch.randperm(len(flat))
            idx=order[start:start+cfg['minibatch']]
            rows=[flat[int(i)] for i in idx]
            old=torch.tensor([r['old_log_prob'] for r in rows],device=device)
            old_value=torch.tensor([r['value'] for r in rows],device=device)
            optimizer.zero_grad(set_to_none=True)
            with amp_autocast(device,cfg['bf16']):
                out=evaluate_rows(model,rows,device)
                loss,info=objective(out,old,old_value,adv[idx].to(device),returns[idx].to(device),cfg)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO loss')
            clipped=((out['log_prob'].detach()-old).exp().sub(1).abs()>cfg['clip_epsilon']).float()
            sums={};clips={};counts={}
            for kind in ('economy','layout'):
                mask=torch.tensor([r['kind']==kind for r in rows],device=device)
                n=sum(r['kind']==kind for r in rows)
                if n:
                    sums[kind]=float(info['kl'][mask].sum().detach());clips[kind]=float(clipped[mask].sum());counts[kind]=n
            kind_kl={k:sums[k]/counts[k] for k in counts};kind_clip={k:clips[k]/counts[k] for k in counts}
            loss.backward()
            norms={}
            for name,params in groups.items():
                norm=torch.nn.utils.clip_grad_norm_(params,cfg['max_grad_norm'],error_if_nonfinite=True)
                norms[name]=float(norm)
            optimizer.step()
            epoch_stats.add(sums,clips,counts)
            metrics.append(dict(loss=float(loss),policy=float(info['policy']),value=float(info['value']),
                entropy=float(info['entropy']),kl=float(info['kl'].mean()),clip_fraction=float(info['clip_fraction']),
                **{f'kl_{k}':v for k,v in kind_kl.items()},**{f'clip_fraction_{k}':v for k,v in kind_clip.items()},**{f'grad_{k}':v for k,v in norms.items()}))
        record=epoch_stats.finish(epoch+1,cfg);epoch_statistics.append(record)
        if record['stop_before_next_epoch']:break
    optimizer.zero_grad(set_to_none=True)
    if not metrics:raise RuntimeError('PPO applied no optimizer steps')
    summary={k:float(np.mean([m[k] for m in metrics if k in m])) for k in set().union(*(m.keys() for m in metrics))}
    variance=returns.var(unbiased=False)
    old_values=torch.tensor([r['value'] for r in flat])
    summary.update(transitions=len(flat),economy_actions=sum(r['kind']=='economy' for r in flat),
        layout_actions=sum(r['kind']=='layout' for r in flat),optimizer_steps=len(metrics),
        **epoch_stop_fields(epoch_statistics,len(flat),cfg),
        explained_variance=float(1-(returns-old_values).var(unbiased=False)/variance) if variance>1e-8 else None)
    return summary


_COPY_STREAMS={}


def microbatched_update(model,optimizer,groups,episodes,cfg,device='cuda'):
    """Logical Adam steps with bounded activations and complete-epoch branch KL."""
    validate_kl_mode(cfg)
    from .bc_batches import CudaBatchPrefetch,prepare_batch,evaluate_prepared
    from stronghold_rl.model import amp_autocast
    flat,adv,returns=advantages(episodes)
    if not flat:raise ValueError('No complete trajectories')
    # The shared batch preparer also serves BC; its returns field is unused by this PPO objective.
    prepared_rows=[dict(r,returns=float(returns[i])) for i,r in enumerate(flat)]
    model.train();metrics=[];epoch_statistics=[];first_consistency=None
    stream=None
    if device.startswith('cuda'):
        if device not in _COPY_STREAMS:_COPY_STREAMS[device]=torch.cuda.Stream(device=device)
        stream=_COPY_STREAMS[device]
    for epoch in range(cfg['epochs']):
        epoch_stats=EpochPolicyStats()
        order=torch.randperm(len(flat))
        for start in range(0,len(flat),cfg['minibatch']):
            idx=order[start:start+cfg['minibatch']];rows=[flat[int(i)] for i in idx];count=len(rows)
            optimizer.zero_grad(set_to_none=True);parts=[];branch_sums={};branch_counts={};branch_clips={};max_delta=0.
            prefetch=CudaBatchPrefetch(prepared_rows,idx,batch_size=cfg['microbatch'],device=device,copy_stream=stream) if stream else None
            try:
                for offset in range(0,count,cfg['microbatch']):
                    subidx=idx[offset:offset+cfg['microbatch']];subrows=rows[offset:offset+cfg['microbatch']]
                    batch=next(prefetch) if prefetch else prepare_batch([prepared_rows[int(i)] for i in subidx])
                    old=torch.tensor([r['old_log_prob'] for r in subrows],device=device)
                    old_value=torch.tensor([r['value'] for r in subrows],device=device)
                    with amp_autocast(device,cfg['bf16']):
                        out=evaluate_prepared(model,batch)
                        loss,info=objective(out,old,old_value,adv[subidx].to(device),returns[subidx].to(device),cfg)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PPO microbatch loss')
                    if not metrics:max_delta=max(max_delta,float((out['log_prob'].detach()-old).abs().max()))
                    clipped=((out['log_prob'].detach()-old).exp().sub(1).abs()>cfg['clip_epsilon']).float()
                    for kind in ('economy','layout'):
                        mask=torch.tensor([r['kind']==kind for r in subrows],device=device)
                        n=sum(r['kind']==kind for r in subrows)
                        if n:
                            branch_sums[kind]=branch_sums.get(kind,0.)+float(info['kl'][mask].sum().detach())
                            branch_counts[kind]=branch_counts.get(kind,0)+n
                            branch_clips[kind]=branch_clips.get(kind,0.)+float(clipped[mask].sum())
                    weight=len(subrows)/count
                    parts.append({k:float(v.detach().mean())*weight for k,v in dict(loss=loss,**info).items()})
                    (loss*weight).backward()
                    del loss,out,info,batch
            except BaseException:
                optimizer.zero_grad(set_to_none=True);raise
            finally:
                if prefetch:prefetch.close()
            kind_kl={k:branch_sums[k]/branch_counts[k] for k in branch_sums}
            kind_clip={k:branch_clips[k]/branch_counts[k] for k in branch_clips}
            if not metrics:
                first_consistency=dict(max_abs_log_probability_delta=max_delta,branch_kl=kind_kl)
                if cfg.get('policy_backend')=='cpu_local_fp32' and (max_delta>.01 or max(kind_kl.values())>1e-4):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(f'CPU/GPU rollout probability mismatch: {first_consistency}')
            norms={name:float(torch.nn.utils.clip_grad_norm_(params,cfg['max_grad_norm'],error_if_nonfinite=True)) for name,params in groups.items()}
            optimizer.step()
            epoch_stats.add(branch_sums,branch_clips,branch_counts)
            info={k:sum(p[k] for p in parts) for k in parts[0]}
            metrics.append(dict(info,**{f'kl_{k}':v for k,v in kind_kl.items()},**{f'clip_fraction_{k}':v for k,v in kind_clip.items()},**{f'grad_{k}':v for k,v in norms.items()}))
        record=epoch_stats.finish(epoch+1,cfg);epoch_statistics.append(record)
        if record['stop_before_next_epoch']:break
    optimizer.zero_grad(set_to_none=True)
    if not metrics:raise RuntimeError('PPO applied no optimizer steps')
    summary={k:float(np.mean([m[k] for m in metrics if k in m])) for k in set().union(*(m.keys() for m in metrics))}
    variance=returns.var(unbiased=False);old_values=torch.tensor([r['value'] for r in flat])
    summary.update(transitions=len(flat),economy_actions=sum(r['kind']=='economy' for r in flat),layout_actions=sum(r['kind']=='layout' for r in flat),
        optimizer_steps=len(metrics),logical_minibatch=cfg['minibatch'],microbatch=cfg['microbatch'],
        **epoch_stop_fields(epoch_statistics,len(flat),cfg),
        layout_entities_mean=float(np.mean([len(r['layout']['choices']) for r in flat if r['kind']=='layout'])) if any(r['kind']=='layout' for r in flat) else 0.,
        first_minibatch_consistency=first_consistency,
        explained_variance=float(1-(returns-old_values).var(unbiased=False)/variance) if variance>1e-8 else None)
    return summary
