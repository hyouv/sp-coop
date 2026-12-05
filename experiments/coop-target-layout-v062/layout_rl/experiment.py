"""Explicit prepare/check/train commands. No training on import or preparation."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket
import threading
import time
from itertools import count
import numpy as np
import torch
from .runtime import ROOT,WORKSPACE,DATA
from .model import TargetPolicy,PolicyConfig
from .pool import LayoutPool
from .ppo import make_optimizer,update,validate_kl_mode
from .checkpoint import save,load
from .plateau import plateau_status
from stronghold_rl.catalog import get_catalog
from coop_local.experiment import Resources,atomic_json,emit

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def source_check():
    lock=json.loads((ROOT/'source-lock.json').read_text(encoding='utf-8'))
    for name,expected in lock['source_sha256'].items():
        if digest(WORKSPACE/name)!=expected:raise RuntimeError(f'Pinned source changed: {name}')
    return dict(engine_revision='55f528e9fc4872388360ee85e13eca8594856204',source_lock_sha256=digest(ROOT/'source-lock.json'))

def configure(seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def validate_config(cfg):
    validate_kl_mode(cfg)
    if cfg.get('schema')!='target-layout-training/1' or cfg.get('initialization') not in ('random_all','bot600_bc_from_random'):raise ValueError('Unsupported initialization lineage')
    if cfg['training_temperature']!=1 or cfg['break_cycles'] or cfg['cuda_graphs']:raise ValueError('Unsupported sampling or execution change')
    if cfg['model']['dropout']!=0:raise ValueError('PPO probability recomputation requires dropout=0')
    if len(cfg['train_modes'])!=len(cfg['train_probabilities']) or not np.isclose(sum(cfg['train_probabilities']),1):raise ValueError('Invalid training mixture')
    for k in ('workers','min_batch','episodes_per_update','updates','epochs','minibatch','eval_every','eval_episodes_per_mode','prep_cap'):
        if not isinstance(cfg[k],int) or cfg[k]<1:raise ValueError(k)
    if cfg['min_batch']>cfg['workers']:raise ValueError('min_batch exceeds workers')
    if cfg.get('policy_backend','central_gpu') not in ('central_gpu','cpu_local_fp32','gpu_async'):raise ValueError('Unknown policy backend')
    if cfg.get('policy_backend')=='cpu_local_fp32' and cfg['bf16']:raise ValueError('CPU policy and GPU PPO must both use FP32')
    if cfg.get('microbatch',cfg['minibatch'])<1 or cfg['minibatch']%cfg.get('microbatch',cfg['minibatch']):raise ValueError('Microbatch must divide logical minibatch')
    if cfg.get('engine_patch') not in (None,'pegasus-addition-v1'):raise ValueError('Unknown engine correction')
    for name in ('target_kl','target_kl_economy','target_kl_layout'):
        if name in cfg and (not isinstance(cfg[name],(int,float)) or not np.isfinite(cfg[name]) or cfg[name]<=0):raise ValueError(name)
    if cfg.get('run_until_plateau'):
        if not isinstance(cfg.get('plateau_patience'),int) or cfg['plateau_patience']<1:raise ValueError('plateau_patience')
        if cfg.get('plateau_start_update',0)<1 or cfg['plateau_start_update']%cfg['eval_every']:raise ValueError('plateau_start_update')
        if not 0<=cfg.get('plateau_baseline_score',-1)<=1:raise ValueError('plateau_baseline_score')
    if cfg.get('continue_until_stopped') and cfg.get('run_until_plateau'):raise ValueError('Conflicting stopping policies')
    if cfg.get('skip_failed_rooms') and cfg.get('policy_backend')!='gpu_async':raise ValueError('Room recovery requires GPU async collector')
    if 'one_step_lag' in cfg and not isinstance(cfg['one_step_lag'],bool):raise ValueError('one_step_lag')
    if cfg.get('one_step_lag') and cfg.get('policy_backend')!='gpu_async':raise ValueError('one_step_lag requires GPU async collector')
    if 'max_queued_episodes' in cfg and cfg['max_queued_episodes'] is not None:
        if not isinstance(cfg['max_queued_episodes'],int) or cfg['max_queued_episodes']<1:raise ValueError('max_queued_episodes')
    expected=dict(prep_decision=-.0002,round_progress=.03,forced_prep=-.1,victory=1.5,failure=-1.5,hidden_clear=.25,round_discount=.97,round_gae_lambda=.95)
    if cfg.get('ppo_recipe')=='repository-normal-v1':
        expected=dict(prep_decision=-.0005,round_progress=.04,forced_prep=-.25,repeat_state=-.015,
            lp_loss_fraction=-.15,victory=1.5,failure=-1.5,hidden_clear=.5,round_discount=.97,round_gae_lambda=.95)
        if cfg['policy_backend']!='gpu_async':raise ValueError('Repository recipe requires the GPU async collector')
        if cfg['critic_warmup_updates']<0 or cfg['schedule_total_updates']<=cfg['critic_warmup_updates']:raise ValueError('Invalid warmup/schedule')
        if cfg['updates']>cfg['schedule_total_updates']:raise ValueError('Run bound exceeds the fixed schedule horizon')
        if cfg['reference_anneal_updates']<1 or not 0<=cfg['gae_lambda_intra']<=1:raise ValueError('Invalid reference/GAE configuration')
        if cfg['gradient_clip_mode']!='global' or cfg['kl_estimator']!='squared_log_ratio':raise ValueError('Unsupported repository objective')
        if cfg.get('target_kl_layout') is not None or cfg.get('target_kl_economy') is not None:raise ValueError('Repository KL stops on the combined epoch mean')
        if cfg['run_until_plateau'] or cfg['evaluation_temperature']!=0:raise ValueError('Repository recipe requires finite training and greedy evaluation')
        for key in ('actor_lr_end','critic_warmup_lr','critic_lr_min','critic_lr_mult','reference_coefficient'):
            if not np.isfinite(cfg[key]) or cfg[key]<=0:raise ValueError(key)
    elif cfg.get('ppo_recipe') is not None:raise ValueError('Unknown PPO recipe')
    if cfg['reward']!=expected:raise ValueError('Reward changes require an explicit collector/GAE implementation change')
    if cfg.get('credit_assignment'):
        if cfg['credit_assignment']!='seat_shared_room_reward_v1' or cfg.get('local_penalty_divisor')!=4:raise ValueError('Unsupported multiplayer credit/reward scale')
        if cfg.get('minimum_available_ram_gib',0)<=0:raise ValueError('Expected an available-RAM guard')
        if any(not isinstance(n,int) or n<1 for n in cfg.get('early_eval_updates',[])):raise ValueError('Invalid early evaluation schedule')

def prepare(cfg,path,device):
    if cfg['initialization']!='random_all':raise ValueError('Bot initialization must be exported by the BC trainer')
    provenance=source_check();path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    model=TargetPolicy(get_catalog(DATA),PolicyConfig.from_dict(cfg['model']));model.randomize_all();model.to(device)
    optimizer,_=make_optimizer(model,cfg)
    save(path,model,optimizer,cfg,0,None,provenance=provenance)
    report=dict(status='prepared_paused',initialization='random_all',seed=cfg['seed'],checkpoint=str(path.resolve()),sha256=digest(path),
        parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        optimizer_steps=0,training_started=False,host=socket.gethostname(),**provenance)
    atomic_json(path.with_suffix('.json'),report);emit(report)

def source_snapshot(output):
    snapshot=output/'source_snapshot';snapshot.mkdir()
    files=[]
    for folder in ('layout_rl','src','config'):
        files += [p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [ROOT/'source-lock.json',ROOT/'experiment.json']
    hashes={}
    for p in files:
        rel=p.relative_to(ROOT);dest=snapshot/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        hashes[str(rel)]=digest(dest)
    return hashes


def build_inference_model(model,cfg,device):
    from .performance import configure_performance
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if str(device).startswith('cuda') else []):
        inference_model=TargetPolicy(get_catalog(DATA),model.cfg).to(device)
    inference_model.load_state_dict(model.state_dict(),strict=True)
    configure_performance(inference_model,cfg)
    inference_model.requires_grad_(False);inference_model.eval()
    return inference_model


def warmup_compiled_models(model,inference_model,bc_reference,cfg,device):
    from stronghold_rl.model import amp_autocast
    if not str(device).startswith('cuda') or not cfg.get('performance',{}).get('compile_encoder'):return
    bf16=bool(cfg.get('bf16',False))
    for n_tok in (121,133):
        c_w=torch.zeros(32,5*n_tok,12,dtype=torch.int16,device=device)
        f_w=torch.zeros(32,5*n_tok,28,dtype=torch.float32,device=device)
        v_w=torch.ones(32,5*n_tok,dtype=torch.bool,device=device)
        if inference_model is not None:
            inference_model.eval()
            with torch.inference_mode(),amp_autocast(device,bf16):
                _ = inference_model.encode_tokens(c_w,f_w,v_w,compute_value=True)
        if bc_reference is not None:
            bc_reference.eval()
            with torch.no_grad(),amp_autocast(device,bf16):
                _ = bc_reference.encode_tokens(c_w,f_w,v_w,compute_value=False)
        model.train();model.zero_grad(set_to_none=True)
        with amp_autocast(device,bf16):
            h_w=model.encode_tokens(c_w,f_w,v_w,compute_value=True)
            val_w=model.predict_values(h_w[:,1])
        (h_w.sum()+val_w.sum()).backward()
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()


def _iter_lag_cases(cfg,first):
    rng=np.random.default_rng(cfg['seed']+first*1000003)
    idx=0
    while True:
        mode=str(rng.choice(cfg['train_modes'],p=cfg['train_probabilities']))
        yield dict(mode=mode,seed=cfg['train_seed_base']+first*100000+idx,split='train',update=first+idx//cfg['episodes_per_update'])
        idx+=1

def train(cfg,output,checkpoint,device,resume=False,fork=False,reference_best=None):
    provenance=source_check();output=Path(output).resolve();checkpoint=Path(checkpoint).resolve()
    if resume:
        if checkpoint.parent!=output or not (output/'config.json').is_file():raise ValueError('Resume must use a checkpoint in the existing run')
    else:output.mkdir(parents=True,exist_ok=False)
    model,optimizer,groups,payload=load(checkpoint,get_catalog(DATA),device,restore_rng=True)
    oldcfg=payload['training_config']
    # Runtime concurrency and the final update bound may change; optimization semantics may not.
    mutable={'workers','min_batch','batch_ms','updates'}
    if fork:mutable|={'policy_backend','bf16','microbatch','engine_patch','notes','skip_failed_rooms','continue_until_stopped','performance','one_step_lag','max_queued_episodes'}
    if any(oldcfg.get(k)!=v for k,v in cfg.items() if k not in mutable):raise ValueError('Prepared checkpoint configuration differs; prepare a new initialization or use the saved config')
    if fork and resume:raise ValueError('Fork and resume are mutually exclusive')
    if not resume and not fork and payload['extra']['update']!=0:raise ValueError('A new run must begin from its prepared update-0 checkpoint')
    if cfg['initialization']=='bot600_bc_from_random':
        origin=payload.get('provenance',{}).get('bc_origin')
        if not origin or origin.get('rooms')!=600 or not origin.get('completed'):raise ValueError('Missing completed 600-room BC provenance')
        provenance['bc_origin']=origin
    from .performance import configure_performance
    configure_performance(model,cfg)
    first=payload['extra']['update']+1;best=payload['extra']['best_score']
    repository_recipe=cfg.get('ppo_recipe')=='repository-normal-v1'
    bc_reference=None
    if repository_recipe:
        if best is not None:best=tuple(best)
        reference_path=ROOT/cfg['reference_checkpoint']
        if digest(reference_path)!=cfg['reference_sha256']:raise ValueError('Frozen BC reference digest changed')
        # Model construction must not advance the learner's checkpoint RNG stream.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith('cuda') else []):
            ref_payload=torch.load(reference_path,map_location='cpu',weights_only=False)
            bc_reference=TargetPolicy(get_catalog(DATA),PolicyConfig.from_dict(ref_payload['config'])).to(device)
            bc_reference.load_state_dict(ref_payload['state_dict'],strict=True)
            configure_performance(bc_reference,cfg)
            bc_reference.requires_grad_(False);bc_reference.eval()
        provenance['frozen_bc_reference']=dict(path=str(reference_path),sha256=cfg['reference_sha256'])
        del ref_payload
    if fork:
        provenance['performance']=cfg.get('performance',{})
        provenance['fork_origin']=dict(checkpoint=str(checkpoint),sha256=digest(checkpoint),update=first-1,
            previous_provenance=payload.get('provenance'),configuration_changes={k:dict(before=oldcfg.get(k),after=v) for k,v in cfg.items() if oldcfg.get(k)!=v})
        best=None
    if not (cfg.get('run_until_plateau') or cfg.get('continue_until_stopped')) and cfg['updates']<first and not payload['extra'].get('evaluation_pending'):raise ValueError('Requested final update is already complete')
    if not resume:
        provenance['source_snapshot']=source_snapshot(output)
        shutil.copy2(checkpoint,output/'starting_checkpoint.pt')
        shutil.copy2(checkpoint,output/'best.pt')
    else:
        stored=json.loads((output/'config.json').read_text(encoding='utf-8'))
        for name,expected in stored['provenance']['source_snapshot'].items():
            if digest(ROOT/name)!=expected:raise RuntimeError(f'Local source changed since run started: {name}')
        provenance=stored['provenance']
    if resume:
        with (output/'config_history.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(json.loads((output/'config.json').read_text(encoding='utf-8')))+'\n')
    atomic_json(output/'config.json',dict(training=cfg,pid=os.getpid(),host=socket.gethostname(),device=device,
        python=os.sys.version,torch=torch.__version__,started_at=time.time(),checkpoint=str(checkpoint),provenance=provenance))
    progress_lock=threading.Lock()
    def progress(data):
        with progress_lock:
            data=dict(data,pid=os.getpid(),time=time.time());atomic_json(output/'status.json',data)
            with (output/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
            emit(data)
    def result(data):
        with (output/'results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
    def room_error(data):
        with (output/'room_errors.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(data,time=time.time()))+'\n')
        emit(dict(event='room_skipped',worker=data['worker'],case=data['case'],
            discarded_transitions=data['discarded_transitions'],training=data['training'],error=data['error'][-400:]))
    recovery=dict(skip_failed_rooms=True,error_callback=room_error) if cfg.get('skip_failed_rooms') else {}
    def evaluate(pool,number,policy=None):
        cases=[dict(mode=m,seed=cfg['eval_seed']+i,split='validation',update=number)
            for i in range(cfg['eval_episodes_per_mode']) for m in cfg['eval_modes']]
        _,results,stats=pool.collect(model if policy is None else policy,cases,version=number,temperature=cfg['evaluation_temperature'],cap=cfg['prep_cap'],
            training=False,bf16=cfg.get('evaluation_bf16',False),device=device,result_callback=result,progress_callback=lambda x:progress(dict(x,update=number,phase='validation')),**recovery)
        stats.update(requested_by_mode={m:cfg['eval_episodes_per_mode'] for m in cfg['eval_modes']},update=number,precision='bf16' if cfg.get('evaluation_bf16',False) else 'float32',by_mode={m:dict(games=sum(r['mode']==m for r in results),
            wins=sum(r['victory'] for r in results if r['mode']==m),hidden_reached=sum(r['hidden_reached'] for r in results if r['mode']==m),
            hidden_cleared=sum(r['hidden_cleared'] for r in results if r['mode']==m)) for m in cfg['eval_modes']})
        if cfg.get('credit_assignment'):
            from .training_checks import result_diagnostics
            stats['diagnostics']=result_diagnostics(results,cfg)
        atomic_json(output/f'validation_{number:04d}.json',stats);progress(dict(event='validation',**stats))
        if not stats.get('selection_eligible',True):return (-1.,-1.,-1.) if repository_recipe else -1.
        if repository_recipe:
            return (stats['win_rate'],sum(r['hidden_cleared'] for r in results)/max(1,len(cases)),stats['avg_rounds'])
        return stats['win_rate']
    progress(dict(phase='starting',first_update=first,initialization=cfg['initialization'],effective_learning_rates={g['name']:g['lr'] for g in optimizer.param_groups}))
    if cfg.get('engine_patch')=='pegasus-addition-v1':os.environ['ARK_ENGINE_PEGASUS_FIX']='1'
    else:os.environ.pop('ARK_ENGINE_PEGASUS_FIX',None)
    Pool=LayoutPool
    if cfg.get('policy_backend')=='cpu_local_fp32':
        from .cpu_pool import CPUActorPool
        Pool=CPUActorPool
    elif cfg.get('policy_backend')=='gpu_async':
        from .gpu_pool import AsyncGPUPool
        Pool=AsyncGPUPool
    stopped_for_plateau=False;last_number=first-1
    try:
        with Resources(output),Pool(cfg['workers'],team=True,min_batch=cfg['min_batch'],batch_ms=cfg['batch_ms'],trace_dir=output/'layout_actions') as pool:
            if resume and reference_best is not None:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith('cuda') else []):
                    reference,reference_optimizer,_,reference_payload=load(reference_best,get_catalog(DATA),device,restore_rng=False)
                    configure_performance(reference,cfg)
                reference_hash=digest(reference_best)
                best=evaluate(pool,reference_payload['extra']['update'],reference)
                save(output/'best.pt',reference,reference_optimizer,cfg,reference_payload['extra']['update'],best,provenance=provenance)
                atomic_json(output/'reference_recheck.json',dict(checkpoint=str(reference_best),previous_sha256=reference_hash,
                    checkpoint_update=reference_payload['extra']['update'],win_rate=best,policy_backend=cfg.get('policy_backend')))
                del reference,reference_optimizer,reference_payload
                save(output/'last.pt',model,optimizer,cfg,first-1,best,provenance=provenance)
            if fork:
                best=evaluate(pool,first-1);save(output/'best.pt',model,optimizer,cfg,first-1,best,provenance=provenance)
                if reference_best is not None:
                    # Model construction must not consume the resumed learner RNG stream.
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith('cuda') else []):
                        reference,reference_optimizer,_,reference_payload=load(reference_best,get_catalog(DATA),device,restore_rng=False)
                        configure_performance(reference,cfg)
                    score=evaluate(pool,reference_payload['extra']['update'],reference)
                    if repository_recipe and score[0]<0:
                        score=tuple(reference_payload['extra']['best_score'])
                        progress(dict(event='reference_best_retained',reason='Recheck contained simulator errors; retaining previous complete score',score=score))
                    if score>best:
                        best=score;save(output/'best.pt',reference,reference_optimizer,cfg,reference_payload['extra']['update'],best,
                            provenance=dict(provenance,reference_best=dict(path=str(reference_best),sha256=digest(reference_best))))
                    del reference,reference_optimizer,reference_payload
                save(output/'last.pt',model,optimizer,cfg,first-1,best,provenance=provenance)
            if payload['extra'].get('evaluation_pending'):
                number=payload['extra']['update'];score=evaluate(pool,number)
                if best is None or score>best:
                    best=score;save(output/'best.pt',model,optimizer,cfg,number,best,provenance=provenance)
                save(output/'last.pt',model,optimizer,cfg,number,best,provenance=provenance)
            if first==1 and cfg['eval_initial'] and best is None:
                baseline=None
                if cfg.get('baseline_file'):
                    from .training_checks import reusable_baseline
                    baseline=reusable_baseline(cfg,checkpoint)
                if baseline:
                    best=tuple(baseline['score'])
                    atomic_json(output/'validation_0000.json',dict(baseline['stats'],reused_from=cfg['baseline_file']))
                    progress(dict(event='baseline_reused',update=0,score=best,source=cfg['baseline_file']))
                else:best=evaluate(pool,0)
                save(output/'best.pt',model,optimizer,cfg,0,best,provenance=provenance)
                save(output/'last.pt',model,optimizer,cfg,0,best,provenance=provenance)
            selection=plateau_status(output,cfg)
            if selection:
                atomic_json(output/'selection-state.json',selection)
                stopped_for_plateau=selection['stop']
            one_step_lag=bool(cfg.get('one_step_lag'))
            inference_model=None
            if one_step_lag:
                inference_model=build_inference_model(model,cfg,device)
                warmup_compiled_models(model,inference_model,bc_reference,cfg,device)
                def lag_progress(x):
                    if cfg.get('credit_assignment'):x=dict(x,**memory_check(cfg))
                    progress(dict(x,phase='collecting_async'))
                pool.start_continuous(inference_model,_iter_lag_cases(cfg,first),version=first-1,temperature=1.,cap=cfg['prep_cap'],
                    training=True,bf16=cfg['bf16'],device=device,skip_failed_rooms=bool(cfg.get('skip_failed_rooms')),
                    result_callback=result,progress_callback=lag_progress,error_callback=room_error if cfg.get('skip_failed_rooms') else None,
                    max_queued_episodes=cfg.get('max_queued_episodes'))
            try:
                numbers=count(first) if (cfg.get('run_until_plateau') or cfg.get('continue_until_stopped')) else range(first,cfg['updates']+1)
                for number in numbers:
                    if stopped_for_plateau:break
                    if (output/'stop.request').exists():
                        progress(dict(phase='stopped_at_update_boundary',update=number-1));return
                    update_cfg=cfg
                    if repository_recipe:
                        from .repository_ppo import configure_update,reweight_rooms
                        update_cfg=configure_update(model,optimizer,cfg,number)
                    monitored=number<=cfg.get('early_monitor_updates',0)
                    if cfg.get('credit_assignment'):
                        from .training_checks import memory_check,result_diagnostics,parameter_sample,parameter_changes,critic_check
                        memory_check(cfg)
                    before_parameters=parameter_sample(model) if monitored else None
                    progress(dict(phase='collecting',update=number,stage=update_cfg.get('stage','full'),
                        effective_learning_rates={g['name']:g['lr'] for g in optimizer.param_groups}))
                    if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
                    if one_step_lag:
                        episodes,room_results,rollout=pool.take_batch(cfg['episodes_per_update'],target_version=number-1)
                    else:
                        rng=np.random.default_rng(cfg['seed']+number)
                        modes=rng.choice(cfg['train_modes'],size=cfg['episodes_per_update'],p=cfg['train_probabilities'])
                        cases=[dict(mode=str(m),seed=cfg['train_seed_base']+number*1000+i,split='train',update=number) for i,m in enumerate(modes)]
                        def collection_progress(x):
                            if cfg.get('credit_assignment'):x=dict(x,**memory_check(cfg))
                            progress(dict(x,update=number,phase='collecting'))
                        episodes,room_results,rollout=pool.collect(model,cases,version=number,temperature=1.,cap=cfg['prep_cap'],training=True,bf16=cfg['bf16'],device=device,
                            result_callback=result,progress_callback=collection_progress,**recovery)
                    if repository_recipe:reweight_rooms(episodes,room_results,cfg)
                    collection_memory=memory_check(cfg) if cfg.get('credit_assignment') else None
                    if cfg.get('credit_assignment'):rollout['diagnostics']=result_diagnostics(room_results,cfg)
                    progress(dict(phase='optimizing',update=number));start=time.perf_counter()
                    metrics=update(model,optimizer,groups,episodes,update_cfg,device,reference=bc_reference)
                    if one_step_lag:
                        metrics['weight_sync_ms']=pool.sync_weights(model,number,device=device)
                    if monitored:
                        changes=parameter_changes(model,before_parameters)
                        if update_cfg.get('critic_only') and any(changes[k]!=0 for k in ('actor','adapter','layout')):raise RuntimeError('Policy parameters changed during critic-only warmup')
                        if not update_cfg.get('critic_only') and (metrics['grad_actor']<=0 or changes['actor']==0):raise RuntimeError('No actor learning detected in an early full update')
                        metrics['early_checks']=dict(parameter_sample_max_delta=changes,critic_after=critic_check(model,episodes,update_cfg,device),
                            collection_memory=collection_memory,after_update_memory=memory_check(cfg))
                    del episodes
                    metrics.update(update=number,optimizer_seconds=time.perf_counter()-start,rollout=rollout,
                        peak_cuda_gb=torch.cuda.max_memory_allocated()/2**30 if device.startswith('cuda') else 0)
                    with (output/'updates.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(metrics)+'\n')
                    progress(dict(event='update',phase='updated',**metrics))
                    if (output/'last.pt').exists():shutil.copy2(output/'last.pt',output/'previous_update.pt')
                    needs_eval=number%cfg['eval_every']==0 or number in cfg.get('early_eval_updates',[]) or (not cfg.get('run_until_plateau') and number==cfg['updates'])
                    save(output/'last.pt',model,optimizer,cfg,number,best,provenance=provenance,evaluation_pending=needs_eval)
                    if needs_eval:
                        if one_step_lag:
                            pool.pause_continuous()
                            try:
                                eval_workers=min(cfg['workers'],len(cfg['eval_modes'])*cfg['eval_episodes_per_mode'])
                                with Pool(eval_workers,team=True,min_batch=min(cfg['min_batch'],eval_workers),batch_ms=cfg['batch_ms'],trace_dir=output/'layout_actions') as eval_pool:
                                    score=evaluate(eval_pool,number)
                            finally:
                                pool.resume_continuous()
                        else:
                            score=evaluate(pool,number)
                        if best is None or score>best:
                            best=score;save(output/'best.pt',model,optimizer,cfg,number,best,provenance=provenance)
                        save(output/'last.pt',model,optimizer,cfg,number,best,provenance=provenance)
                        save(output/f'update_{number:04d}.pt',model,optimizer,cfg,number,best,provenance=provenance)
                        selection=plateau_status(output,cfg)
                        if selection:
                            atomic_json(output/'selection-state.json',selection);stopped_for_plateau=selection['stop']
                            progress(dict(event='selection',phase='evaluated',update=number,**selection))
                    last_number=number
            finally:
                if one_step_lag:pool.stop_continuous()
        progress(dict(phase='completed_plateau' if stopped_for_plateau else 'completed_paused',update=last_number,best_score=best))
    except BaseException as e:
        progress(dict(phase='failed_paused',error=repr(e),resume_from='last completed checkpoint only'));raise

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','train'])
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'initial/random-full-inventory.pt')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--fork-from-checkpoint',action='store_true')
    parser.add_argument('--reference-best',type=Path)
    parser.add_argument('--updates',type=int)
    args=parser.parse_args()
    if args.config is None and args.resume:
        cfg=json.loads((args.output/'config.json').read_text(encoding='utf-8'))['training']
    else:cfg=json.loads((args.config or ROOT/'config/train.json').read_text(encoding='utf-8'))
    if args.updates is not None:cfg['updates']=args.updates
    validate_config(cfg);configure(cfg['seed'])
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if args.command=='prepare':prepare(cfg,args.output,args.device)
    else:train(cfg,args.output,args.checkpoint,args.device,args.resume,args.fork_from_checkpoint,args.reference_best)

if __name__=='__main__':main()
