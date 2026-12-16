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
import time
from itertools import count
import numpy as np
import torch
from .runtime import ROOT,WORKSPACE,DATA
from .seat_credit import MODE_V3
from .model import TargetPolicy,PolicyConfig
from .pool import LayoutPool
from .ppo import make_optimizer,update,validate_kl_mode
from .checkpoint import save,load
from .plateau import plateau_status
from .solo_curriculum import get_catalog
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
    if cfg.get('schema')!='target-layout-training/1' or cfg.get('initialization') not in ('random_all','bot600_bc_from_random','distill_abcd_from_a_normal'):raise ValueError('Unsupported initialization lineage')
    if cfg.get('model_variant','team') not in ('team','solo'):raise ValueError('Unsupported model_variant')
    if cfg.get('route_force_prob') is not None:
        rfp=cfg['route_force_prob']
        if not isinstance(rfp,(int,float)) or not np.isfinite(rfp) or rfp<0 or rfp>1:raise ValueError('route_force_prob')
    for k in ('ban_bands','ban_bonds','route_bands'):
        if cfg.get(k) is not None:
            if not isinstance(cfg[k],list) or any(not isinstance(x,str) or not x.strip() for x in cfg[k]):raise ValueError(k)
    if cfg['training_temperature']!=1 or cfg['break_cycles'] or cfg['cuda_graphs']:raise ValueError('Unsupported sampling or execution change')
    if cfg['model']['dropout']!=0:raise ValueError('PPO probability recomputation requires dropout=0')
    if len(cfg['train_modes'])!=len(cfg['train_probabilities']) or any(not np.isfinite(p) or p<0 for p in cfg['train_probabilities']) or not np.isclose(sum(cfg['train_probabilities']),1):raise ValueError('Invalid training mixture')
    if cfg.get('train_probabilities_end') is not None:
        end_p=cfg['train_probabilities_end']
        if len(end_p)!=len(cfg['train_modes']) or any(not np.isfinite(p) or p<0 for p in end_p) or not np.isclose(sum(end_p),1):raise ValueError('Invalid training end mixture')
    if cfg.get('train_probabilities_anneal_updates') is not None:
        if not isinstance(cfg['train_probabilities_anneal_updates'],int) or cfg['train_probabilities_anneal_updates']<1:raise ValueError('train_probabilities_anneal_updates')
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
        if cfg.get('layout_ppo_mode') not in (None,'sequence','per_operator'):raise ValueError('layout_ppo_mode')
        if cfg.get('layout_policy_weight') is not None and (not np.isfinite(cfg['layout_policy_weight']) or cfg['layout_policy_weight']<=0):raise ValueError('layout_policy_weight')
        for k in ('hard_win_policy_weight','hard_boss_policy_weight'):
            if cfg.get(k) is not None and (not isinstance(cfg[k],(int,float)) or not np.isfinite(cfg[k]) or cfg[k]<1):raise ValueError(k)
        if cfg.get('adv_norm_mode') not in (None,'global','per_mode','per_mode_band'):raise ValueError('adv_norm_mode')
        if cfg.get('reference_anchor_mode') not in (None,'l2','asymmetric_huber','sampled_kl'):raise ValueError('reference_anchor_mode')
        if cfg.get('opening_return_mode') not in (None,'mc','gae'):raise ValueError('opening_return_mode')
        for k in ('opening_entropy_coefficient','opening_entropy_coefficient_end'):
            if cfg.get(k) is not None and (not isinstance(cfg[k],(int,float)) or not np.isfinite(cfg[k]) or cfg[k]<0):raise ValueError(k)
        if cfg.get('aux_coefficient') is not None and (not isinstance(cfg['aux_coefficient'],(int,float)) or not np.isfinite(cfg['aux_coefficient']) or cfg['aux_coefficient']<0):raise ValueError('aux_coefficient')
        if cfg['run_until_plateau'] or cfg['evaluation_temperature']!=0:raise ValueError('Repository recipe requires finite training and greedy evaluation')
        for key in ('actor_lr_end','critic_warmup_lr','critic_lr_min','critic_lr_mult'):
            if not np.isfinite(cfg[key]) or cfg[key]<=0:raise ValueError(key)
        if not np.isfinite(cfg['reference_coefficient']) or cfg['reference_coefficient']<0:raise ValueError('reference_coefficient')
        if cfg.get('reference_coefficient_end') is not None and (not isinstance(cfg['reference_coefficient_end'],(int,float)) or not np.isfinite(cfg['reference_coefficient_end']) or cfg['reference_coefficient_end']<0):raise ValueError('reference_coefficient_end')
    elif cfg.get('ppo_recipe') is not None:raise ValueError('Unknown PPO recipe')
    optional_reward={'late_round_progress','late_round_start','boss_damage','lp_loss_start_round'} if cfg.get('ppo_recipe')=='repository-normal-v1' else set()
    if cfg.get('credit_assignment') == MODE_V3:
        if (cfg.get('ppo_recipe') != 'repository-normal-v1' or cfg['policy_backend'] != 'gpu_async'
                or cfg.get('model_variant','team') != 'team' or cfg.get('opening_return_mode') != 'gae'
                or (cfg.get('win_replay') or {}).get('enabled') or 'own_lp_weight' in cfg):
            raise ValueError('Round team/personal GAE requires on-policy team rollouts and independent LP coefficients')
        expected.update(prep_decision=0.,round_progress=.03,late_round_progress=.05,
                        lp_loss_fraction=-.10,personal_lp_loss_fraction=-.30)
        if 'death_base' in cfg['reward']:
            expected.update(death_base=-.20,death_per_round=-.05,death_cap=-.50)
        if any(cfg.get(k,1.)!=1. for k in ('hard_win_policy_weight','hard_boss_policy_weight')):
            raise ValueError('Outcome weighting is disabled for round team/personal GAE')
    if 'allowed_bands' in cfg:
        allowed=cfg['allowed_bands']
        if (not isinstance(allowed,list) or len(allowed)!=4 or
                any(not isinstance(b,str) for b in allowed) or len(set(allowed))!=4 or
                not set(allowed)<=json.loads((DATA/'bands.json').read_text()).keys() or
                cfg.get('ban_bands') or cfg.get('route_force_prob')):
            raise ValueError('Expected four distinct allowed bands without conflicting draft rules')
    if 'critic_epochs' in cfg:
        if (not cfg.get('coop_aux') or type(cfg['critic_epochs']) is not int
                or not 1 <= cfg['critic_epochs'] <= cfg['epochs']):
            raise ValueError('critic_epochs must be within the joint PPO epoch count')
    if cfg.get('coop_aux'):
        joint=cfg['coop_aux']
        if (cfg.get('credit_assignment')!=MODE_V3 or cfg.get('seat_sync_interval') or
                cfg.get('paired_win_weight') or cfg['critic_warmup_updates'] or cfg['aux_coefficient'] or
                cfg['reference_anchor_mode']!='sampled_kl' or cfg['reference_coefficient']<=0 or
                any(not np.isfinite(joint[k]) or joint[k]<=0 for k in ('coefficient','lr'))):
            raise ValueError('Cooperative auxiliary PPO requires joint team training and a frozen KL anchor')
    if 'seat_sync_interval' in cfg:
        if (type(cfg['seat_sync_interval']) is not int or cfg['seat_sync_interval']<1
                or cfg.get('credit_assignment')!=MODE_V3 or cfg['critic_warmup_updates']!=0
                or cfg.get('paired_win_weight') or cfg.get('initialization')!='distill_abcd_from_a_normal'):
            raise ValueError('Seat rotation requires calibrated round critics without paired rollouts')
    if 'paired_win_weight' in cfg:
        if (cfg.get('credit_assignment') != MODE_V3 or cfg['critic_warmup_updates'] != 0
                or not 0 < cfg['paired_win_weight'] <= 1 or not cfg.get('reference_sha256')
                or not cfg.get('reference_checkpoint')):
            raise ValueError('Paired training needs a frozen expert and calibrated round critics')
    rw=cfg['reward']
    if any(rw.get(k)!=v for k,v in expected.items()) or any(k not in expected and k not in optional_reward for k in rw):
        raise ValueError('Reward changes require an explicit collector/GAE implementation change')
    for k in ('late_round_progress','boss_damage'):
        if k in rw and (not isinstance(rw[k],(int,float)) or not np.isfinite(rw[k]) or rw[k]<0):raise ValueError(k)
    if 'late_round_start' in rw and (not isinstance(rw['late_round_start'],int) or not 1<=rw['late_round_start']<=14):raise ValueError('late_round_start')
    if 'lp_loss_start_round' in rw and (not isinstance(rw['lp_loss_start_round'],int) or not 1<=rw['lp_loss_start_round']<=15):raise ValueError('lp_loss_start_round')
    if cfg.get('win_replay') is not None:
        wr=cfg['win_replay']
        if not isinstance(wr,dict):raise ValueError('win_replay must be a dict')
        if wr.get('enabled'):
            if not isinstance(wr.get('capacity',64),int) or wr.get('capacity',64)<1:raise ValueError('win_replay.capacity')
            if not isinstance(wr.get('steps_per_update',2),int) or wr.get('steps_per_update',2)<1:raise ValueError('win_replay.steps_per_update')
            if not isinstance(wr.get('batch_size',1024),int) or wr.get('batch_size',1024)<1:raise ValueError('win_replay.batch_size')
            if not isinstance(wr.get('min_episodes',1),int) or wr.get('min_episodes',1)<1:raise ValueError('win_replay.min_episodes')
            coef=wr.get('coefficient',0.25)
            if not isinstance(coef,(int,float)) or not np.isfinite(coef) or coef<0:raise ValueError('win_replay.coefficient')
            mbd=wr.get('min_boss_damage')
            if mbd is not None and (not isinstance(mbd,(int,float)) or not np.isfinite(mbd) or not 0<=mbd<=1):raise ValueError('win_replay.min_boss_damage')
    if cfg.get('credit_assignment'):
        ca=cfg['credit_assignment']
        if ca=='seat_shared_room_reward_v1':
            if cfg.get('local_penalty_divisor')!=4:raise ValueError('Unsupported multiplayer credit/reward scale')
        elif ca in ('seat_local_plus_team_reward_v2', MODE_V3):
            if cfg.get('local_penalty_divisor',1)!=1:raise ValueError('seat_local_plus_team_reward_v2 requires local_penalty_divisor=1')
            own_lp_weight=cfg.get('own_lp_weight',0.5)
            if not isinstance(own_lp_weight,(int,float)) or not np.isfinite(own_lp_weight) or not 0<=own_lp_weight<=1:
                raise ValueError('own_lp_weight')
        else:raise ValueError('Unsupported multiplayer credit/reward scale')
        if cfg.get('minimum_available_ram_gib',0)<=0:raise ValueError('Expected an available-RAM guard')
        if any(not isinstance(n,int) or n<1 for n in cfg.get('early_eval_updates',[])):raise ValueError('Invalid early evaluation schedule')

def prepare(cfg,path,device):
    if cfg['initialization']!='random_all':raise ValueError('Bot initialization must be exported by the BC trainer')
    provenance=source_check();path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    model=TargetPolicy(get_catalog(DATA),PolicyConfig.from_dict(cfg['model']),variant=cfg.get('model_variant','team'))
    if cfg.get('credit_assignment') == MODE_V3:model.enable_personal_critic()
    model.randomize_all();model.to(device)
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

def evaluation_due(cfg,number):
    return (number % cfg['eval_every'] == 0 or number in cfg.get('early_eval_updates',[])
            or (not cfg.get('run_until_plateau') and number == cfg['updates']))


def train(cfg,output,checkpoint,device,resume=False,fork=False,reference_best=None,warm_restart=False):
    from contextlib import nullcontext
    from .dist_utils import (is_dist,get_rank,get_world_size,is_main_process,barrier,
        broadcast_model,broadcast_bool,all_gather_object,all_reduce_scalar,merge_rollout_stats)
    ddp=is_dist();rank=get_rank();world_size=get_world_size();is_main=is_main_process()
    provenance=source_check();output=Path(output).resolve();checkpoint=Path(checkpoint).resolve()
    if sum(bool(x) for x in (resume,fork,warm_restart))>1:raise ValueError('Resume, fork, and warm-restart are mutually exclusive')
    joint=cfg.get('coop_aux')
    if joint and (ddp or not (warm_restart or resume) or reference_best is not None):
        raise ValueError('Cooperative auxiliary PPO requires single-process warm start or resume')
    if joint and warm_restart and digest(checkpoint)!=joint['source_sha256']:
        raise ValueError('Auxiliary source checkpoint digest changed')
    if cfg.get('seat_sync_interval') and (not (warm_restart or resume) or reference_best is not None):
        raise ValueError('Seat rotation requires a warm restart or its own resume checkpoint')
    if warm_restart and cfg.get('critic_initialization')=='zero_output_after_bc':
        raise ValueError('Warm restart must preserve trained critic weights; remove critic_initialization=zero_output_after_bc')
    if resume:
        if checkpoint.parent!=output or not (output/'config.json').is_file():raise ValueError('Resume must use a checkpoint in the existing run')
    elif is_main:
        output.mkdir(parents=True,exist_ok=False)
    barrier()
    if warm_restart:
        model,optimizer,groups,payload=load(checkpoint,get_catalog(DATA),device,restore_rng=False,load_optimizer=False,optimizer_cfg=cfg,variant=cfg.get('model_variant'))
    else:
        model,optimizer,groups,payload=load(checkpoint,get_catalog(DATA),device,restore_rng=True,variant=cfg.get('model_variant') if fork else None)
    broadcast_model(model,src=0)
    oldcfg=payload['training_config']
    if warm_restart:
        if (cfg.get('paired_win_weight') or cfg.get('seat_sync_interval')) and (digest(checkpoint)!=cfg['reference_sha256']
                or oldcfg.get('credit_assignment')!=MODE_V3
                or payload['extra']['update']!=oldcfg.get('critic_warmup_updates')):
            raise ValueError('Expected the frozen expert checkpoint at the end of critic warmup')
        if payload.get('config')!=cfg['model']:raise ValueError('Warm-restart model architecture differs from checkpoint')
        if joint:
            if (oldcfg.get('schema')!='coop-aux-pretrain/1' or payload['extra']['update']!=joint['source_step']
                    or payload['provenance']['initial_sha256']!=cfg['reference_sha256']
                    or oldcfg.get('allowed_bands')!=cfg['allowed_bands']):
                raise ValueError('Unexpected auxiliary pretraining origin')
        elif oldcfg.get('schema') not in (cfg.get('schema'),'target-layout-distill/1'):raise ValueError('Warm-restart schema differs from checkpoint')
        if payload['extra'].get('initialization')!=cfg.get('initialization'):raise ValueError('Warm-restart initialization lineage differs from checkpoint')
    else:
        # Runtime concurrency and the final update bound may change; optimization semantics may not.
        mutable={'workers','min_batch','batch_ms','updates'}
        if resume and joint:
            # Keep the same validation cases and scores when only cadence changes.
            mutable.update(('eval_every','early_eval_updates'))
        if fork:mutable|={'episodes_per_update','policy_backend','bf16','microbatch','engine_patch','notes','skip_failed_rooms','continue_until_stopped','performance','layout_ppo_mode','layout_policy_weight','hard_win_policy_weight','hard_boss_policy_weight','aux_coefficient','entropy_coefficient','entropy_coefficient_end','strategic_entropy_multiplier','strategic_entropy_coefficient','strategic_entropy_coefficient_end','adv_norm_mode','reference_anchor_mode','reference_coefficient_end','opening_return_mode','opening_entropy_coefficient','opening_entropy_coefficient_end','train_probabilities','train_probabilities_end','train_probabilities_anneal_updates','reward','win_replay','learning_rates','actor_lr_end','own_lp_weight','model_variant','ban_bands','ban_bonds','route_bands','route_force_prob'}
        if any(oldcfg.get(k)!=v for k,v in cfg.items() if k not in mutable):raise ValueError('Prepared checkpoint configuration differs; prepare a new initialization or use the saved config')
        if not resume and not fork and payload['extra']['update']!=0:raise ValueError('A new run must begin from its prepared update-0 checkpoint')
    if cfg['initialization']=='bot600_bc_from_random':
        origin=payload.get('provenance',{}).get('bc_origin')
        if not origin or int(origin.get('rooms',0))<1 or not origin.get('completed'):raise ValueError('Missing completed BC provenance')
        provenance['bc_origin']=origin
    from .performance import configure_performance
    configure_performance(model,cfg)
    first=1 if warm_restart else payload['extra']['update']+1
    best=None if warm_restart else payload['extra']['best_score']
    evaluation_pending=False if warm_restart else bool(payload['extra'].get('evaluation_pending'))
    repository_recipe=cfg.get('ppo_recipe')=='repository-normal-v1'
    from functools import partial
    seat_cycle=None
    if cfg.get('seat_sync_interval'):
        from .seat_cycle import SeatCycle
        seat_cycle=SeatCycle(model,cfg['seat_sync_interval'],first-1,payload.get('seat_cycle'))
    save_learner=partial(save,seat_cycle=seat_cycle)
    bc_reference=None
    replay_buffer=None
    if repository_recipe and (cfg.get('win_replay') or {}).get('enabled'):
        from .win_replay import WinReplayBuffer
        replay_buffer=WinReplayBuffer.from_config(cfg['win_replay'],seed=cfg['seed']+rank)
        if resume:
            replay_buffer.load(output/'win_replay.pt')
        elif cfg['win_replay'].get('seed_file'):
            seed_path=Path(cfg['win_replay']['seed_file'])
            if not seed_path.is_absolute():seed_path=ROOT/seed_path
            if not replay_buffer.load(seed_path):raise FileNotFoundError(f'Missing win_replay seed_file: {seed_path}')
    if repository_recipe:
        if best is not None:best=tuple(best)
        if cfg['reference_coefficient']>0 or cfg.get('paired_win_weight'):
            reference_path=ROOT/cfg['reference_checkpoint']
            if digest(reference_path)!=cfg['reference_sha256']:raise ValueError('Frozen BC reference digest changed')
            # Model construction must not advance the learner's checkpoint RNG stream.
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith('cuda') else []):
                ref_payload=torch.load(reference_path,map_location='cpu',weights_only=False)
                bc_reference=TargetPolicy(get_catalog(DATA),PolicyConfig.from_dict(ref_payload['config']),
                    variant=ref_payload.get('variant','team'))
                if ref_payload.get('training_config',{}).get('credit_assignment') == MODE_V3:
                    bc_reference.enable_personal_critic()
                bc_reference.to(device)
                bc_reference.load_state_dict(ref_payload['state_dict'],strict=True)
                configure_performance(bc_reference,cfg)
                bc_reference.requires_grad_(False);bc_reference.eval()
            provenance['frozen_bc_reference']=dict(path=str(reference_path),sha256=cfg['reference_sha256'])
            del ref_payload
        else:
            provenance['frozen_bc_reference']=None
    if warm_restart:
        provenance['performance']=cfg.get('performance',{})
        provenance['warm_restart_origin']=dict(checkpoint=str(checkpoint),sha256=digest(checkpoint),source_update=payload['extra']['update'],
            source_best_score=payload['extra'].get('best_score'),previous_provenance=payload.get('provenance'),
            configuration_changes={k:dict(before=oldcfg.get(k),after=cfg.get(k)) for k in sorted(set(oldcfg)|set(cfg)) if oldcfg.get(k)!=cfg.get(k)})
    if fork:
        provenance['performance']=cfg.get('performance',{})
        provenance['fork_origin']=dict(checkpoint=str(checkpoint),sha256=digest(checkpoint),update=first-1,
            previous_provenance=payload.get('provenance'),configuration_changes={k:dict(before=oldcfg.get(k),after=v) for k,v in cfg.items() if oldcfg.get(k)!=v})
        best=None
    if not (cfg.get('run_until_plateau') or cfg.get('continue_until_stopped')) and cfg['updates']<first and not evaluation_pending:raise ValueError('Requested final update is already complete')
    if is_main:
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
        atomic_json(output/'config.json',dict(training=cfg,pid=os.getpid(),host=socket.gethostname(),device=device,world_size=world_size,
            python=os.sys.version,torch=torch.__version__,started_at=time.time(),checkpoint=str(checkpoint),provenance=provenance))
    barrier()
    def progress(data):
        if not is_main:return
        data=dict(data,pid=os.getpid(),time=time.time());atomic_json(output/'status.json',data)
        with (output/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        if joint:
            from .joint_aux import log_progress
            log_progress(output,data,cfg)
        emit(data)
    def result(data):
        if not is_main:return
        if joint:
            data={k:v for k,v in data.items() if k not in ('battle_audit','settlement')}
        with (output/'results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
    def room_error(data):
        err_file=output/('room_errors.jsonl' if is_main else f'room_errors_r{rank}.jsonl')
        with err_file.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(data,rank=rank,time=time.time()))+'\n')
        if is_main:
            emit(dict(event='room_skipped',worker=data['worker'],case=data['case'],
                discarded_transitions=data['discarded_transitions'],training=data['training'],error=data['error'][-400:]))
    recovery=dict(skip_failed_rooms=True,error_callback=room_error) if cfg.get('skip_failed_rooms') else {}
    def check_drafts(rooms):
        if cfg.get('allowed_bands'):
            allowed=set(cfg['allowed_bands'])
            for r in rooms:
                if set(r['bands_by_seat'])!=allowed:
                    raise RuntimeError(f"Unexpected draft for seed {r['seed']}: {r['bands_by_seat']}")
    def evaluate(pool,number,policy=None):
        cases=[dict(mode=m,seed=cfg['eval_seed']+i,split='validation',update=number)
            for i in range(cfg['eval_episodes_per_mode']) for m in cfg['eval_modes']]
        local_cases=cases[rank::world_size] if ddp else cases
        _,local_results,local_stats=pool.collect(model if policy is None else policy,local_cases,version=number,temperature=cfg['evaluation_temperature'],cap=cfg['prep_cap'],
            training=False,bf16=cfg.get('evaluation_bf16',False),device=device,
            result_callback=result if is_main else None,
            progress_callback=(lambda x:progress(dict(x,update=number,phase='validation'))) if is_main else None,**recovery)
        if ddp:
            all_res=all_gather_object(local_results)
            results=[r for shard in all_res for r in shard]
            if is_main:
                for shard in all_res[1:]:
                    for r in shard:result(r)
            stats=merge_rollout_stats(all_gather_object(local_stats))
        else:
            results,stats=local_results,local_stats
        check_drafts(results)
        stats.update(requested_by_mode={m:cfg['eval_episodes_per_mode'] for m in cfg['eval_modes']},update=number,precision='bf16' if cfg.get('evaluation_bf16',False) else 'float32',by_mode={m:dict(games=sum(r['mode']==m for r in results),
            wins=sum(r['victory'] for r in results if r['mode']==m),hidden_reached=sum(r['hidden_reached'] for r in results if r['mode']==m),
            hidden_cleared=sum(r['hidden_cleared'] for r in results if r['mode']==m)) for m in cfg['eval_modes']})
        if cfg.get('credit_assignment'):
            from .training_checks import result_diagnostics
            stats['diagnostics']=result_diagnostics(results,cfg)
        if is_main:
            atomic_json(output/f'validation_{number:04d}.json',stats);progress(dict(event='validation',**stats))
            from .training_checks import format_validation_summary
            with (output/'summary.log').open('a',encoding='utf-8') as f:f.write(format_validation_summary(stats,results)+'\n')
        if not stats.get('selection_eligible',True):return (-1.,-1.,-1.) if repository_recipe else -1.
        if repository_recipe:
            return (stats['win_rate'],sum(r['hidden_cleared'] for r in results)/max(1,len(cases)),stats['avg_rounds'])
        return stats['win_rate']
    progress(dict(phase='starting',first_update=first,initialization=cfg['initialization'],world_size=world_size,effective_learning_rates={g['name']:g['lr'] for g in optimizer.param_groups}))
    if cfg.get('engine_patch')=='pegasus-addition-v1':os.environ['ARK_ENGINE_PEGASUS_FIX']='1'
    else:os.environ.pop('ARK_ENGINE_PEGASUS_FIX',None)
    if cfg.get('allowed_bands'):os.environ['ARK_ALLOWED_BANDS']=','.join(cfg['allowed_bands'])
    else:os.environ.pop('ARK_ALLOWED_BANDS',None)
    ban_bands=[str(x).strip() for x in (cfg.get('ban_bands') or ()) if str(x).strip()]
    ban_bonds=[str(x).strip() for x in (cfg.get('ban_bonds') or ()) if str(x).strip()]
    if ban_bands:os.environ['ARK_BAN_BANDS']=','.join(ban_bands)
    else:os.environ.pop('ARK_BAN_BANDS',None)
    if ban_bonds:os.environ['ARK_BAN_BONDS']=','.join(ban_bonds)
    else:os.environ.pop('ARK_BAN_BONDS',None)
    Pool=LayoutPool
    if cfg.get('policy_backend')=='cpu_local_fp32':
        from .cpu_pool import CPUActorPool
        Pool=CPUActorPool
    elif cfg.get('policy_backend')=='gpu_async':
        from .gpu_pool import AsyncGPUPool
        Pool=AsyncGPUPool
    local_workers=max(1,cfg['workers']//world_size) if ddp else cfg['workers']
    local_min_batch=min(local_workers,max(1,cfg['min_batch']//world_size)) if ddp else cfg['min_batch']
    trace_dir=(output/'layout_actions') if is_main else (output/f'layout_actions_r{rank}')
    pool_opts=dict(battle_audit=True) if joint else {}
    stopped_for_plateau=False;last_number=first-1
    try:
        with (Resources(output) if is_main else nullcontext()),Pool(local_workers,team=True,min_batch=local_min_batch,batch_ms=cfg['batch_ms'],trace_dir=trace_dir,**pool_opts) as pool:
            if resume and reference_best is not None:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.startswith('cuda') else []):
                    reference,reference_optimizer,_,reference_payload=load(reference_best,get_catalog(DATA),device,restore_rng=False)
                    configure_performance(reference,cfg)
                reference_hash=digest(reference_best)
                best=evaluate(pool,reference_payload['extra']['update'],reference)
                if is_main:
                    save(output/'best.pt',reference,reference_optimizer,cfg,reference_payload['extra']['update'],best,provenance=provenance)
                    atomic_json(output/'reference_recheck.json',dict(checkpoint=str(reference_best),previous_sha256=reference_hash,
                        checkpoint_update=reference_payload['extra']['update'],win_rate=best,policy_backend=cfg.get('policy_backend')))
                del reference,reference_optimizer,reference_payload
                if is_main:save_learner(output/'last.pt',model,optimizer,cfg,first-1,best,provenance=provenance)
            if fork:
                best=evaluate(pool,first-1)
                if is_main:save_learner(output/'best.pt',model,optimizer,cfg,first-1,best,provenance=provenance)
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
                        best=score
                        if is_main:
                            save(output/'best.pt',reference,reference_optimizer,cfg,reference_payload['extra']['update'],best,
                                provenance=dict(provenance,reference_best=dict(path=str(reference_best),sha256=digest(reference_best))))
                    del reference,reference_optimizer,reference_payload
                if is_main:save_learner(output/'last.pt',model,optimizer,cfg,first-1,best,provenance=provenance)
            if evaluation_pending:
                number=payload['extra']['update'];score=evaluate(pool,number)
                if best is None or score>best:
                    best=score
                    if is_main:save_learner(output/'best.pt',model,optimizer,cfg,number,best,provenance=provenance)
                if is_main:save_learner(output/'last.pt',model,optimizer,cfg,number,best,provenance=provenance)
            if first==1 and cfg['eval_initial'] and best is None:
                baseline=None
                if cfg.get('baseline_file'):
                    from .training_checks import reusable_baseline
                    baseline=reusable_baseline(cfg,checkpoint)
                if baseline:
                    best=tuple(baseline['score'])
                    if is_main:
                        atomic_json(output/'validation_0000.json',dict(baseline['stats'],reused_from=cfg['baseline_file']))
                        if joint:
                            stats=baseline['stats']
                            with (output/'summary.log').open('a',encoding='utf-8') as f:
                                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] VAL u000 (reused) | wr={stats['win_rate']:.4f} ({stats['wins']}/{stats['episodes']})\n")
                        progress(dict(event='baseline_reused',update=0,score=best,source=cfg['baseline_file']))
                else:best=evaluate(pool,0)
                if is_main:
                    save_learner(output/'best.pt',model,optimizer,cfg,0,best,provenance=provenance)
                    save_learner(output/'last.pt',model,optimizer,cfg,0,best,provenance=provenance)
            selection=plateau_status(output,cfg) if is_main else None
            if selection:
                atomic_json(output/'selection-state.json',selection)
                stopped_for_plateau=selection['stop']
            stopped_for_plateau=broadcast_bool(stopped_for_plateau,src=0,device=device)
            numbers=count(first) if (cfg.get('run_until_plateau') or cfg.get('continue_until_stopped')) else range(first,cfg['updates']+1)
            for number in numbers:
                if stopped_for_plateau:break
                if broadcast_bool((output/'stop.request').exists() if is_main else False,src=0,device=device):
                    if is_main and replay_buffer is not None and len(replay_buffer)>0 and replay_buffer.dirty:
                        replay_buffer.save(output/'win_replay.pt')
                    progress(dict(phase='stopped_at_update_boundary',update=number-1));return
                update_cfg=cfg
                if repository_recipe:
                    from .repository_ppo import configure_update,reweight_rooms
                    update_cfg=configure_update(model,optimizer,cfg,number)
                seat_info={}
                if seat_cycle is not None:
                    seat_info=dict(learning_seat=seat_cycle.seat,frozen_at=seat_cycle.synced)
                    update_cfg=dict(update_cfg,**seat_info)
                monitored=number<=cfg.get('early_monitor_updates',0)
                from .training_checks import memory_check,result_diagnostics,parameter_sample,parameter_changes,critic_check
                if cfg.get('credit_assignment'):
                    memory_check(cfg)
                before_parameters=parameter_sample(model) if monitored else None
                rng=np.random.default_rng(cfg['seed']+number)
                modes=rng.choice(cfg['train_modes'],size=cfg['episodes_per_update'],p=update_cfg['train_probabilities'])
                route_bands=[str(x).strip() for x in (cfg.get('route_bands') or ()) if str(x).strip()]
                route_force_prob=float(cfg.get('route_force_prob',0.0) or 0.0)
                if route_bands and route_force_prob>0:
                    n_ep=len(modes)
                    n_forced=min(n_ep,int(round(n_ep*route_force_prob)))
                    fb_list=[route_bands[j%len(route_bands)] for j in range(n_forced)]+[None]*(n_ep-n_forced)
                    fb_order=rng.permutation(n_ep)
                    cases=[dict(mode=str(m),seed=cfg['train_seed_base']+number*1000+i,split='train',update=number,
                        **({'force_band':fb_list[int(fb_order[i])]} if fb_list[int(fb_order[i])] else {})) for i,m in enumerate(modes)]
                else:
                    cases=[dict(mode=str(m),seed=cfg['train_seed_base']+number*1000+i,split='train',update=number) for i,m in enumerate(modes)]
                if seat_info:
                    for case in cases:case.update(seat_info)
                local_cases=cases[rank::world_size] if ddp else cases
                progress(dict(phase='collecting',update=number,stage=update_cfg.get('stage','full'),**seat_info,
                    train_probabilities=update_cfg['train_probabilities'],
                    effective_learning_rates={g['name']:g['lr'] for g in optimizer.param_groups}))
                if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats(device)
                def collection_progress(x):
                    if cfg.get('credit_assignment'):x=dict(x,**memory_check(cfg))
                    progress(dict(x,update=number,phase='collecting',**seat_info))
                paired=bool(cfg.get('paired_win_weight'))
                collect_opts=dict(recovery)
                if seat_cycle is not None:collect_opts['seat_cycle']=seat_cycle
                episodes,local_results,local_rollout=pool.collect(model,local_cases,version=number,temperature=1.,cap=cfg['prep_cap'],training=True,bf16=cfg['bf16'],device=device,
                    result_callback=result if is_main and not paired else None,progress_callback=collection_progress if is_main else None,**collect_opts)
                check_drafts(local_results)
                if joint:
                    from .joint_aux import attach_targets
                    attach_targets(episodes,local_results)
                if repository_recipe:reweight_rooms(episodes,local_results,cfg)
                if paired:
                    from .paired import expert_cases,attach_pairs,pair_summary
                    progress(dict(phase='expert',update=number))
                    _,expert_results,expert_stats=pool.collect(bc_reference,expert_cases(local_results),
                        version=number,temperature=0.,cap=cfg['prep_cap'],training=False,
                        bf16=cfg.get('evaluation_bf16',False),device=device,
                        progress_callback=(lambda x:progress(dict(x,update=number,phase='expert'))) if is_main else None,
                        **recovery)
                    check_drafts(expert_results)
                    attach_pairs(episodes,local_results,expert_results,expert_stats['sim_errors'])
                    local_rollout['elapsed_sec']+=expert_stats['elapsed_sec']
                    if is_main:
                        for r in local_results:result(r)
                    del expert_results
                if ddp:
                    all_res=all_gather_object(local_results)
                    room_results=[r for shard in all_res for r in shard]
                    if is_main:
                        for shard in all_res[1:]:
                            for r in shard:result(r)
                    rollout=merge_rollout_stats(all_gather_object(local_rollout))
                else:
                    room_results,rollout=local_results,local_rollout
                if paired:
                    rollout['paired']=pair_summary(room_results)
                    rollout['paired']['expert_seconds']=all_reduce_scalar(expert_stats['elapsed_sec'],'max',device) if ddp else expert_stats['elapsed_sec']
                    progress(dict(phase='paired',update=number,**rollout['paired']))
                collection_memory=memory_check(cfg) if cfg.get('credit_assignment') else None
                if cfg.get('credit_assignment'):rollout['diagnostics']=result_diagnostics(room_results,cfg)
                rollout['by_mode']={m:dict(games=sum(r.get('mode')==m for r in room_results),
                    wins=sum(bool(r.get('victory')) for r in room_results if r.get('mode')==m),
                    hidden_reached=sum(bool(r.get('hidden_reached')) for r in room_results if r.get('mode')==m),
                    hidden_cleared=sum(bool(r.get('hidden_cleared')) for r in room_results if r.get('mode')==m))
                    for m in cfg['train_modes']}
                progress(dict(phase='optimizing',update=number));start=time.perf_counter()
                if replay_buffer is not None:
                    metrics=update(model,optimizer,groups,episodes,update_cfg,device,reference=bc_reference,replay_buffer=replay_buffer,room_results=local_results)
                else:
                    metrics=update(model,optimizer,groups,episodes,update_cfg,device,reference=bc_reference)
                if seat_cycle is not None:
                    counts=[sum(r['decisions_by_seat'][i] for r in room_results) for i in range(4)]
                    if metrics['transitions']!=counts[seat_cycle.seat]:
                        raise RuntimeError('Training sample count differs from learning seat decisions')
                    rollout['decisions_by_seat']=counts
                    seat_cycle.finish(model,number)
                    metrics.update(**seat_info,synchronized=seat_cycle.synced==number,
                                   next_learning_seat=seat_cycle.seat)
                if monitored:
                    changes=parameter_changes(model,before_parameters)
                    if update_cfg.get('critic_only') and any(changes[k]!=0 for k in ('actor','adapter','layout')):raise RuntimeError('Policy parameters changed during critic-only warmup')
                    if not update_cfg.get('critic_only') and (metrics['grad_actor']<=0 or changes['actor']==0):raise RuntimeError('No actor learning detected in an early full update')
                    if is_main:
                        metrics['early_checks']=dict(parameter_sample_max_delta=changes,critic_after=critic_check(model,episodes,update_cfg,device),
                            collection_memory=collection_memory,after_update_memory=memory_check(cfg))
                del episodes
                opt_sec=all_reduce_scalar(time.perf_counter()-start,'max',device) if ddp else (time.perf_counter()-start)
                peak_gb=all_reduce_scalar(torch.cuda.max_memory_allocated(device)/2**30 if device.startswith('cuda') else 0.,'max',device)
                metrics.update(update=number,optimizer_seconds=opt_sec,rollout=rollout,peak_cuda_gb=peak_gb)
                needs_eval=evaluation_due(cfg,number)
                if is_main:
                    with (output/'updates.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(metrics)+'\n')
                    from .training_checks import format_update_summary
                    with (output/'summary.log').open('a',encoding='utf-8') as f:f.write(format_update_summary(metrics,room_results)+'\n')
                    progress(dict(event='update',phase='updated',**metrics))
                    if (output/'last.pt').exists():shutil.copy2(output/'last.pt',output/'previous_update.pt')
                    save_learner(output/'last.pt',model,optimizer,cfg,number,best,provenance=provenance,evaluation_pending=needs_eval)
                if needs_eval:
                    score=evaluate(pool,number)
                    if best is None or score>best:
                        best=score
                        if is_main:save_learner(output/'best.pt',model,optimizer,cfg,number,best,provenance=provenance)
                    if is_main:
                        save_learner(output/'last.pt',model,optimizer,cfg,number,best,provenance=provenance)
                        save_learner(output/f'update_{number:04d}.pt',model,optimizer,cfg,number,best,provenance=provenance)
                        if replay_buffer is not None and len(replay_buffer)>0 and (replay_buffer.dirty or not (output/'win_replay.pt').exists()):
                            replay_buffer.save(output/'win_replay.pt')
                        selection=plateau_status(output,cfg)
                        if selection:
                            atomic_json(output/'selection-state.json',selection);stopped_for_plateau=selection['stop']
                            progress(dict(event='selection',phase='evaluated',update=number,**selection))
                    stopped_for_plateau=broadcast_bool(stopped_for_plateau,src=0,device=device)
                last_number=number
        progress(dict(phase='completed_plateau' if stopped_for_plateau else 'completed_paused',update=last_number,best_score=best))
    except BaseException as e:
        progress(dict(phase='failed_paused',error=repr(e),resume_from='last completed checkpoint only'));raise

def main():
    from .dist_utils import init_distributed,destroy_distributed
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','train'])
    parser.add_argument('--config',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'initial/random-full-inventory.pt')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--fork-from-checkpoint',action='store_true')
    parser.add_argument('--warm-restart',action='store_true')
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
    else:
        _,_,_,resolved_device=init_distributed(args.device)
        try:
            train(cfg,args.output,args.checkpoint,resolved_device,args.resume,args.fork_from_checkpoint,args.reference_best,warm_restart=args.warm_restart)
        finally:
            destroy_distributed()

if __name__=='__main__':main()
