import os
from pathlib import Path
import random
import torch
import numpy as np
from .model import TargetPolicy,PolicyConfig
from .ppo import make_optimizer
from .seat_credit import MODE_V3

SCHEMA='target-layout-checkpoint/2'
OBS_SCHEMA='five-variable-inventory-views+layout_flag+growth_geom/3'
ACT_SCHEMA='economy19+joint_roster_layout145/2'

def rng_state():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                numpy=np.random.get_state(),python=random.getstate())

def save(path,model,optimizer,cfg,update,best,*,provenance=None,evaluation_pending=False,seat_cycle=None,auxiliary_state=None):
    path=Path(path)
    payload=dict(schema=SCHEMA,config=model.cfg.to_dict(),variant=getattr(model,'variant','team'),state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
        training_config=cfg,extra=dict(update=update,best_score=best,initialization=cfg['initialization'],evaluation_pending=evaluation_pending),rng=rng_state(),
        observation_schema=OBS_SCHEMA,action_schema=ACT_SCHEMA,
        provenance=provenance or {})
    if cfg.get('coop_aux'):
        auxiliary_state=dict(heads=optimizer.coop_heads.state_dict())
    if auxiliary_state is not None:
        payload['auxiliary_state']=auxiliary_state
    if cfg.get('seat_sync_interval'):
        if seat_cycle is None:raise ValueError('Missing seat cycle at save')
        payload['seat_cycle']=seat_cycle.checkpoint(update)
    temp=path.with_suffix('.tmp')
    torch.save(payload,temp)
    os.replace(temp,path)

def load(path,catalog,device='cuda',restore_rng=False,load_optimizer=True,optimizer_cfg=None,variant=None):
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if payload.get('schema')!=SCHEMA:raise ValueError('Only v3 representation target-layout checkpoints are compatible; old PPO resume is forbidden')
    if payload.get('action_schema')!=ACT_SCHEMA:raise ValueError('Action schema mismatch')
    if payload.get('observation_schema')!=OBS_SCHEMA:raise ValueError('Observation schema mismatch')
    model_variant=variant or payload.get('variant') or (payload.get('training_config') or {}).get('model_variant','team')
    model=TargetPolicy(catalog,PolicyConfig.from_dict(payload['config']),variant=model_variant).to(device)
    saved_dual=payload['training_config'].get('credit_assignment') == MODE_V3
    if saved_dual:
        if optimizer_cfg is not None and optimizer_cfg.get('credit_assignment') != MODE_V3:
            raise ValueError('Cannot warm-restart a single critic from a dual critic')
        model.enable_personal_critic()
    model.load_state_dict(payload['state_dict'],strict=True)
    if optimizer_cfg is not None and optimizer_cfg.get('credit_assignment') == MODE_V3 and not saved_dual:
        if load_optimizer:raise ValueError('Adding a personal critic requires a warm restart')
        model.enable_personal_critic()
    optimizer,groups=make_optimizer(model,optimizer_cfg if optimizer_cfg is not None else payload['training_config'])
    if hasattr(optimizer,'coop_heads'):
        optimizer.coop_heads.load_state_dict(payload['auxiliary_state']['heads'],strict=True)
    if load_optimizer:optimizer.load_state_dict(payload['optimizer'])
    if restore_rng:
        state=payload['rng'];torch.set_rng_state(state['torch']);np.random.set_state(state['numpy']);random.setstate(state['python'])
        if state['cuda']:
            if not torch.cuda.is_available():raise RuntimeError('CUDA RNG checkpoint requires CUDA for exact resume')
            n_dev=torch.cuda.device_count()
            cuda_states=state['cuda']
            if len(cuda_states)==n_dev:
                torch.cuda.set_rng_state_all(cuda_states)
            else:
                for idx in range(min(n_dev,len(cuda_states))):
                    torch.cuda.set_rng_state(cuda_states[idx],idx)
    return model,optimizer,groups,payload
