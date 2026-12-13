"""Offline, supervised cooperative pretraining. No policy gradient updates."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import time

import torch

from .aux_data import initial_model, settings, shard_path, read_shard
from . import aux_log
from .aux_objective import batch_for, heads_and_optimizer, objective
from .checkpoint import save
from .experiment import atomic_json, source_check
from .ppo import make_optimizer


def log(root, cfg, phase, **data):
    event = dict(time=time.time(), phase=phase, **data)
    atomic_json(root/'status.json',event)
    with (root/'events.jsonl').open('a') as f:
        print(json.dumps(event,allow_nan=False),file=f)
    print(aux_log.append(root, aux_log.training(event,cfg), event['time']), flush=True)


def await_shard(root, cfg, base, split, index):
    path = shard_path(root,split,index)
    start = time.monotonic()
    if not path.exists():
        log(root,cfg,'waiting',file=path.name)
    while not path.exists():
        if (root/'stop.request').exists():
            return None
        if time.monotonic()-start > 1800:
            raise TimeoutError(f'Missing shard {path}, check collector {index % cfg["collectors"]}')
        time.sleep(5)
    return read_shard(path,cfg,base)


def pass_rows(rows, model, heads, cfg, device, opt=None):
    training = opt is not None
    model.train(training)
    heads.train(training)
    sums = {}
    with torch.set_grad_enabled(training):
        for start in range(0,len(rows),cfg['batch']):
            part = rows[start:start+cfg['batch']]
            batch = batch_for(part,device)
            if training:
                opt.zero_grad(set_to_none=True)
            loss, metrics = objective(model,heads,batch,cfg)
            if training:
                loss.backward()
                for group in opt.param_groups:
                    key = 'grad_'+group['name']
                    metrics[key] = torch.nn.utils.clip_grad_norm_(group['params'],cfg['clip'],error_if_nonfinite=True)
                opt.step()
            for k,v in metrics.items():
                sums[k] = sums.get(k,0.) + v*len(part)
    values = torch.stack(list(sums.values()))/len(rows)
    if not torch.isfinite(values).all():
        raise FloatingPointError('Nonfinite supervised metrics')
    return dict(zip(sums,values.tolist()))


def frozen_copy(model):
    return {k:p.detach().clone() for k,p in model.named_parameters() if not p.requires_grad}


def verify_frozen(model, frozen):
    with torch.no_grad():
        unchanged = torch.stack([(p==frozen[k]).all() for k,p in model.named_parameters() if k in frozen])
        if not unchanged.all():
            raise RuntimeError('Unexpected parameter change in frozen policy')


def schedule(cfg):
    order = list(range(cfg['train_shards']))
    for epoch in range(1,cfg['epochs']+1):
        if epoch > 1:
            random.Random(cfg['seed']+epoch).shuffle(order)
        yield from ((epoch,k) for k in order)


def train(args):
    root = args.output
    cfg, base = settings(args.config)
    device = 'cuda:0'
    model = initial_model(cfg,base,device)
    heads, opt = heads_and_optimizer(model,cfg,device)
    frozen = frozen_copy(model)
    # The ordinary checkpoint loader expects the four original groups. Keep
    # their optimizer empty. Only the supervised optimizer below is stepped.
    export_opts,_ = make_optimizer(model,base)
    export_cfg = {k:base[k] for k in ('credit_assignment','initialization','model','model_variant',
        'learning_rates','optimizer_eps','weight_decay','allowed_bands','engine_patch','performance')}
    export_cfg.update(schema=cfg['schema'], auxiliary=cfg)
    provenance = dict(**source_check(),initial_sha256=base['reference_sha256'],
                      commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    steps = list(schedule(cfg))
    last = root/'last.pt'
    done = 0
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=False)
        if state['training_config']!=export_cfg or state['auxiliary_state']['base']!=base:
            raise ValueError('Run configuration changed')
        model.load_state_dict(state['state_dict'])
        heads.load_state_dict(state['auxiliary_state']['heads'])
        opt.load_state_dict(state['auxiliary_state']['optimizer'])
        done = state['extra']['update']
        verify_frozen(model,frozen)
        del state
    params = {g['name']:sum(p.numel() for p in g['params']) for g in opt.param_groups}
    log(root,cfg,'start',resume=done,params=params,frozen=len(frozen),config=cfg,provenance=provenance)
    dev = []
    for i in range(cfg['collectors']):
        part = await_shard(root,cfg,base,'dev',i)
        if part is None:
            log(root,cfg,'stopped',step=done)
            return
        dev.extend(part)
    random.Random(cfg['seed']).shuffle(dev)
    if not done:
        metrics = pass_rows(dev,model,heads,cfg,device)
        log(root,cfg,'dev',step=0,rows=len(dev),metrics=metrics)
    for step,(epoch,index) in enumerate(steps,1):
        if step<=done:
            continue
        if (root/'stop.request').exists():
            log(root,cfg,'stopped',step=step-1)
            return
        rows = await_shard(root,cfg,base,'train',index)
        if rows is None:
            log(root,cfg,'stopped',step=step-1)
            return
        start = time.monotonic()
        random.Random(cfg['seed']+step).shuffle(rows)
        publish = step==1 or step%cfg['eval_interval']==0 or step==len(steps)
        validation = dev if publish else dev[:2048]
        # Roll back only the public adapter on excessive drift. The private
        # critic and the two supervised heads are never used to choose actions.
        team = next(g for g in opt.param_groups if g['name']=='team')
        before = [p.detach().clone() for p in team['params']]
        train_metrics = pass_rows(rows,model,heads,cfg,device,opt)
        metrics = pass_rows(validation,model,heads,cfg,device)
        kl = max(metrics['kl_economy'],metrics['kl_layout'])
        if kl > cfg['kl_limit']:
            log(root,cfg,'rollback',step=step,kl=kl)
            with torch.no_grad():
                for p,old in zip(team['params'],before):
                    p.copy_(old)
                    opt.state.pop(p,None)
            team['lr'] *= .5
            metrics = pass_rows(validation,model,heads,cfg,device)
        verify_frozen(model,frozen)
        save(last,model,export_opts,export_cfg,step,None,provenance=provenance,
             auxiliary_state=dict(heads=heads.state_dict(),optimizer=opt.state_dict(),base=base))
        if publish:
            policy = root/f'policy_{step:04d}.pt'
            os.link(last,policy)
        log(root,cfg,'trained',step=step,epoch=epoch,shard=index,rows=len(rows),
            rooms_seen=min(step,cfg['train_shards'])*cfg['rooms_per_shard'],dev_rows=len(validation),
            seconds=round(time.monotonic()-start,2),team_lr=team['lr'],
            dev=metrics,train=train_metrics)
        del rows
    log(root,cfg,'finished',step=len(steps))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    try:
        train(args)
    except Exception as exc:
        log(args.output,None,'error',message=repr(exc))
        raise
