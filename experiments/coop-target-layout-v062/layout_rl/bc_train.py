"""Whole-room bot warm start from random weights, then a fresh PPO optimizer."""
import argparse
import gc
import json
import os
from pathlib import Path
import socket
import time
import numpy as np
import torch
from torch.nn import functional as F
from .runtime import ROOT,DATA
from .checkpoint import load,save
from .ppo import evaluate_rows,make_optimizer
from .prefetch import RoomPrefetch
from .bc_batches import CudaBatchPrefetch,evaluate_prepared,prepared_objective
from .experiment import configure,digest,source_check,source_snapshot
from stronghold_rl.catalog import get_catalog
from stronghold_rl.model import amp_autocast
from coop_local.experiment import Resources,atomic_json

def bc_objective(out,rows):
    device=out['log_prob'].device;parts={};terms=[]
    for kind in ('economy','layout'):
        indices=[i for i,r in enumerate(rows) if r['kind']==kind and (kind!='layout' or len(r['layout']['choices']))]
        if indices:
            scale=torch.tensor([len(rows[i]['layout']['choices']) if kind=='layout' else 1 for i in indices],device=device)
            nll=(-out['log_prob'][indices]/scale).mean()
            parts[kind+'_nll']=nll;terms.append(nll)
    if not terms:raise ValueError('BC minibatch has no teacher action')
    returns=torch.tensor([r['returns'] for r in rows],dtype=torch.float32,device=device)
    value=F.mse_loss(out['value'],returns);parts['value_mse']=value
    return sum(terms)+.25*value,parts

def train(dataset,output,ppo_cfg,epochs=2,resume=False,data_workers=8,prefetch_blocks=2,init_checkpoint=None):
    dataset=dataset.resolve();output=output.resolve()
    init_ckpt=Path(init_checkpoint).resolve() if init_checkpoint else (ROOT/'initial/random-repr-v3.pt' if (ROOT/'initial/random-repr-v3.pt').exists() else ROOT/'initial/random-full-inventory.pt')
    report=json.loads((dataset/'encoding-report.json').read_text(encoding='utf-8'))
    if report['rooms']!=600 or len(report['shards'])!=600:raise ValueError('Exactly 600 encoded rooms are required')
    for shard in report['shards']:
        if digest(shard['path'])!=shard['sha256']:raise ValueError(f"Shard changed: {shard['path']}")
    if not resume:output.mkdir(parents=True,exist_ok=False)
    bc_cfg=dict(ppo_cfg,learning_rates={'actor':1e-4,'adapter':1e-4,'critic':3e-4,'layout':3e-4},
        bc=dict(epochs=epochs,minibatch=256,rooms_per_block=8,value_coefficient=.25,economy_weight=1.,layout_weight=1.,layout_loss='mean_per_entity',seed=20261203))
    provenance=source_check();origin=dict(completed=False,rooms=600,dataset=str(dataset),encoding_report_sha256=digest(dataset/'encoding-report.json'),
        initial_checkpoint=str(init_ckpt),initial_sha256=digest(init_ckpt),epochs=epochs)
    catalog=get_catalog(DATA);steps=seen=0;first_epoch=1;first_block=0
    if resume:
        model,optimizer,groups,payload=load(output/'last.pt',catalog,'cuda',restore_rng=True)
        if payload['training_config']!=bc_cfg:raise ValueError('BC resume configuration mismatch')
        provenance=payload['provenance'];origin=provenance['bc_origin']
        if origin['encoding_report_sha256']!=digest(dataset/'encoding-report.json'):raise ValueError('Dataset changed during BC')
        for name,sha in provenance['source_snapshot'].items():
            if digest(ROOT/name)!=sha:raise ValueError(f'BC source changed: {name}')
        state=provenance['bc_state'];first_epoch=state['epoch'];first_block=state['next_block'];steps=state['optimizer_steps'];seen=state['samples_seen']
    else:
        model,_,_,payload=load(init_ckpt,catalog,'cuda',restore_rng=True,variant=ppo_cfg.get('model_variant','team'))
        model.configure_trainable('full')
        if payload['extra']['update']!=0 or payload['optimizer']['state']:raise ValueError('Expected untouched random initialization')
        optimizer,groups=make_optimizer(model,bc_cfg)
        provenance['source_snapshot']=source_snapshot(output)
    provenance['bc_origin']=origin
    atomic_json(output/'config.json',dict(bc=bc_cfg,ppo_export=ppo_cfg,io=dict(workers=data_workers,prefetch_blocks=prefetch_blocks),host=socket.gethostname(),pid=os.getpid(),started_at=time.time(),provenance=provenance))
    def progress(data):
        data=dict(data,time=time.time(),pid=os.getpid(),optimizer_steps=steps,samples_seen=seen)
        atomic_json(output/'status.json',data)
        with (output/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        print(json.dumps(data),flush=True)
    start=time.time();torch.cuda.reset_peak_memory_stats();copy_stream=torch.cuda.Stream()
    try:
        with Resources(output):
            for epoch in range(first_epoch,epochs+1):
                order=np.random.default_rng(20261203+epoch).permutation(600).tolist()
                blocks=[order[i:i+8] for i in range(0,600,8)]
                totals=[];model.train()
                with RoomPrefetch([r['path'] for r in report['shards']],blocks,start_block=first_block if epoch==first_epoch else 0,workers=data_workers,prefetch_blocks=prefetch_blocks) as prefetch:
                    for block,indices in enumerate(blocks):
                        if epoch==first_epoch and block<first_block:continue
                        ready_start=time.perf_counter()
                        rows=prefetch.take(block)
                        data_wait=time.perf_counter()-ready_start
                        perm=torch.randperm(len(rows));metrics=[]
                        tick=time.perf_counter()
                        with CudaBatchPrefetch(rows,perm,copy_stream=copy_stream) as batches:
                            for batch in batches:
                                with amp_autocast('cuda',True):
                                    out=evaluate_prepared(model,batch);loss,parts=prepared_objective(out,batch)
                                optimizer.zero_grad(set_to_none=True);loss.backward()
                                norms={name:torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=False).to(loss.device,non_blocking=True) for name,params in groups.items()}
                                # One finite check before the optimizer, instead of
                                # separate device syncs for every group and log scalar.
                                if not torch.isfinite(torch.stack([loss.detach(),*norms.values()])).all():raise FloatingPointError('Nonfinite BC loss or gradient')
                                optimizer.step();steps+=1;seen+=batch['size']
                                metrics.append(dict(loss=loss.detach(),**{k:v.detach() for k,v in parts.items()},**{f'grad_{k}':v.detach() for k,v in norms.items()}))
                        keys=[list(m) for m in metrics];values=torch.stack([m[k] for m,ks in zip(metrics,keys) for k in ks]).cpu().tolist()
                        metrics=[];cursor=0
                        for ks in keys:
                            metrics.append(dict(zip(ks,values[cursor:cursor+len(ks)])));cursor+=len(ks)
                        mean={k:float(np.mean([m[k] for m in metrics if k in m])) for k in set().union(*(m.keys() for m in metrics))}
                        totals.extend(metrics)
                        progress(dict(phase='behavior_cloning',epoch=epoch,epochs=epochs,block=block+1,blocks=len(blocks),
                            completed_room_passes=(epoch-1)*600+min((block+1)*8,600),block_samples=len(rows),block_seconds=time.perf_counter()-tick,
                            data_wait_seconds=data_wait,data_workers=data_workers,prefetch_blocks=prefetch_blocks,block_optimizer_steps=len(metrics),
                            room_shared_memory_peak_gb=prefetch.peak_reserved_bytes/2**30,batch_buffer='pinned_cpu+cuda_copy_stream',
                            cuda_reserved_gb=torch.cuda.memory_reserved()/2**30,
                            elapsed=time.time()-start,peak_cuda_gb=torch.cuda.max_memory_allocated()/2**30,**mean))
                        provenance['bc_state']=dict(epoch=epoch,next_block=block+1,optimizer_steps=steps,samples_seen=seen)
                        if (block+1)%10==0 or block+1==len(blocks) or (output/'stop.request').exists():
                            save(output/'last.pt',model,optimizer,bc_cfg,0,None,provenance=provenance)
                        del rows,batch,out,loss;gc.collect()
                        if (output/'stop.request').exists():progress(dict(phase='stopped_at_block_boundary',epoch=epoch,block=block+1));return
                # Aggregate every completed block, including those saved before an I/O-only resume.
                events=[json.loads(line) for line in (output/'events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
                completed={e['block']:e for e in events if e.get('phase')=='behavior_cloning' and e.get('epoch')==epoch}
                ordered=[completed[k] for k in sorted(completed)]
                keys=('loss','economy_nll','layout_nll','value_mse','grad_actor','grad_adapter','grad_critic','grad_layout')
                weights=[e.get('block_optimizer_steps',e['optimizer_steps']-(ordered[i-1]['optimizer_steps'] if i else 0)) for i,e in enumerate(ordered)]
                if epoch>1 and 'block_optimizer_steps' not in ordered[0]:raise ValueError('Missing epoch weighting metadata')
                epoch_report=dict(epoch=epoch,blocks=len(ordered),**{k:float(np.average([e[k] for e in ordered],weights=weights)) for k in keys})
                atomic_json(output/f'epoch_{epoch:02d}.json',epoch_report)
                save(output/f'epoch_{epoch:02d}.pt',model,optimizer,bc_cfg,0,None,provenance=provenance)
            origin.update(completed=True,optimizer_steps=steps,sample_presentations=seen,elapsed=time.time()-start)
            provenance['bc_origin']=origin
            save(output/'last.pt',model,optimizer,bc_cfg,0,None,provenance=provenance)
            fresh,_=make_optimizer(model,ppo_cfg)
            save(output/'ppo-init.pt',model,fresh,ppo_cfg,0,None,provenance=provenance)
            # CPU strict load verifies both handoff state and the fresh optimizer.
            check,opt,_,payload=load(output/'ppo-init.pt',catalog,'cpu')
            if opt.state or payload['extra']['update']!=0:raise ValueError('PPO handoff retained BC optimizer/update')
            for name,p in model.state_dict().items():
                if not torch.equal(p.cpu(),check.state_dict()[name]):raise ValueError(f'Handoff weights differ: {name}')
            progress(dict(phase='bc_complete_ready_for_ppo',epochs=epochs,rooms=600,elapsed=time.time()-start,
                export=str(output/'ppo-init.pt'),export_sha256=digest(output/'ppo-init.pt'),ppo_optimizer_entries=len(opt.state),
                effective_ppo_learning_rates={g['name']:g['lr'] for g in opt.param_groups}))
    except BaseException as e:progress(dict(phase='failed_paused',error=repr(e)));raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--ppo-config',type=Path,default=ROOT/'config/bot600-ppo.json');p.add_argument('--init-checkpoint',type=Path,default=None);p.add_argument('--epochs',type=int,default=2);p.add_argument('--resume',action='store_true');p.add_argument('--data-workers',type=int,default=8);p.add_argument('--prefetch-blocks',type=int,default=2);a=p.parse_args()
    configure(20261203);train(a.dataset,a.output,json.loads(a.ppo_config.read_text(encoding='utf-8')),a.epochs,a.resume,a.data_workers,a.prefetch_blocks,init_checkpoint=a.init_checkpoint)
if __name__=='__main__':main()
