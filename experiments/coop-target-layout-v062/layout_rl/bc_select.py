"""Ten-epoch BC with a fixed, room-disjoint validation split and best export."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch
from .runtime import ROOT,DATA
from .checkpoint import load,save
from .ppo import make_optimizer
from .prefetch import RoomPrefetch
from .bc_batches import CudaBatchPrefetch,evaluate_prepared,prepared_objective,prepare_batch,map_tensors
from .performance import configure_performance,resolve_devices
from .experiment import configure,digest,source_check,source_snapshot,validate_config
from stronghold_rl.catalog import get_catalog
from stronghold_rl.model import amp_autocast
from coop_local.experiment import Resources,atomic_json


def room_split(shards,seed=20261204):
    groups=defaultdict(list)
    for i,row in enumerate(shards):groups[row['mode']].append(i)
    train=[];validation=[];rng=np.random.default_rng(seed)
    for mode in sorted(groups):
        order=rng.permutation(groups[mode]).tolist();count=max(1,int(round(len(order)*.1)))
        validation.extend(order[:count]);train.extend(order[count:])
    if set(train)&set(validation) or len(train)+len(validation)!=len(shards):raise AssertionError('Invalid BC split')
    return dict(seed=seed,training_indices=sorted(train),validation_indices=sorted(validation),
        training_rooms=len(train),validation_rooms=len(validation),split_unit='whole room',
        validation_by_mode={m:sum(shards[i]['mode']==m for i in validation) for m in groups})


class ValidationMetrics:
    def __init__(self):self.sums=defaultdict(float);self.counts=defaultdict(int)
    def add(self,out,batch):
        for kind,group in batch['reductions'].items():
            values=-out['log_prob'][group['indices']]/group['scale']
            key=kind+'_nll';self.sums[key]+=float(values.sum());self.counts[key]+=len(values)
        self.sums['value_mse']+=float((out['value']-batch['returns']).square().sum());self.counts['value_mse']+=batch['size']
        if batch.get('has_aux') and 'aux_raw' in out:
            from .distributional import auxiliary_loss
            _,aux_parts=auxiliary_loss(out['aux_raw'],batch)
            self.sums['aux_loss']+=float(aux_parts['aux_loss'])*batch['size'];self.counts['aux_loss']+=batch['size']
            self.sums['aux_victory_acc']+=float(aux_parts['aux_victory_acc'])*batch['size'];self.counts['aux_victory_acc']+=batch['size']
        for branch in batch['branches']:
            if branch['kind']!='economy':continue
            group=batch['reductions']['economy'];nll=-out['log_prob'][group['indices']]
            for action in branch['tensors']['a_type'].unique().tolist():
                selected=branch['tensors']['a_type']==action;key='action_'+str(action)+'_nll'
                self.sums[key]+=float(nll[selected].sum());self.counts[key]+=int(selected.sum())
    def result(self):
        result={k:self.sums[k]/n for k,n in self.counts.items()}
        result['counts']=dict(self.counts)
        result['selection_score']=result['economy_nll']+result['layout_nll']
        return result


def validate(model,paths,indices,stream,workers,device='cuda'):
    model.eval();metrics=ValidationMetrics();blocks=[indices[i:i+8] for i in range(0,len(indices),8)]
    with torch.inference_mode(),RoomPrefetch(paths,blocks,workers=workers,prefetch_blocks=4) as prefetch:
        for block in range(len(blocks)):
            rows=prefetch.take(block)
            with CudaBatchPrefetch(rows,torch.arange(len(rows)),device=device,copy_stream=stream) as batches:
                for batch in batches:
                    with amp_autocast(device,True):out=evaluate_prepared(model,batch)
                    if not all(torch.isfinite(out[k]).all() for k in ('log_prob','value')):raise FloatingPointError('Nonfinite BC validation')
                    metrics.add(out,batch)
            del rows,batch,out
    return metrics.result()


def train(dataset,output,ppo_cfg,epochs=10,workers=16,resume=False,export_config=None,initial_checkpoint=None,explicit_devices=None):
    report=json.loads((dataset/'encoding-report.json').read_text());shards=report['shards'];paths=[r['path'] for r in shards]
    if len(shards)!=600:raise ValueError('Expected 600 teacher rooms')
    for shard in shards:
        if digest(shard['path'])!=shard['sha256']:raise ValueError('Teacher shard changed')
    split=room_split(shards);catalog=get_catalog(DATA)
    init_path=Path(initial_checkpoint).resolve() if initial_checkpoint is not None else (ROOT/'initial/random-full-inventory.pt')
    aux_coef=float(ppo_cfg.get('aux_coefficient',0.25))
    devs=resolve_devices('cuda',ppo_cfg,explicit_devices)
    primary_dev=devs[0]
    bc_cfg=dict(ppo_cfg,learning_rates=dict(actor=1e-4,adapter=1e-4,critic=3e-4,layout=3e-4),weight_decay=.01,optimizer_eps=1e-5,
        bc=dict(epochs=epochs,minibatch=256*len(devs),rooms_per_block=8,validation_ratio=.1,value_coefficient=.25,aux_coefficient=aux_coef,
            selection='validation economy mean NLL + layout mean per-entity NLL',seed=20261204,devices=devs))
    steps=seen=0;first_epoch=1;first_block=0;best_score=float('inf');best_epoch=0
    if resume:
        model,opt,groups,payload=load(output/'last.pt',catalog,primary_dev,restore_rng=True)
        if payload['training_config']!=bc_cfg:raise ValueError('BC resume configuration mismatch')
        provenance=payload['provenance'];state=provenance['bc_state']
        if provenance['split']!=split:raise ValueError('BC split changed')
        for file,sha in provenance['source_snapshot'].items():
            if digest(ROOT/file)!=sha:raise ValueError(f'BC source changed: {file}')
        first_epoch=state['epoch'];first_block=state['next_block'];steps=state['optimizer_steps'];seen=state['samples_seen']
        best_score=state['best_score'];best_epoch=state['best_epoch']
    else:
        output.mkdir(parents=True,exist_ok=False)
        model,_,_,payload=load(init_path,catalog,primary_dev,restore_rng=True)
        if payload['extra']['update']!=0 or payload['optimizer']['state']:raise ValueError('Untouched random initialization required')
        opt,groups=make_optimizer(model,bc_cfg)
        provenance=dict(source_check(),source_snapshot=source_snapshot(output),split=split,
            bc_origin=dict(completed=False,rooms=600,training_rooms=split['training_rooms'],validation_rooms=split['validation_rooms'],
                dataset=str(dataset),encoding_report_sha256=digest(dataset/'encoding-report.json'),epochs=epochs,
                initial_checkpoint=str(init_path),initial_sha256=digest(init_path)))
    configure_performance(model,ppo_cfg)
    from .repository_ppo import _get_replica,_sync_replica
    multi_gpu=len(devs)>1
    replicas=[]
    if multi_gpu:
        for dev in devs[1:]:
            rep=_get_replica(model,dev)
            _sync_replica(model,rep,trainable_only=False)
            replicas.append(rep)
    atomic_json(output/'split.json',dict(split,training_rooms=[shards[i] for i in split['training_indices']],validation_rooms=[shards[i] for i in split['validation_indices']]))
    atomic_json(output/'config.json',dict(bc=bc_cfg,ppo=ppo_cfg,workers=workers,provenance=provenance))
    def progress(data):
        data=dict(data,time=time.time(),optimizer_steps=steps,samples_seen=seen)
        atomic_json(output/'status.json',data)
        with (output/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        print(json.dumps(data),flush=True)
    def checkpoint(epoch,next_block):
        provenance['bc_state']=dict(epoch=epoch,next_block=next_block,optimizer_steps=steps,samples_seen=seen,best_score=best_score,best_epoch=best_epoch)
        save(output/'last.pt',model,opt,bc_cfg,0,None,provenance=provenance)
    stream=torch.cuda.Stream(device=primary_dev);start=time.time();torch.cuda.reset_peak_memory_stats(primary_dev)
    try:
        with Resources(output),ThreadPoolExecutor(max_workers=len(devs),thread_name_prefix='bc-dp') if multi_gpu else nullcontext() as dp_pool:
            if not resume:
                progress(dict(phase='initial_validation',epochs=epochs))
                initial=validate(model,paths,split['validation_indices'],stream,workers,device=primary_dev)
                atomic_json(output/'validation_00.json',initial)
            for epoch in range(first_epoch,epochs+1):
                order=np.random.default_rng(20261204+epoch).permutation(split['training_indices']).tolist()
                blocks=[order[i:i+8] for i in range(0,len(order),8)];model.train()
                with RoomPrefetch(paths,blocks,start_block=first_block if epoch==first_epoch else 0,workers=workers,prefetch_blocks=4) as prefetch:
                    for block in range(first_block if epoch==first_epoch else 0,len(blocks)):
                        tick=time.perf_counter();rows=prefetch.take(block);perm=torch.randperm(len(rows));totals=[]
                        if not multi_gpu:
                            with CudaBatchPrefetch(rows,perm,device=primary_dev,copy_stream=stream) as batches:
                                for batch in batches:
                                    with amp_autocast(primary_dev,True):out=evaluate_prepared(model,batch);loss,parts=prepared_objective(out,batch,value_bins=model.value_bins,aux_coefficient=aux_coef)
                                    opt.zero_grad(set_to_none=True);loss.backward()
                                    norms=[torch.nn.utils.clip_grad_norm_(ps,.5,error_if_nonfinite=False).to(loss.device) for ps in groups.values()]
                                    if not torch.isfinite(torch.stack([loss.detach(),*norms])).all():raise FloatingPointError('Nonfinite BC gradient/loss')
                                    opt.step();steps+=1;seen+=batch['size'];totals.append(torch.stack([loss.detach(),parts['economy_nll'].detach() if 'economy_nll' in parts else loss.detach()*0,parts['layout_nll'].detach() if 'layout_nll' in parts else loss.detach()*0]))
                            del batch,out,loss
                        else:
                            chunks=[perm[i:i+256] for i in range(0,len(rows),256)]
                            for cstart in range(0,len(chunks),len(devs)):
                                wave=chunks[cstart:cstart+len(devs)]
                                wave_n=sum(len(c) for c in wave)
                                opt.zero_grad(set_to_none=True)
                                for rep,rep_dev in zip(replicas,devs[1:]):
                                    _sync_replica(model,rep,trainable_only=True);rep.zero_grad(set_to_none=True)
                                    torch.cuda.synchronize(rep_dev)
                                def run_bc_shard(dev_idx,sub_idx):
                                    dev=devs[dev_idx];mod=model if dev_idx==0 else replicas[dev_idx-1]
                                    subrows=[rows[int(i)] for i in sub_idx]
                                    with torch.cuda.device(dev):
                                        batch=map_tensors(prepare_batch(subrows),lambda t:t.to(dev))
                                        with amp_autocast(dev,True):
                                            out=evaluate_prepared(mod,batch)
                                            loss,parts=prepared_objective(out,batch,value_bins=mod.value_bins,aux_coefficient=aux_coef)
                                        w=len(sub_idx)/wave_n
                                        (loss*w).backward()
                                        res=(loss.detach().cpu(),parts['economy_nll'].detach().cpu() if 'economy_nll' in parts else torch.zeros(()),parts['layout_nll'].detach().cpu() if 'layout_nll' in parts else torch.zeros(()),w)
                                    if dev_idx>0:torch.cuda.synchronize(dev)
                                    return res
                                shard_vals=[f.result() for f in [dp_pool.submit(run_bc_shard,g,c) for g,c in enumerate(wave)]]
                                for rep in replicas:
                                    for p_src,p_rep in zip(model.parameters(),rep.parameters()):
                                        if p_rep.grad is None:continue
                                        gm=p_rep.grad.to(primary_dev,non_blocking=True)
                                        if p_src.grad is None:p_src.grad=gm
                                        else:p_src.grad.add_(gm)
                                        p_rep.grad=None
                                w_loss=sum(v[0]*v[3] for v in shard_vals).to(primary_dev)
                                w_econ=sum(v[1]*v[3] for v in shard_vals).to(primary_dev)
                                w_lay=sum(v[2]*v[3] for v in shard_vals).to(primary_dev)
                                norms=[torch.nn.utils.clip_grad_norm_(ps,.5,error_if_nonfinite=False).to(primary_dev) for ps in groups.values()]
                                if not torch.isfinite(torch.stack([w_loss,*norms])).all():raise FloatingPointError('Nonfinite BC gradient/loss')
                                opt.step();steps+=1;seen+=wave_n
                                totals.append(torch.stack([w_loss,w_econ,w_lay]))
                        values=torch.stack(totals).mean(0).cpu().tolist()
                        progress(dict(phase='behavior_cloning',epoch=epoch,epochs=epochs,block=block+1,blocks=len(blocks),
                            training_rooms=split['training_rooms'],validation_rooms=split['validation_rooms'],block_seconds=time.perf_counter()-tick,
                            loss=values[0],economy_nll=values[1],layout_nll=values[2],elapsed=time.time()-start,
                            peak_cuda_gib=torch.cuda.max_memory_allocated(primary_dev)/2**30,shared_prefetch_peak_gib=prefetch.peak_reserved_bytes/2**30))
                        if (block+1)%20==0 or block+1==len(blocks) or (output/'stop.request').exists():checkpoint(epoch,block+1)
                        del rows;gc.collect()
                        if (output/'stop.request').exists():progress(dict(phase='stopped_at_block_boundary',epoch=epoch,block=block+1));return
                progress(dict(phase='validating',epoch=epoch,epochs=epochs))
                val=validate(model,paths,split['validation_indices'],stream,workers,device=primary_dev)
                atomic_json(output/f'validation_{epoch:02d}.json',dict(epoch=epoch,**val))
                if val['selection_score']<best_score:
                    best_score=val['selection_score'];best_epoch=epoch
                    provenance['bc_best']=dict(epoch=epoch,validation=val)
                    save(output/'best.pt',model,opt,bc_cfg,0,None,provenance=provenance)
                checkpoint(epoch+1,0)
                progress(dict(phase='epoch_validated',epoch=epoch,epochs=epochs,best_epoch=best_epoch,best_score=best_score,validation=val))
            # Export the selected policy, with a new PPO optimizer and its own immutable BC anchor.
            best=torch.load(output/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(best['state_dict'],strict=True)
            provenance=best['provenance'];provenance['bc_origin'].update(completed=True,epochs=epochs,selected_epoch=best_epoch,
                optimizer_steps=steps,sample_presentations=seen,elapsed=time.time()-start)
            final_cfg=dict(ppo_cfg,reference_checkpoint=str((output/'best.pt').relative_to(ROOT)).replace('\\','/'),reference_sha256=digest(output/'best.pt'))
            validate_config(final_cfg);atomic_json(Path(export_config) if export_config else ROOT/'config/ppo-coop-seat-bc10.json',final_cfg)
            fresh,_=make_optimizer(model,final_cfg);save(output/'ppo-init.pt',model,fresh,final_cfg,0,None,provenance=provenance)
            check,newopt,_,p=load(output/'ppo-init.pt',catalog,'cpu')
            if newopt.state or p['extra']['update']!=0:raise AssertionError('PPO optimizer was not reset')
            if any(not torch.equal(t.cpu(),check.state_dict()[n]) for n,t in model.state_dict().items()):raise AssertionError('Best export mismatch')
            progress(dict(phase='bc_complete_ready_for_ppo',epochs=epochs,best_epoch=best_epoch,best_score=best_score,
                training_rooms=split['training_rooms'],validation_rooms=split['validation_rooms'],elapsed=time.time()-start,
                export=str(output/'ppo-init.pt'),export_sha256=digest(output/'ppo-init.pt'),ppo_started=False))
    except BaseException as e:progress(dict(phase='failed_paused',error=repr(e)));raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,default=ROOT/'datasets/bot600_full_inventory_20261203')
    parser.add_argument('--config',type=Path,default=ROOT/'config/ppo-coop-seat.json')
    parser.add_argument('--export-config',type=Path,default=ROOT/'config/ppo-coop-seat-bc10.json')
    parser.add_argument('--initial',type=Path,default=ROOT/'initial/random-full-inventory.pt')
    parser.add_argument('--epochs',type=int,default=10)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--devices',default=None)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();configure(20261204)
    cfg=json.loads(args.config.read_text());validate_config(cfg)
    train(args.dataset,args.output.resolve(),cfg,args.epochs,args.workers,args.resume,export_config=args.export_config,initial_checkpoint=args.initial,explicit_devices=args.devices)


if __name__=='__main__':main()
