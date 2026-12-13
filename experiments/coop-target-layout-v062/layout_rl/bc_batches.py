"""CPU batch preparation, pinned-memory staging, and a separate CUDA copy stream.

The layout recurrence and losses are unchanged. All fixed teacher fields and
masks are validated on CPU once, instead of copied/synchronized per entity.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import torch
from torch.nn import functional as F
from .observation import pack_observations,pad_pointer_mask
from .ppo import MASK_KEYS,ACTION_KEYS
from .model import STASH
from .rollout_storage import row_observation
from .distributional import two_hot_loss, auxiliary_loss

AUX_KEYS=('aux_victory','aux_rounds','aux_boss_dmg','aux_next_lp_loss')

def map_tensors(obj,fn):
    if isinstance(obj,torch.Tensor):return fn(obj)
    if isinstance(obj,dict):return {k:map_tensors(v,fn) for k,v in obj.items()}
    if isinstance(obj,list):return [map_tensors(v,fn) for v in obj]
    if isinstance(obj,tuple):return tuple(map_tensors(v,fn) for v in obj)
    return obj

def prepare_batch(rows):
    branches=[];order=[];reductions={}
    common=pack_observations([row_observation(r) for r in rows])
    n=common[0].shape[1]//5
    for kind in ('economy','layout'):
        indices=[i for i,r in enumerate(rows) if r['kind']==kind]
        if not indices:continue
        selected=[rows[i] for i in indices]
        tensors={}
        if kind=='economy':
            for k in MASK_KEYS:
                if k in ('src_mask','tgt_mask') and not all(len(r[k])==n for r in selected):
                    tensors[k]=torch.stack([pad_pointer_mask(r[k],n) for r in selected])
                else:
                    tensors[k]=torch.stack([r[k] for r in selected])
            tensors.update({k:torch.tensor([r[k] for r in selected]) for k in ACTION_KEYS})
            reductions[kind]=dict(indices=torch.tensor(indices),scale=torch.ones(len(indices)))
        else:
            records=[r['layout'] for r in selected];lengths=torch.tensor([len(r['choices']) for r in records]);steps=int(lengths.max())
            shape=(steps,len(records));fields={k:torch.zeros(shape,dtype=torch.long) for k in ('source','entity','kind','choices')}
            fields['choices'].fill_(STASH);masks=torch.zeros((*shape,145),dtype=torch.bool);masks[:,:,STASH]=True
            old_step_log_probs=torch.zeros(shape,dtype=torch.float32)
            has_old_step_log_probs=all('old_step_log_probs' in r for r in records)
            for i,r in enumerate(records):
                length=len(r['choices'])
                for k in fields:fields[k][:length,i]=r[k]
                masks[:length,i]=r['masks']
                if 'old_step_log_probs' in r:old_step_log_probs[:length,i]=r['old_step_log_probs']
            if not masks.gather(2,fields['choices'][:,:,None]).all():raise ValueError('Stored layout choice violates its rollout mask')
            tensors['layout']=dict(**fields,masks=masks,active=torch.arange(steps)[:,None]<lengths[None,:],lengths=lengths,
                old_step_log_probs=old_step_log_probs,has_old_step_log_probs=has_old_step_log_probs)
            live=[i for i in indices if len(rows[i]['layout']['choices'])]
            if live:reductions[kind]=dict(indices=torch.tensor(live),scale=torch.tensor([len(rows[i]['layout']['choices']) for i in live]))
        branches.append(dict(kind=kind,tensors=tensors,indices=torch.tensor(indices)));order.extend(indices)
    batch=dict(observations=common,branches=branches,restore=torch.argsort(torch.tensor(order)),reductions=reductions,
                returns=torch.tensor([r['returns'] for r in rows],dtype=torch.float32),
                bc_weight=torch.tensor([float(r.get('bc_weight',1.0)) for r in rows],dtype=torch.float32),
                size=len(rows))
    if 'personal_return' in rows[0]:
        for key in ('personal_return','team_return'):
            batch[key]=torch.tensor([r[key] for r in rows],dtype=torch.float32)
    if 'coop_target' in rows[0]:
        from .joint_aux import pack_targets
        batch['coop']=pack_targets(rows)
    has_aux=bool(rows) and all(k in r for r in rows for k in AUX_KEYS)
    batch['has_aux']=has_aux
    if has_aux:
        for k in AUX_KEYS:batch[k]=torch.tensor([float(r[k]) for r in rows],dtype=torch.float32)
    return batch

def evaluate_prepared(model,batch,*,compute_value=True,return_features=False):
    outputs=[];layout_steps=None
    cat,cont,valid=batch['observations']
    h_all=model.encode_tokens(cat,cont,valid,compute_value=compute_value)
    values=model.predict_values(h_all[:,1]).clone() if compute_value else h_all.new_zeros(len(h_all),dtype=torch.float32)
    for branch in batch['branches']:
        t=branch['tensors'];indices=branch['indices']
        h=h_all.index_select(0,indices);value=values.index_select(0,indices)
        if branch['kind']=='economy':
            out=model.evaluate_batch(t,encoded=(h,value),compute_preds=False)
            out['full_entropy']=out['entropy']
            out['entropy']=out['type_ent']+out['band_ent']+.5*out['src_ent']+.15*out['tgt_ent']+.15*out['opt_ent']
        else:
            with (torch.amp.autocast('cuda',enabled=False) if h.device.type=='cuda' else nullcontext()):
                h32=h.float()
                keys,hidden=model._layout_context(h32);record=t['layout'];b=len(h32);steps=len(record['active'])
                stage_idx,is_boss=model._layout_stage_boss(cat.index_select(0,indices),cont.index_select(0,indices))
                tile_occ=torch.zeros((b,36,model.layout_width),dtype=keys.dtype,device=h32.device)
                lp=torch.zeros(b,device=h32.device);entropy=torch.zeros_like(lp);step_lps=[]
                if steps:
                    index=torch.arange(b,device=h32.device)
                    units=model.layout_unit(h32[index[None,:],record['source']]+model.entity_emb(record['entity'])+model.layout_kind(record['kind']))
                    for step in range(steps):
                        active=record['active'][step];selected=record['choices'][step];unit=units[step]
                        r_idx=model.entity_range_idx[record['entity'][step]]
                        geom_step=model.range_geom_table[stage_idx,is_boss,r_idx]
                        logits=model._layout_step_logits(torch.tanh(unit+hidden),keys,tile_occ,geom_step)
                        logs=F.log_softmax(logits.float().masked_fill(~record['masks'][step],-1e9),-1)
                        step_lp=logs.gather(1,selected[:,None]).squeeze(1)
                        lp=lp+step_lp*active;step_lps.append(step_lp)
                        entropy=entropy-(logs*logs.exp()).sum(-1)*active
                        hidden,tile_occ=model._layout_step_update(unit,selected,active,keys,hidden,tile_occ,geom_step,r_idx)
                out=dict(log_prob=lp,entropy=entropy/record['lengths'].clamp_min(1),value=value)
            out['full_entropy']=out['entropy']
            layout_steps=dict(indices=indices.to(h.device),
                step_log_probs=torch.stack(step_lps) if step_lps else lp.new_zeros((0,b)),
                old_step_log_probs=record['old_step_log_probs'].to(h.device),
                active=record['active'].to(h.device),lengths=record['lengths'].to(h.device),
                has_old=record['has_old_step_log_probs'])
        outputs.append(out)
    merged={k:torch.cat([out[k] for out in outputs]).index_select(0,batch['restore']) for k in ('log_prob','entropy','full_entropy','value')}
    if compute_value:
        if hasattr(model,'critic_personal'):merged['personal_value']=model.predict_personal_values()
        if hasattr(model,'predict_value_logits'):merged['value_logits']=model.predict_value_logits().clone()
        if hasattr(model,'predict_aux'):merged['aux_raw']=model.predict_aux(h_all[:,1])
    if return_features:merged['public_features']=h_all[:,1]
    if layout_steps is not None:merged['layout_steps']=layout_steps
    return merged

def prepared_objective(out,batch,*,value_bins=None,aux_coefficient=0.25):
    parts={};terms=[]
    for kind,group in batch['reductions'].items():
        per_item=-out['log_prob'][group['indices']]/group['scale']
        if 'bc_weight' in batch:
            w=batch['bc_weight'][group['indices']].to(per_item.dtype)
            nll=(per_item*w).sum()/w.sum().clamp_min(1e-6)
        else:
            nll=per_item.mean()
        parts[kind+'_nll']=nll;terms.append(nll)
    if not terms:raise ValueError('BC minibatch has no teacher action')
    value_mse=F.mse_loss(out['value'],batch['returns']);parts['value_mse']=value_mse
    if value_bins is not None and 'value_logits' in out:
        value_loss=two_hot_loss(out['value_logits'],batch['returns'],value_bins)
        parts['value_ce']=value_loss
    else:
        value_loss=value_mse
    total=sum(terms)+.25*value_loss
    if aux_coefficient>0 and batch.get('has_aux') and 'aux_raw' in out:
        aux_loss,aux_parts=auxiliary_loss(out['aux_raw'],batch)
        parts.update(aux_parts)
        total=total+aux_coefficient*aux_loss
    return total,parts

class CudaBatchPrefetch:
    """Two CPU batches queued ahead, one next batch copied on a CUDA stream."""
    def __init__(self,rows,order,batch_size=256,device='cuda',copy_stream=None,*,workers=4,prefetch=4):
        self.rows=rows;self.order=order.tolist();self.batch_size=batch_size;self.device=device
        self.count=math.ceil(len(order)/batch_size);self.submit_at=0;self.futures=[];self.retained=[]
        self.prefetch=max(2,int(prefetch))
        from .pinned_staging import PinnedStaging
        self.staging=PinnedStaging()
        self.pool=ThreadPoolExecutor(max_workers=max(1,int(workers)),thread_name_prefix='pinned-batch')
        self.stream=copy_stream if copy_stream is not None else torch.cuda.Stream(device=device)
        self.next_batch=None;self.next_event=None
        try:self._fill();self._load()
        except BaseException:self.close();raise
    def _prepare(self,indices):
        return self.staging.pin(prepare_batch([self.rows[i] for i in indices]))
    def _fill(self):
        while len(self.futures)<self.prefetch and self.submit_at<self.count:
            start=self.submit_at*self.batch_size
            self.futures.append(self.pool.submit(self._prepare,self.order[start:start+self.batch_size]));self.submit_at+=1
    def _load(self):
        self.staging.reclaim()
        if not self.futures:self.next_batch=None;return
        host,lease=self.futures.pop(0).result();self._fill()
        with torch.cuda.stream(self.stream):
            self.next_batch=map_tensors(host,lambda t:t.to(self.device,non_blocking=True))
            self.next_event=torch.cuda.Event();self.next_event.record(self.stream)
        self.staging.track(self.next_event,lease)
    def __iter__(self):return self
    def __next__(self):
        if self.next_batch is None:raise StopIteration
        batch=self.next_batch;stream=torch.cuda.current_stream(self.device);stream.wait_event(self.next_event)
        map_tensors(batch,lambda t:t.record_stream(stream))
        self._load()
        return batch
    def close(self):
        self.pool.shutdown(wait=True,cancel_futures=True)
        self.stream.synchronize();self.staging.reclaim();self.next_batch=None;self.futures.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
