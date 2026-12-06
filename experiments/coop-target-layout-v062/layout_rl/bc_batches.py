"""CPU batch preparation, pinned-memory staging, and a separate CUDA copy stream.

The layout recurrence and losses are unchanged. All fixed teacher fields and
masks are validated on CPU once, instead of copied/synchronized per entity.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import torch
from torch.nn import functional as F
from .observation import pack_observations,pad_pointer_mask
from .ppo import MASK_KEYS,ACTION_KEYS
from .model import STASH
from .rollout_storage import row_observation
from stronghold_rl.codec import TYPE_MOVE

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
            for i,r in enumerate(records):
                length=len(r['choices'])
                for k in fields:fields[k][:length,i]=r[k]
                masks[:length,i]=r['masks']
            if not masks.gather(2,fields['choices'][:,:,None]).all():raise ValueError('Stored layout choice violates its rollout mask')
            tensors['layout']=dict(**fields,masks=masks,active=torch.arange(steps)[:,None]<lengths[None,:],lengths=lengths)
            live=[i for i in indices if len(rows[i]['layout']['choices'])]
            if live:reductions[kind]=dict(indices=torch.tensor(live),scale=torch.tensor([len(rows[i]['layout']['choices']) for i in live]))
        branches.append(dict(kind=kind,tensors=tensors,indices=torch.tensor(indices)));order.extend(indices)
    return dict(observations=common,branches=branches,restore=torch.argsort(torch.tensor(order)),reductions=reductions,
                returns=torch.tensor([r['returns'] for r in rows],dtype=torch.float32),size=len(rows))

def weighted_economy_entropy(out,a_type,move_entropy_weights=None):
    if not move_entropy_weights:
        return out['type_ent']+out['band_ent']+.5*out['src_ent']+.15*out['tgt_ent']+.15*out['opt_ent']
    is_move=a_type==TYPE_MOVE
    type_w=torch.where(is_move,float(move_entropy_weights.get('type',1.)),1.)
    src_w=torch.where(is_move,float(move_entropy_weights.get('src',.5)),.5)
    tgt_w=torch.where(is_move,float(move_entropy_weights.get('tgt',.15)),.15)
    opt_w=torch.where(is_move,float(move_entropy_weights.get('opt',.15)),.15)
    return type_w*out['type_ent']+out['band_ent']+src_w*out['src_ent']+tgt_w*out['tgt_ent']+opt_w*out['opt_ent']

def evaluate_prepared(model,batch,*,compute_value=True,move_entropy_weights=None):
    outputs=[]
    cat,cont,valid=batch['observations']
    h_all=model.encode_tokens(cat,cont,valid,compute_value=compute_value)
    values=model.predict_values(h_all[:,1]).clone() if compute_value else h_all.new_zeros(len(h_all),dtype=torch.float32)
    for branch in batch['branches']:
        t=branch['tensors'];indices=branch['indices']
        h=h_all.index_select(0,indices);value=values.index_select(0,indices)
        if branch['kind']=='economy':
            out=model.evaluate_batch(t,encoded=(h,value),compute_preds=False)
            out['full_entropy']=out['entropy']
            out['entropy']=weighted_economy_entropy(out,t['a_type'],move_entropy_weights)
        else:
            keys,hidden=model._layout_context(h);record=t['layout'];b=len(h);steps=len(record['active'])
            lp=torch.zeros(b,device=h.device);entropy=torch.zeros_like(lp)
            if steps:
                index=torch.arange(b,device=h.device);scale=math.sqrt(model.layout_width)
                units=model.layout_unit(h[index[None,:],record['source']]+model.entity_emb(record['entity'])+model.layout_kind(record['kind']))
                for step in range(steps):
                    active=record['active'][step];selected=record['choices'][step];unit=units[step]
                    logits=torch.einsum('bd,bkd->bk',torch.tanh(unit+hidden),keys)/scale
                    logs=F.log_softmax(logits.float().masked_fill(~record['masks'][step],-1e9),-1)
                    lp=lp+logs.gather(1,selected[:,None]).squeeze(1)*active
                    entropy=entropy-(logs*logs.exp()).sum(-1)*active
                    hidden=torch.where(active[:,None],model.layout_gru(unit+keys[index,selected],hidden),hidden)
            out=dict(log_prob=lp,entropy=entropy/record['lengths'].clamp_min(1),value=value)
            out['full_entropy']=out['entropy']
        outputs.append(out)
    return {k:torch.cat([out[k] for out in outputs]).index_select(0,batch['restore']) for k in ('log_prob','entropy','full_entropy','value')}

def prepared_objective(out,batch):
    parts={};terms=[]
    for kind,group in batch['reductions'].items():
        nll=(-out['log_prob'][group['indices']]/group['scale']).mean()
        parts[kind+'_nll']=nll;terms.append(nll)
    if not terms:raise ValueError('BC minibatch has no teacher action')
    value=F.mse_loss(out['value'],batch['returns']);parts['value_mse']=value
    return sum(terms)+.25*value,parts

class CudaBatchPrefetch:
    """Two CPU batches queued ahead, one next batch copied on a CUDA stream."""
    def __init__(self,rows,order,batch_size=256,device='cuda',copy_stream=None,*,workers=2,prefetch=3):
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
