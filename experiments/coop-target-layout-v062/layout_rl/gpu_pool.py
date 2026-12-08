"""CPU simulation/encoding, reusable shared RAM, overlapped GPU policy batches.

The dispatcher continues receiving and packing observations while a single GPU
policy thread runs. At most two inference batches are queued. CPU trajectories
remain pageable; only the bounded copy staging buffers are pinned.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from multiprocessing.connection import wait
import time
import numpy as np
import torch
from .pool import LayoutPool,actor_worker,accrue
from .observation import pack_observations,pad_pointer_mask
from .rollout_storage import RolloutArena,BYTES_PER_TOKEN


class SharedObservationConnection:
    def __init__(self,conn):self.conn=conn;self.segment=None
    def recv(self):return self.conn.recv()
    def send(self,msg):
        if msg[0]!='obs':self.conn.send(msg);return
        _,slot,meta,spec,observation=msg
        size=sum(a.nbytes for a in observation)
        if self.segment is None or self.segment.size<size:
            if self.segment is not None:self.segment.close();self.segment.unlink()
            self.segment=shared_memory.SharedMemory(create=True,size=1<<max(17,(size-1).bit_length()))
        fields=[];offset=0
        for array in observation:
            contiguous=np.ascontiguousarray(array)
            self.segment.buf[offset:offset+array.nbytes]=contiguous.view(np.uint8).reshape(-1)
            fields.append(dict(shape=array.shape,dtype=array.dtype.str,offset=offset,nbytes=array.nbytes));offset+=array.nbytes
        self.conn.send(('obs_shared',slot,meta,spec,dict(name=self.segment.name,size=size,fields=fields)))
    def close(self):
        if self.segment is not None:self.segment.close();self.segment.unlink();self.segment=None
        self.conn.close()


def shared_actor_worker(slot,conn,worker_priority,battle_audit,trace_dir):
    actor_worker(slot,SharedObservationConnection(conn),worker_priority,battle_audit,trace_dir)


class AsyncGPUPool(LayoutPool):
    def __init__(self,*args,**kwargs):
        self.shared_segments={};self.copy_stream=None;self.inference_stream=None;self._gpu_slots={}
        super().__init__(*args,**kwargs,worker_target=shared_actor_worker)

    def close(self):
        super().close()
        for segment in self.shared_segments.values():segment.close()
        self.shared_segments.clear()
        if hasattr(self,'_gpu_slots'):self._gpu_slots.clear()

    def _read(self,slot,descriptor):
        segment=self.shared_segments.get(slot)
        if segment is None or segment.name!=descriptor['name']:
            if segment is not None:segment.close()
            segment=shared_memory.SharedMemory(name=descriptor['name']);self.shared_segments[slot]=segment
        arrays=[]
        for field in descriptor['fields']:
            if field['offset']+field['nbytes']>segment.size:raise ValueError('Shared observation exceeds its segment')
            arrays.append(np.ndarray(field['shape'],dtype=field['dtype'],buffer=segment.buf,offset=field['offset']).copy())
        return tuple(arrays)

    def _ensure_gpu_slots(self,model,devs):
        from .model import TargetPolicy
        if not hasattr(self,'_gpu_slots'):self._gpu_slots={}
        slots=[]
        for idx,dev in enumerate(devs):
            slot=self._gpu_slots.get(dev)
            if slot is None:
                is_cuda=str(dev).startswith('cuda')
                slot=dict(
                    device=dev,
                    staging=None,
                    copy_stream=torch.cuda.Stream(device=dev) if is_cuda else None,
                    inference_stream=torch.cuda.Stream(device=dev) if is_cuda else None,
                    model=None,
                )
                self._gpu_slots[dev]=slot
            if idx==0:
                slot['model']=model
            else:
                replica=slot['model']
                if replica is None or replica.cfg!=model.cfg:
                    replica=TargetPolicy(model.catalog,model.cfg).to(dev)
                    slot['model']=replica
                with torch.no_grad():
                    for p_dst,p_src in zip(replica.parameters(),model.parameters()):
                        p_dst.data.copy_(p_src.data,non_blocking=True)
                    for b_dst,b_src in zip(replica.buffers(),model.buffers()):
                        b_dst.data.copy_(b_src.data,non_blocking=True)
                for m_dst,m_src in zip(replica.modules(),model.modules()):
                    if hasattr(m_src,'vectorized_embeddings'):
                        m_dst.vectorized_embeddings=m_src.vectorized_embeddings
                replica.cpu_layout_decode=getattr(model,'cpu_layout_decode',True)
                replica.eval()
                if str(dev).startswith('cuda'):
                    torch.cuda.synchronize(dev)
            slots.append(slot)
        return slots

    def _prepare_for(self,slots,observations,samplers,device,staging_holder=None,copy_stream=None):
        from .pinned_staging import PinnedStaging
        packed=pack_observations([o[2] for o in observations]);branches=[]
        for kind in ('economy','layout'):
            indices=[i for i,o in enumerate(observations) if o[0]['kind']==kind]
            if not indices:continue
            branch=dict(kind=kind,indices=indices)
            if kind=='economy':branch['uniforms']=torch.from_numpy(np.stack([samplers[slots[i]].random(4,dtype=np.float32) for i in indices]))
            else:branch['samplers']=[samplers[slots[i]] for i in indices]
            branches.append(branch)
        batch=dict(slots=slots,observations=observations,packed=packed,branches=branches)
        if str(device).startswith('cuda'):
            holder=self if staging_holder is None else staging_holder
            if isinstance(holder,dict):
                if holder.get('staging') is None:holder['staging']=PinnedStaging()
                staging=holder['staging']
            else:
                if not hasattr(holder,'staging'):holder.staging=PinnedStaging()
                staging=holder.staging
            cstream=self.copy_stream if copy_stream is None else copy_stream
            staging.reclaim();host,lease=staging.pin(packed)
            with torch.cuda.stream(cstream):
                batch['device']=tuple(t.to(device,non_blocking=True) for t in host)
                event=torch.cuda.Event();event.record(cstream)
            staging.track(event,lease);batch['event']=event
        else:batch['device']=packed
        return batch

    def _prepare(self,slots,observations,samplers,device):
        return self._prepare_for(slots,observations,samplers,device)

    def _predict_on(self,model,batch,version,temperature,bf16,device,inference_stream=None,layout_executor=None,compute_value=True):
        from contextlib import nullcontext
        from stronghold_rl.model import amp_autocast
        predicted={};layout_task=None;start=time.perf_counter()
        istream=self.inference_stream if inference_stream is None else inference_stream
        is_cuda=str(device).startswith('cuda')
        context=torch.cuda.stream(istream) if is_cuda else nullcontext()
        dev_ctx=torch.cuda.device(device) if is_cuda else nullcontext()
        with dev_ctx,context,torch.inference_mode():
            cat,cont,valid=batch['device']
            if 'event' in batch:
                istream.wait_event(batch['event'])
                for t in batch['device']:t.record_stream(istream)
            with amp_autocast(device,bf16):
                h=model.encode_tokens(cat,cont,valid,compute_value=compute_value)
                values=model.predict_values(h[:,1]).clone() if compute_value else h.new_zeros(len(h),dtype=torch.float32)
            for branch in batch['branches']:
                indices=branch['indices'];ix=torch.tensor(indices,device=device)
                specs=[batch['observations'][i][1] for i in indices]
                encoded=(h.index_select(0,ix),values.index_select(0,ix))
                # Economy decoding uses only the input shape when encoding is supplied.
                bc=cat.index_select(0,ix)
                if branch['kind']=='economy':
                    out=model.act_batch_tensors(bc,None,None,specs,deterministic=temperature==0,temperature=temperature,
                        device=device,amp_bf16=bf16,sample_uniforms=branch['uniforms'],encoded=encoded)
                    for j,i in enumerate(indices):
                        action=[int(out[k][j]) for k in ('a_type','a_src','a_tgt','a_opt')]
                        extra={k:out[k][j].clone() for k in ('type_mask','has_src','band_mask','has_band','has_tgt','opt_mask','has_opt')}
                        own_tokens=len(batch['observations'][i][2][0])//5
                        for key in ('src_mask','tgt_mask'):
                            m=out[key][j]
                            extra[key]=(pad_pointer_mask(m,own_tokens) if len(m)!=own_tokens else m).clone()
                        extra.update(zip(('a_type','a_src','a_tgt','a_opt'),action))
                        predicted[i]=( ('act',version,*action),extra,float(out['log_prob'][j]),float(out['value'][j]) )
                elif layout_executor is not None and getattr(model,'cpu_layout_decode',True) and torch.device(device).type!='cpu':
                    bf=cont.index_select(0,ix)
                    prepared_layout=model.prepare_layout_cpu(specs,encoded=encoded,cat=bc,cont=bf,device=device,bf16=bf16)
                    layout_task=(layout_executor.submit(model.decode_layout_cpu,specs,branch['samplers'],prepared_layout,temperature=temperature),indices)
                else:
                    bf=cont.index_select(0,ix)
                    out=model.act_layout(bc,bf,None,specs,branch['samplers'],temperature=temperature,device=device,bf16=bf16,encoded=encoded)
                    for j,i in enumerate(indices):
                        predicted[i]=( ('layout',version,out['plans'][j]),dict(layout=out['records'][j],a_type=-1),float(out['log_prob'][j]),float(out['value'][j]) )
        elapsed=time.perf_counter()-start
        if layout_executor is not None:return predicted,layout_task,elapsed
        return predicted,elapsed

    def _predict(self,model,batch,version,temperature,bf16,device,layout_executor=None,compute_value=True):
        return self._predict_on(model,batch,version,temperature,bf16,device,self.inference_stream,layout_executor,compute_value)

    def collect(self,model,cases,*,version=0,temperature=.7,cap=80,training=False,bf16=False,device='cuda',devices=None,result_callback=None,progress_callback=None,skip_failed_rooms=False,error_callback=None):
        if temperature<0 or (training and temperature!=1):raise ValueError('Invalid sampling temperature')
        devs=list(devices) if devices else [device]
        multi_gpu=len(devs)>1
        if not multi_gpu and str(device).startswith('cuda') and self.copy_stream is None:
            self.copy_stream=torch.cuda.Stream(device=device);self.inference_stream=torch.cuda.Stream(device=device)
        model.eval();queue=deque(cases);inflight=set();ready={};buffers={};samplers={};rounds={};pending=[];pending_layouts=[]
        next_dev=0
        results=[];episodes=[];failures=[];active_cases={};replacement_index=0;items=batches=0;gpu_seconds=0.;peak_ready=peak_pending=0
        observation_raw_bytes=observation_stored_bytes=0;arena=RolloutArena()
        start=last_report=last_event=time.monotonic();ready_since=None
        def launch(slot):
            if queue:
                case=queue.popleft();active_cases[slot]=case;buffers[slot]=[];samplers[slot]=np.random.default_rng(int(case['seed'])^0x519A17)
                self.conns[slot].send(('reset',case,version,cap));inflight.add(slot)
        def record_item(slot,meta,raw,message,extra,old_lp,value):
            nonlocal observation_raw_bytes,observation_stored_bytes
            self.conns[slot].send(message);inflight.add(slot)
            if training:
                accrue(buffers[slot],meta['progress'],meta['timeouts'])
                raw_observation=arena.append(*raw)
                size=len(raw[0])*BYTES_PER_TOKEN
                observation_raw_bytes+=size;observation_stored_bytes+=size
                buffers[slot].append(dict(meta,raw_observation=raw_observation,
                    old_log_prob=old_lp,value=value,reward=-.0002 if meta['phase']=='PREP' else 0.,done=False,round_end=False,discount=1.,**extra))
        for slot in range(min(self.workers,len(queue))):launch(slot)
        from contextlib import ExitStack
        with ExitStack() as stack:
            if multi_gpu:
                gpu_slots=self._ensure_gpu_slots(model,devs)
                executors=[stack.enter_context(ThreadPoolExecutor(max_workers=1,thread_name_prefix=f'gpu-policy-{g}')) for g in range(len(devs))]
                pending_by_dev=[deque() for _ in devs]
                layout_executor=stack.enter_context(ThreadPoolExecutor(max_workers=2*len(devs),thread_name_prefix='cpu-layout'))
            else:
                executor=stack.enter_context(ThreadPoolExecutor(max_workers=1,thread_name_prefix='gpu-policy'))
                layout_executor=stack.enter_context(ThreadPoolExecutor(max_workers=2,thread_name_prefix='cpu-layout'))
            while inflight or ready or pending or pending_layouts:
                i_p=0
                while i_p<len(pending):
                    if pending[i_p][0].done():
                        item=pending.pop(i_p)
                        if multi_gpu:
                            future,batch,dev_idx=item
                            pending_by_dev[dev_idx].remove(future)
                        else:
                            future,batch=item
                        res=future.result()
                        if len(res)==3:predicted,layout_task,seconds=res
                        else:predicted,seconds=res;layout_task=None
                        gpu_seconds+=seconds;batches+=1
                        for i,message_item in predicted.items():
                            slot=batch['slots'][i];meta,spec,raw=batch['observations'][i]
                            record_item(slot,meta,raw,*message_item);items+=1
                        if layout_task is not None:
                            fut,indices=layout_task
                            layout_items=[(batch['slots'][i],batch['observations'][i]) for i in indices]
                            pending_layouts.append((fut,layout_items))
                        del batch,predicted,layout_task,future
                    else:
                        i_p+=1
                i_l=0
                while i_l<len(pending_layouts):
                    if pending_layouts[i_l][0].done():
                        fut,layout_items=pending_layouts.pop(i_l);out=fut.result();last_event=time.monotonic()
                        for j,(slot,(meta,spec,raw)) in enumerate(layout_items):
                            record_item(slot,meta,raw,('layout',version,out['plans'][j]),dict(layout=out['records'][j],a_type=-1),float(out['log_prob'][j]),float(out['value'][j]))
                            items+=1
                        del out,layout_items,fut
                    else:
                        i_l+=1
                has_idle_gpu=any(not q for q in pending_by_dev) if multi_gpu else (not pending)
                timeout=.002 if (pending or ready or pending_layouts) else .2
                if ready and has_idle_gpu and ready_since is not None:
                    timeout=min(timeout,max(0.0,self.batch_ms/1000-(time.monotonic()-ready_since)))
                if inflight:readable=wait([self.conns[s] for s in inflight],timeout=timeout)
                else:
                    readable=[]
                    if not (ready and len(pending)<(2*len(devs) if multi_gpu else 2)):time.sleep(.001)
                for conn in readable:
                    msg=conn.recv();kind,slot=msg[:2];last_event=time.monotonic();inflight.discard(slot)
                    if kind=='obs_shared':
                        if not ready:ready_since=time.monotonic()
                        ready[slot]=(msg[2],msg[3],self._read(slot,msg[4]));rounds[slot]=msg[2]['round']
                    elif kind=='done':
                        result=msg[2]
                        active_cases.pop(slot,None)
                        result.update(policy_backend='gpu_async_multi' if multi_gpu else 'gpu_async',precision='bf16' if bf16 else 'float32')
                        if training:
                            accrue(buffers[slot],min(14,result['rounds_passed']),result['timeouts'],True,result);episodes.append(buffers.pop(slot))
                        else:buffers.pop(slot,None)
                        results.append(result);rounds.pop(slot,None)
                        if result_callback:result_callback(result)
                        launch(slot)
                    elif kind=='room_error' and skip_failed_rooms:
                        failed=active_cases.pop(slot)
                        if msg[2]['case']!=failed:raise RuntimeError('Room failure case mismatch')
                        discarded=len(buffers.pop(slot,[]));rounds.pop(slot,None);samplers.pop(slot,None)
                        error=dict(msg[2],event='room_skipped',worker=slot,version=version,
                            discarded_transitions=discarded,training=training)
                        if training:
                            # Reserved high-bit seed range, disjoint from normal train/dev seeds.
                            replacement_index+=1
                            replacement=dict(failed,seed=2147483648+int(version)*100000+replacement_index,
                                replaces_seed=failed['seed'],replacement_index=replacement_index)
                            queue.append(replacement);error['replacement_case']=replacement
                        failures.append(error)
                        if error_callback:error_callback(error)
                        launch(slot)
                    else:raise RuntimeError(msg)
                peak_ready=max(peak_ready,len(ready));now=time.monotonic()
                # While a GPU batch is active, require a full min_batch before pre-queueing
                # a second batch so small batches do not fragment GPU throughput or contend
                # for the main-process GIL. Once idle, flush on batch_ms.
                timeout_ready=ready_since is not None and (now-ready_since)>=self.batch_ms/1000
                has_idle_gpu=any(not q for q in pending_by_dev) if multi_gpu else (not pending)
                max_queued=2*len(devs) if multi_gpu else 2
                dispatch=ready and len(pending)<max_queued and (
                    len(ready)>=self.min_batch
                    or not inflight
                    or (has_idle_gpu and timeout_ready)
                )
                if dispatch:
                    slots=list(ready);observations=[ready.pop(s) for s in slots];ready_since=None
                    if multi_gpu:
                        dev_idx=min(range(len(devs)),key=lambda g:(len(pending_by_dev[g]),(g-next_dev)%len(devs)))
                        next_dev=(dev_idx+1)%len(devs)
                        slot_cfg=gpu_slots[dev_idx]
                        batch=self._prepare_for(slots,observations,samplers,slot_cfg['device'],slot_cfg,slot_cfg['copy_stream'])
                        fut=executors[dev_idx].submit(self._predict_on,slot_cfg['model'],batch,version,temperature,bf16,slot_cfg['device'],slot_cfg['inference_stream'],layout_executor,training)
                        pending.append((fut,batch,dev_idx));pending_by_dev[dev_idx].append(fut)
                    else:
                        batch=self._prepare(slots,observations,samplers,device)
                        pending.append((executor.submit(self._predict,model,batch,version,temperature,bf16,device,layout_executor,training),batch))
                    peak_pending=max(peak_pending,len(pending))
                if now-last_event>180:raise TimeoutError('No simulation event for 180 seconds')
                if now-last_report>=20:
                    if progress_callback:progress_callback(dict(event='rollout_progress',finished=len(results),planned=len(cases),actions=items,
                        sim_errors=len(failures),replacement_rooms=replacement_index,seconds=round(now-start,1),actions_per_sec=round(items/(now-start),1),avg_batch=round(items/max(1,batches),2),
                        rounds=list(rounds.values()),policy_backend='gpu_async_multi' if multi_gpu else 'gpu_async',queued_batches=len(pending),ready_observations=len(ready),
                        observation_raw_gib=observation_raw_bytes/2**30,observation_stored_gib=observation_stored_bytes/2**30))
                    last_report=now
        stats=dict(episodes=len(results),wins=sum(r['victory'] for r in results),win_rate=sum(r['victory'] for r in results)/max(1,len(cases)),
            avg_rounds=sum(r['rounds_passed'] for r in results)/max(1,len(results)),forced=sum(sum(r['forced']) for r in results),rejected=sum(r['rejected'] for r in results),
            actions=items,elapsed_sec=time.monotonic()-start,avg_batch=items/max(1,batches),inference_sec=gpu_seconds,sim_errors=len(failures),requested_episodes=len(cases),replacement_rooms=replacement_index,selection_eligible=not failures,break_cycles=False,temperature=temperature,
            policy_backend='gpu_async_multi' if multi_gpu else 'gpu_async',observation_transport='reusable_shared_memory',peak_pending_batches=peak_pending,peak_ready_observations=peak_ready,
            engine_patch_hits=sum(r.get('engine_patch_hits',0) for r in results))
        stats['layout']={k:sum(r.get('layout_stats',{}).get(k,0) for r in results) for k in ('attempts','complete','blocked','fallbacks','engine_moves','empty_ready')}
        stats['actions_per_sec']=items/max(1e-9,stats['elapsed_sec'])
        stats.update(trajectory_storage='raw-arena-v1' if training else None,
            observation_raw_gib=observation_raw_bytes/2**30,observation_stored_gib=observation_stored_bytes/2**30)
        return episodes,results,stats
