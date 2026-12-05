"""CPU simulation/encoding, reusable shared RAM, overlapped GPU policy batches.

The dispatcher continues receiving and packing observations while a single GPU
policy thread runs. At most two inference batches are queued. CPU trajectories
remain pageable; only the bounded copy staging buffers are pinned.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory
from multiprocessing.connection import wait
import threading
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
        self.shared_segments={};self.copy_stream=None;self.inference_stream=None
        self._collector_thread=None;self._stop_event=None;self._pause_requested=None;self._paused_ack=None
        self._state_cond=None;self._queue_cond=None;self._completed=None;self._collector_error=None
        self._inference_model=None;self._model_lock=None;self._last_infer_event=None;self._policy_version=0
        super().__init__(*args,**kwargs,worker_target=shared_actor_worker)

    def close(self):
        self.stop_continuous()
        super().close()
        for segment in self.shared_segments.values():segment.close()
        self.shared_segments.clear()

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

    def _prepare(self,slots,observations,samplers,device):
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
        if device.startswith('cuda'):
            if not hasattr(self,'staging'):self.staging=PinnedStaging()
            self.staging.reclaim();host,lease=self.staging.pin(packed)
            with torch.cuda.stream(self.copy_stream):
                batch['device']=tuple(t.to(device,non_blocking=True) for t in host)
                event=torch.cuda.Event();event.record(self.copy_stream)
            self.staging.track(event,lease);batch['event']=event
        else:batch['device']=packed
        return batch

    def _predict(self,model,batch,version,temperature,bf16,device,layout_executor=None,*,slot_versions=None,model_lock=None):
        from contextlib import nullcontext
        from stronghold_rl.model import amp_autocast
        predicted={};layout_task=None;start=time.perf_counter()
        is_cuda=str(device).startswith('cuda') and self.inference_stream is not None
        context=torch.cuda.stream(self.inference_stream) if str(device).startswith('cuda') else nullcontext()
        lock_ctx=model_lock if model_lock is not None else nullcontext()
        infer_version=version
        with lock_ctx:
            if model_lock is not None:
                infer_version=self._policy_version
            with context,torch.inference_mode():
                cat,cont,valid=batch['device']
                if 'event' in batch:
                    self.inference_stream.wait_event(batch['event'])
                    for t in batch['device']:t.record_stream(self.inference_stream)
                with amp_autocast(device,bf16):
                    h=model.encode_tokens(cat,cont,valid)
                    values=model.predict_values(h[:,1]).clone()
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
                            reply_ver=slot_versions[i] if slot_versions is not None else version
                            action=[int(out[k][j]) for k in ('a_type','a_src','a_tgt','a_opt')]
                            extra={k:out[k][j].clone() for k in ('type_mask','has_src','band_mask','has_band','has_tgt','opt_mask','has_opt')}
                            own_tokens=len(batch['observations'][i][2][0])//5
                            for key in ('src_mask','tgt_mask'):
                                m=out[key][j]
                                extra[key]=(pad_pointer_mask(m,own_tokens) if len(m)!=own_tokens else m).clone()
                            extra.update(zip(('a_type','a_src','a_tgt','a_opt'),action))
                            predicted[i]=( ('act',reply_ver,*action),extra,float(out['log_prob'][j]),float(out['value'][j]) )
                    elif layout_executor is not None and getattr(model,'cpu_layout_decode',True) and torch.device(device).type!='cpu':
                        prepared_layout=model.prepare_layout_cpu(specs,encoded=encoded,device=device,bf16=bf16)
                        layout_task=(layout_executor.submit(model.decode_layout_cpu,specs,branch['samplers'],prepared_layout,temperature=temperature),indices)
                    else:
                        out=model.act_layout(bc,None,None,specs,branch['samplers'],temperature=temperature,device=device,bf16=bf16,encoded=encoded)
                        for j,i in enumerate(indices):
                            reply_ver=slot_versions[i] if slot_versions is not None else version
                            predicted[i]=( ('layout',reply_ver,out['plans'][j]),dict(layout=out['records'][j],a_type=-1),float(out['log_prob'][j]),float(out['value'][j]) )
                if model_lock is not None and is_cuda:
                    ev=torch.cuda.Event();ev.record(self.inference_stream);self._last_infer_event=ev
        elapsed=time.perf_counter()-start
        if model_lock is not None:return predicted,layout_task,elapsed,infer_version
        if layout_executor is not None:return predicted,layout_task,elapsed
        return predicted,elapsed

    def collect(self,model,cases,*,version=0,temperature=.7,cap=80,training=False,bf16=False,device='cuda',result_callback=None,progress_callback=None,skip_failed_rooms=False,error_callback=None):
        if temperature<0 or (training and temperature!=1):raise ValueError('Invalid sampling temperature')
        if device.startswith('cuda') and self.copy_stream is None:
            self.copy_stream=torch.cuda.Stream(device=device);self.inference_stream=torch.cuda.Stream(device=device)
        model.eval();queue=deque(cases);inflight=set();ready={};buffers={};samplers={};rounds={};pending=deque();pending_layouts=deque()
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
        with ThreadPoolExecutor(max_workers=1,thread_name_prefix='gpu-policy') as executor,ThreadPoolExecutor(max_workers=1,thread_name_prefix='cpu-layout') as layout_executor:
            while inflight or ready or pending or pending_layouts:
                while pending and pending[0][0].done():
                    future,batch=pending.popleft();res=future.result()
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
                while pending_layouts and pending_layouts[0][0].done():
                    fut,layout_items=pending_layouts.popleft();out=fut.result();last_event=time.monotonic()
                    for j,(slot,(meta,spec,raw)) in enumerate(layout_items):
                        record_item(slot,meta,raw,('layout',version,out['plans'][j]),dict(layout=out['records'][j],a_type=-1),float(out['log_prob'][j]),float(out['value'][j]))
                        items+=1
                    del out,layout_items,fut
                timeout=.002 if (pending or ready or pending_layouts) else .2
                if ready and not pending and ready_since is not None:
                    timeout=min(timeout,max(0.0,self.batch_ms/1000-(time.monotonic()-ready_since)))
                if inflight:readable=wait([self.conns[s] for s in inflight],timeout=timeout)
                else:
                    readable=[]
                    if not (ready and len(pending)<2):time.sleep(.001)
                for conn in readable:
                    msg=conn.recv();kind,slot=msg[:2];last_event=time.monotonic();inflight.discard(slot)
                    if kind=='obs_shared':
                        if not ready:ready_since=time.monotonic()
                        ready[slot]=(msg[2],msg[3],self._read(slot,msg[4]));rounds[slot]=msg[2]['round']
                    elif kind=='done':
                        result=msg[2]
                        active_cases.pop(slot,None)
                        result.update(policy_backend='gpu_async',precision='bf16' if bf16 else 'float32')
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
                dispatch=ready and len(pending)<2 and (
                    len(ready)>=self.min_batch
                    or not inflight
                    or (not pending and timeout_ready)
                )
                if dispatch:
                    slots=list(ready);observations=[ready.pop(s) for s in slots];ready_since=None
                    batch=self._prepare(slots,observations,samplers,device)
                    pending.append((executor.submit(self._predict,model,batch,version,temperature,bf16,device,layout_executor),batch));peak_pending=max(peak_pending,len(pending))
                if now-last_event>180:raise TimeoutError('No simulation event for 180 seconds')
                if now-last_report>=20:
                    if progress_callback:progress_callback(dict(event='rollout_progress',finished=len(results),planned=len(cases),actions=items,
                        sim_errors=len(failures),replacement_rooms=replacement_index,seconds=round(now-start,1),actions_per_sec=round(items/(now-start),1),avg_batch=round(items/max(1,batches),2),
                        rounds=list(rounds.values()),policy_backend='gpu_async',queued_batches=len(pending),ready_observations=len(ready),
                        observation_raw_gib=observation_raw_bytes/2**30,observation_stored_gib=observation_stored_bytes/2**30))
                    last_report=now
        stats=dict(episodes=len(results),wins=sum(r['victory'] for r in results),win_rate=sum(r['victory'] for r in results)/max(1,len(cases)),
            avg_rounds=sum(r['rounds_passed'] for r in results)/max(1,len(results)),forced=sum(sum(r['forced']) for r in results),rejected=sum(r['rejected'] for r in results),
            actions=items,elapsed_sec=time.monotonic()-start,avg_batch=items/max(1,batches),inference_sec=gpu_seconds,sim_errors=len(failures),requested_episodes=len(cases),replacement_rooms=replacement_index,selection_eligible=not failures,break_cycles=False,temperature=temperature,
            policy_backend='gpu_async',observation_transport='reusable_shared_memory',peak_pending_batches=peak_pending,peak_ready_observations=peak_ready,
            engine_patch_hits=sum(r.get('engine_patch_hits',0) for r in results))
        stats['layout']={k:sum(r.get('layout_stats',{}).get(k,0) for r in results) for k in ('attempts','complete','blocked','fallbacks','engine_moves','empty_ready')}
        stats['actions_per_sec']=items/max(1e-9,stats['elapsed_sec'])
        stats.update(trajectory_storage='raw-arena-v1' if training else None,
            observation_raw_gib=observation_raw_bytes/2**30,observation_stored_gib=observation_stored_bytes/2**30)
        return episodes,results,stats
    def start_continuous(self,inference_model,case_factory,*,version=0,temperature=1.,cap=80,training=True,bf16=False,device='cuda',skip_failed_rooms=False,result_callback=None,progress_callback=None,error_callback=None,max_queued_episodes=None):
        if temperature<0 or (training and temperature!=1):raise ValueError('Invalid sampling temperature')
        if self._collector_thread is not None and self._collector_thread.is_alive():
            raise RuntimeError('Continuous collector already running')
        if str(device).startswith('cuda') and self.copy_stream is None:
            self.copy_stream=torch.cuda.Stream(device=device);self.inference_stream=torch.cuda.Stream(device=device)
        inference_model.eval()
        self._inference_model=inference_model
        self._policy_version=int(version)
        self._model_lock=threading.Lock()
        self._last_infer_event=None
        self._stop_event=threading.Event()
        self._pause_requested=threading.Event()
        self._paused_ack=threading.Event()
        self._state_cond=threading.Condition()
        self._queue_cond=threading.Condition()
        self._completed=deque()
        self._collector_error=None
        self._max_queued_episodes=int(max_queued_episodes) if max_queued_episodes is not None else max(120,self.workers*4)
        self._window_actions=0;self._window_batches=0;self._window_gpu_sec=0.0;self._window_sim_errors=0
        self._window_peak_pending=0;self._window_peak_ready=0;self._window_replacement_rooms=0
        self._window_start=time.monotonic()
        self._collector_thread=threading.Thread(
            target=self._continuous_loop,
            args=(case_factory,float(temperature),int(cap),bool(training),bool(bf16),str(device),bool(skip_failed_rooms),result_callback,progress_callback,error_callback),
            name='continuous-collector',daemon=True)
        self._collector_thread.start()

    def _continuous_loop(self,case_factory,temperature,cap,training,bf16,device,skip_failed_rooms,result_callback,progress_callback,error_callback):
        case_iter=iter(case_factory)
        inflight=set();ready={};buffers={};samplers={};rounds={};pending=deque();pending_layouts=deque()
        active_cases={};slot_room_versions={};slot_step_versions={};slot_raw_bytes={};slot_stored_bytes={}
        idle_slots=deque();room_seq=0;replacement_index=0;items=batches=0;gpu_seconds=0.
        arena=RolloutArena();last_report=last_event=time.monotonic();ready_since=None
        def can_launch():
            if self._stop_event.is_set() or self._pause_requested.is_set():return False
            with self._queue_cond:return len(self._completed)<self._max_queued_episodes
        def launch(slot,case=None):
            nonlocal room_seq
            if not can_launch():
                if slot not in idle_slots:idle_slots.append(slot)
                return False
            if case is None:
                try:case=next(case_iter)
                except StopIteration:
                    if slot not in idle_slots:idle_slots.append(slot)
                    return False
            room_seq+=1;room_ver=room_seq
            active_cases[slot]=case;slot_room_versions[slot]=room_ver;slot_step_versions[slot]=[]
            buffers[slot]=[];slot_raw_bytes[slot]=0;slot_stored_bytes[slot]=0
            samplers[slot]=np.random.default_rng(int(case['seed'])^0x519A17)
            self.conns[slot].send(('reset',case,room_ver,cap));inflight.add(slot)
            return True
        def record_item(slot,reply_ver,infer_ver,meta,raw,message,extra,old_lp,value):
            self.conns[slot].send(message);inflight.add(slot)
            slot_step_versions[slot].append(int(infer_ver))
            if training:
                accrue(buffers[slot],meta['progress'],meta['timeouts'])
                raw_observation=arena.append(*raw)
                size=len(raw[0])*BYTES_PER_TOKEN
                slot_raw_bytes[slot]+=size;slot_stored_bytes[slot]+=size
                buffers[slot].append(dict(meta,raw_observation=raw_observation,policy_version=int(infer_ver),
                    old_log_prob=old_lp,value=value,reward=-.0002 if meta['phase']=='PREP' else 0.,done=False,round_end=False,discount=1.,**extra))
        try:
            for slot in range(self.workers):launch(slot)
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix='gpu-policy') as executor,ThreadPoolExecutor(max_workers=1,thread_name_prefix='cpu-layout') as layout_executor:
                while not self._stop_event.is_set():
                    if self._pause_requested.is_set() and not inflight and not pending and not pending_layouts:
                        self._paused_ack.set()
                        with self._state_cond:
                            while self._pause_requested.is_set() and not self._stop_event.is_set():
                                self._state_cond.wait(timeout=0.05)
                        if self._stop_event.is_set():break
                        self._paused_ack.clear()
                        last_event=time.monotonic()
                        if ready and ready_since is None:ready_since=time.monotonic()
                    while idle_slots and can_launch():
                        launch(idle_slots.popleft())
                    while pending and pending[0][0].done():
                        future,batch,batch_room_vers=pending.popleft();res=future.result()
                        if len(res)==4:predicted,layout_task,seconds,infer_ver=res
                        elif len(res)==3:predicted,layout_task,seconds=res;infer_ver=self._policy_version
                        else:predicted,seconds=res;layout_task=None;infer_ver=self._policy_version
                        gpu_seconds+=seconds;batches+=1
                        batch_items=0
                        for i,message_item in predicted.items():
                            slot=batch['slots'][i];meta,spec,raw=batch['observations'][i]
                            record_item(slot,batch_room_vers[i],infer_ver,meta,raw,*message_item);items+=1;batch_items+=1
                        if layout_task is not None:
                            fut,indices=layout_task
                            layout_items=[(batch['slots'][i],batch_room_vers[i],batch['observations'][i],infer_ver) for i in indices]
                            pending_layouts.append((fut,layout_items))
                        with self._queue_cond:
                            self._window_actions+=batch_items;self._window_batches+=1;self._window_gpu_sec+=seconds
                        del batch,predicted,layout_task,future
                    while pending_layouts and pending_layouts[0][0].done():
                        fut,layout_items=pending_layouts.popleft();out=fut.result();last_event=time.monotonic()
                        for j,(slot,reply_ver,(meta,spec,raw),infer_ver) in enumerate(layout_items):
                            record_item(slot,reply_ver,infer_ver,meta,raw,('layout',reply_ver,out['plans'][j]),dict(layout=out['records'][j],a_type=-1),float(out['log_prob'][j]),float(out['value'][j]))
                            items+=1
                        with self._queue_cond:
                            self._window_actions+=len(layout_items)
                        del out,layout_items,fut
                    timeout=.002 if (pending or ready or pending_layouts) else .05
                    if ready and not pending and not self._pause_requested.is_set() and ready_since is not None:
                        timeout=min(timeout,max(0.0,self.batch_ms/1000-(time.monotonic()-ready_since)))
                    if inflight:readable=wait([self.conns[s] for s in inflight],timeout=timeout)
                    else:
                        readable=[]
                        if not (ready and len(pending)<2 and not self._pause_requested.is_set()):time.sleep(.001)
                    for conn in readable:
                        msg=conn.recv();kind,slot=msg[:2];last_event=time.monotonic();inflight.discard(slot)
                        if kind=='obs_shared':
                            if not ready:ready_since=time.monotonic()
                            ready[slot]=(msg[2],msg[3],self._read(slot,msg[4]));rounds[slot]=msg[2]['round']
                        elif kind=='done':
                            result=msg[2]
                            active_cases.pop(slot,None);slot_room_versions.pop(slot,None);samplers.pop(slot,None);rounds.pop(slot,None)
                            step_vers=slot_step_versions.pop(slot,[])
                            ep=buffers.pop(slot,[])
                            raw_b=slot_raw_bytes.pop(slot,0);stored_b=slot_stored_bytes.pop(slot,0)
                            if step_vers:
                                result.update(start_policy_version=step_vers[0],end_policy_version=step_vers[-1],
                                    min_policy_version=min(step_vers),max_policy_version=max(step_vers))
                            result.update(policy_backend='gpu_async',one_step_lag=True,precision='bf16' if bf16 else 'float32')
                            if training:
                                accrue(ep,min(14,result['rounds_passed']),result['timeouts'],True,result)
                            arena.release_old_chunks()
                            if result_callback:result_callback(result)
                            with self._queue_cond:
                                self._completed.append((ep,result,raw_b,stored_b))
                                self._queue_cond.notify_all()
                            launch(slot)
                        elif kind=='room_error' and skip_failed_rooms:
                            failed=active_cases.pop(slot);slot_room_versions.pop(slot,None);slot_step_versions.pop(slot,None)
                            discarded=len(buffers.pop(slot,[]));rounds.pop(slot,None);samplers.pop(slot,None)
                            slot_raw_bytes.pop(slot,0);slot_stored_bytes.pop(slot,0)
                            replacement_index+=1
                            with self._model_lock:cur_ver=self._policy_version
                            replacement=dict(failed,seed=2147483648+int(cur_ver)*100000+replacement_index,
                                replaces_seed=failed['seed'],replacement_index=replacement_index)
                            error=dict(msg[2],event='room_skipped',worker=slot,version=cur_ver,
                                discarded_transitions=discarded,training=training,replacement_case=replacement)
                            with self._queue_cond:
                                self._window_sim_errors+=1;self._window_replacement_rooms+=1
                            if error_callback:error_callback(error)
                            launch(slot,case=replacement)
                        else:raise RuntimeError(msg)
                    now=time.monotonic()
                    with self._queue_cond:
                        self._window_peak_ready=max(self._window_peak_ready,len(ready))
                    timeout_ready=ready_since is not None and (now-ready_since)>=self.batch_ms/1000
                    dispatch=ready and not self._pause_requested.is_set() and len(pending)<2 and (
                        len(ready)>=self.min_batch
                        or not inflight
                        or (not pending and timeout_ready)
                    )
                    if dispatch:
                        slots=list(ready);observations=[ready.pop(s) for s in slots];ready_since=None
                        batch_room_vers=[slot_room_versions[s] for s in slots]
                        batch=self._prepare(slots,observations,samplers,device)
                        fut=executor.submit(self._predict,self._inference_model,batch,self._policy_version,temperature,bf16,device,layout_executor,slot_versions=batch_room_vers,model_lock=self._model_lock)
                        pending.append((fut,batch,batch_room_vers))
                        with self._queue_cond:
                            self._window_peak_pending=max(self._window_peak_pending,len(pending))
                    if (inflight or ready or pending or pending_layouts) and not self._pause_requested.is_set():
                        if now-last_event>180:raise TimeoutError('No simulation event for 180 seconds')
                    else:
                        last_event=now
                    if progress_callback and now-last_report>=20:
                        with self._queue_cond:queued_n=len(self._completed)
                        progress_callback(dict(event='rollout_progress',finished=queued_n,actions=items,
                            sim_errors=replacement_index,seconds=round(now-self._window_start,1),
                            avg_batch=round(items/max(1,batches),2),rounds=list(rounds.values()),
                            policy_backend='gpu_async',one_step_lag=True,queued_batches=len(pending),
                            ready_observations=len(ready),queued_episodes=queued_n,idle_workers=len(idle_slots)))
                        last_report=now
        except BaseException as exc:
            with self._queue_cond:
                self._collector_error=exc
                self._queue_cond.notify_all()
            if self._paused_ack is not None:self._paused_ack.set()

    def sync_weights(self,source_model,new_version,device='cuda'):
        if self._inference_model is None or self._model_lock is None:
            raise RuntimeError('Continuous collector not started')
        start=time.perf_counter()
        is_cuda=str(device).startswith('cuda') and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.current_stream(device).synchronize()
        with self._model_lock:
            if is_cuda and self._last_infer_event is not None:
                self._last_infer_event.synchronize()
            with torch.no_grad():
                for dst,src in zip(self._inference_model.parameters(),source_model.parameters()):
                    dst.copy_(src)
                for dst,src in zip(self._inference_model.buffers(),source_model.buffers()):
                    if dst.shape==src.shape and dst.dtype==src.dtype:
                        dst.copy_(src)
            if hasattr(self._inference_model,'_cpu_gru_cache'):
                self._inference_model._cpu_gru_cache=None
            if hasattr(self._inference_model,'_team_value'):
                self._inference_model._team_value=None
            if is_cuda and self.inference_stream is not None:
                copy_done=torch.cuda.Event()
                copy_done.record(torch.cuda.current_stream(device))
                self.inference_stream.wait_event(copy_done)
            self._policy_version=int(new_version)
        return (time.perf_counter()-start)*1000.0

    def take_batch(self,count,*,target_version=None,timeout=None):
        if self._queue_cond is None:raise RuntimeError('Continuous collector not started')
        wait_start=time.perf_counter()
        deadline=None if timeout is None else wait_start+timeout
        with self._queue_cond:
            while len(self._completed)<count:
                if self._collector_error is not None:raise self._collector_error
                if self._stop_event.is_set():raise RuntimeError('Continuous collector stopped before batch completed')
                rem=None if deadline is None else max(0.0,deadline-time.perf_counter())
                if deadline is not None and rem<=0:raise TimeoutError('Timed out waiting for completed episodes')
                self._queue_cond.wait(timeout=min(0.5,rem) if rem is not None else 0.5)
            if self._collector_error is not None:raise self._collector_error
            picked=[self._completed.popleft() for _ in range(count)]
            queued_remaining=len(self._completed)
            actions=self._window_actions;batches=self._window_batches;gpu_sec=self._window_gpu_sec
            sim_errors=self._window_sim_errors;rep_rooms=self._window_replacement_rooms
            peak_pending=self._window_peak_pending;peak_ready=self._window_peak_ready
            now=time.monotonic()
            win_elapsed=max(1e-9,now-self._window_start)
            self._window_actions=0;self._window_batches=0;self._window_gpu_sec=0.0;self._window_sim_errors=0
            self._window_peak_pending=0;self._window_peak_ready=0;self._window_replacement_rooms=0
            self._window_start=now
        if self._state_cond is not None:
            with self._state_cond:self._state_cond.notify_all()
        wait_sec=time.perf_counter()-wait_start
        episodes=[x[0] for x in picked];results=[x[1] for x in picked]
        raw_bytes=sum(x[2] for x in picked);stored_bytes=sum(x[3] for x in picked)
        if target_version is None:
            ref_ver=max((r.get('max_policy_version',0) for r in results),default=0)
        else:
            ref_ver=int(target_version)
        mixed_rooms=sum(1 for r in results if r.get('min_policy_version',ref_ver)!=r.get('max_policy_version',ref_ver))
        ver_counts=Counter()
        lags=[]
        for ep,r in zip(episodes,results):
            if ep:
                for tr in ep:
                    v=int(tr.get('policy_version',ref_ver))
                    ver_counts[v]+=1;lags.append(max(0,ref_ver-v))
            else:
                v=int(r.get('end_policy_version',ref_ver))
                ver_counts[v]+=1;lags.append(max(0,ref_ver-int(r.get('min_policy_version',ref_ver))))
        total_steps=sum(r.get('steps',len(ep)) for ep,r in zip(episodes,results))
        stats=dict(
            episodes=len(results),
            wins=sum(r['victory'] for r in results),
            win_rate=sum(r['victory'] for r in results)/max(1,len(results)),
            avg_rounds=sum(r['rounds_passed'] for r in results)/max(1,len(results)),
            forced=sum(sum(r['forced']) for r in results),
            rejected=sum(r['rejected'] for r in results),
            actions=actions or total_steps,
            transitions=sum(len(ep) for ep in episodes),
            elapsed_sec=win_elapsed,
            wait_sec=wait_sec,
            avg_batch=(actions/max(1,batches)) if batches else 0.0,
            inference_sec=gpu_sec,
            sim_errors=sim_errors,
            requested_episodes=count,
            replacement_rooms=rep_rooms,
            selection_eligible=sim_errors==0,
            break_cycles=False,
            policy_backend='gpu_async',
            one_step_lag=True,
            observation_transport='reusable_shared_memory',
            queued_remaining=queued_remaining,
            peak_pending_batches=peak_pending,
            peak_ready_observations=peak_ready,
            policy_lag_mean=float(sum(lags)/max(1,len(lags))),
            policy_lag_max=int(max(lags,default=0)),
            mixed_version_rooms=mixed_rooms,
            policy_version_counts=dict(sorted(ver_counts.items())),
            engine_patch_hits=sum(r.get('engine_patch_hits',0) for r in results),
            trajectory_storage='raw-arena-v1',
            observation_raw_gib=raw_bytes/2**30,
            observation_stored_gib=stored_bytes/2**30,
        )
        stats['layout']={k:sum(r.get('layout_stats',{}).get(k,0) for r in results) for k in ('attempts','complete','blocked','fallbacks','engine_moves','empty_ready')}
        stats['actions_per_sec']=(actions or total_steps)/win_elapsed
        return episodes,results,stats

    def pause_continuous(self,timeout=30.0):
        if self._collector_thread is None or not self._collector_thread.is_alive():return
        self._paused_ack.clear()
        self._pause_requested.set()
        deadline=time.monotonic()+timeout
        while not self._paused_ack.wait(timeout=0.1):
            if self._collector_error is not None:raise self._collector_error
            if time.monotonic()>deadline:raise TimeoutError('Timed out pausing continuous collector')

    def resume_continuous(self):
        if self._collector_thread is None or not self._collector_thread.is_alive():return
        self._pause_requested.clear()
        with self._state_cond:self._state_cond.notify_all()

    def stop_continuous(self,timeout=10.0):
        if self._stop_event is not None:self._stop_event.set()
        if self._pause_requested is not None:self._pause_requested.clear()
        if self._state_cond is not None:
            with self._state_cond:self._state_cond.notify_all()
        if self._queue_cond is not None:
            with self._queue_cond:self._queue_cond.notify_all()
        if self._collector_thread is not None and self._collector_thread.is_alive():
            self._collector_thread.join(timeout=timeout)
        self._collector_thread=None
