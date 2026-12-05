"""Independent CPU policy actors; complete trajectories travel through shared RAM.

Each actor reuses the original room loop and reward bookkeeping. The parent only
distributes cases/weights and receives completed rooms, never individual decisions.
Weights are read-only during each collection. No disk spool or background learner.
"""
from collections import deque
from multiprocessing import get_context,shared_memory
from multiprocessing.connection import wait
import os,pickle,time
from pathlib import Path
import numpy as np
import psutil
import torch
from .pool import actor_worker,accrue
from .model import TargetPolicy
from .observation import pack_observations


class LocalPolicyConnection:
    def __init__(self,conn,model):
        self.conn=conn;self.model=model;self.reply=None;self.buffer=[]
        self.local_seconds=0.;self.actions=0;self.last_report=0.

    def recv(self):
        if self.reply is not None:
            value=self.reply;self.reply=None;return value
        cmd=self.conn.recv()
        if cmd[0]=='reset':
            _,self.case,self.version,cap,self.training,self.temperature=cmd
            self.rng=np.random.default_rng(int(self.case['seed'])^0x519A17)
            self.buffer=[];self.local_seconds=0.;self.actions=0;self.last_report=time.monotonic()
            return ('reset',self.case,self.version,cap)
        return cmd

    def send(self,msg):
        kind,slot=msg[:2]
        if kind=='obs':
            if self.conn.poll():
                if self.conn.recv()[0]=='close':raise EOFError('Parent requested stop')
                raise RuntimeError('Unexpected command during frozen-policy collection')
            _,_,meta,spec,raw=msg
            start=time.perf_counter()
            cat,cont,valid=pack_observations([raw])
            with torch.inference_mode():
                if meta['kind']=='economy':
                    uniforms=torch.from_numpy(self.rng.random((1,4),dtype=np.float32))
                    out=self.model.act_batch_tensors(cat,cont,valid,[spec],deterministic=False,
                        temperature=self.temperature,device='cpu',amp_bf16=False,sample_uniforms=uniforms)
                    action=[int(out[k][0]) for k in ('a_type','a_src','a_tgt','a_opt')]
                    extra={k:out[k][0].clone() for k in ('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt')}
                    extra.update(zip(('a_type','a_src','a_tgt','a_opt'),action))
                    self.reply=('act',self.version,*action)
                else:
                    out=self.model.act_layout(cat,cont,valid,[spec],[self.rng],temperature=self.temperature,device='cpu',bf16=False)
                    extra=dict(layout=out['records'][0],a_type=-1)
                    self.reply=('layout',self.version,out['plans'][0])
            self.local_seconds+=time.perf_counter()-start;self.actions+=1
            if self.training:
                accrue(self.buffer,meta['progress'],meta['timeouts'])
                self.buffer.append(dict(meta,cat_ids=cat[0].to(torch.int16),cont_feats=cont[0],valid_mask=valid[0],
                    old_log_prob=float(out['log_prob'][0]),value=float(out['value'][0]),reward=-.0002 if meta['phase']=='PREP' else 0.,
                    done=False,round_end=False,discount=1.,**extra))
            if time.monotonic()-self.last_report>=5:
                self.conn.send(('progress',slot,dict(actions=self.actions,round=meta['round'],local_policy_seconds=self.local_seconds)))
                self.last_report=time.monotonic()
        elif kind=='done':
            result=msg[2]
            result.update(local_policy_seconds=self.local_seconds,policy_backend='cpu_local_fp32',policy_decisions=self.actions)
            if not self.training:self.conn.send(('done',slot,result,None));return
            accrue(self.buffer,min(14,result['rounds_passed']),result['timeouts'],True,result)
            blob=pickle.dumps(self.buffer,protocol=5)
            segment=shared_memory.SharedMemory(create=True,size=len(blob))
            try:
                segment.buf[:len(blob)]=blob
                self.conn.send(('done',slot,result,dict(name=segment.name,size=len(blob))))
                del blob
                acknowledgement=self.conn.recv()
                if acknowledgement!=('received',self.version):raise RuntimeError('Trajectory receipt/version mismatch')
            finally:segment.close();segment.unlink();self.buffer=[]
        else:self.conn.send(msg)

    def close(self):self.conn.close()


def cpu_actor_worker(slot,conn,model,worker_priority,battle_audit,trace_dir):
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    model.eval()
    actor_worker(slot,LocalPolicyConnection(conn,model),worker_priority,battle_audit,trace_dir)


class CPUActorPool:
    def __init__(self,workers=16,team=False,min_batch=1,batch_ms=0,worker_priority='normal',battle_audit=False,trace_dir=None):
        if not team:raise ValueError('CPU actors require team observations')
        self.workers=workers;self.worker_priority=worker_priority;self.battle_audit=battle_audit
        self.trace_dir=str(trace_dir) if trace_dir else None
        if trace_dir:Path(trace_dir).mkdir(parents=True,exist_ok=True)
        self.conns=[];self.procs=[];self.nodes=[];self.shared_model=None

    def _start(self,model):
        with torch.random.fork_rng(devices=[]):
            self.shared_model=TargetPolicy(model.catalog,model.cfg).cpu()
        self.shared_model.requires_grad_(False);self.shared_model.eval();self.shared_model.share_memory()
        self._sync(model)
        ctx=get_context('spawn')
        try:
            for slot in range(self.workers):
                parent,child=ctx.Pipe()
                p=ctx.Process(target=cpu_actor_worker,args=(slot,child,self.shared_model,self.worker_priority,self.battle_audit,self.trace_dir),daemon=True)
                p.start();child.close();self.conns.append(parent);self.procs.append(p)
            pending=set(range(self.workers));deadline=time.monotonic()+180
            while pending:
                if time.monotonic()>deadline:raise TimeoutError(f'CPU actor startup: {pending}')
                for c in wait([self.conns[i] for i in pending],timeout=1):
                    msg=c.recv()
                    if msg[0]!='ready':raise RuntimeError(msg)
                    self.nodes.append(psutil.Process(msg[3]));pending.remove(msg[1])
        except BaseException:self.close();raise

    def _sync(self,model):
        # Only called with all actors idle at a collection barrier.
        with torch.no_grad():
            own=self.shared_model.state_dict()
            for name,value in model.state_dict().items():own[name].copy_(value.detach().cpu())

    def close(self):
        for c,p in zip(self.conns,self.procs):
            if p.is_alive():
                try:c.send(('close',))
                except (BrokenPipeError,EOFError,OSError):pass
        deadline=time.monotonic()+12
        for p in self.procs:p.join(max(0,deadline-time.monotonic()))
        for p in self.procs:
            if p.is_alive():p.terminate();p.join(3)
        for node in self.nodes:
            try:
                if node.is_running():node.terminate();node.wait(3)
            except (psutil.NoSuchProcess,psutil.TimeoutExpired):
                try:
                    if node.is_running():node.kill();node.wait(3)
                except psutil.NoSuchProcess:pass
        for c in self.conns:c.close()
        self.conns=[];self.procs=[];self.nodes=[];self.shared_model=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def collect(self,model,cases,*,version=0,temperature=.7,cap=80,training=False,bf16=False,device='cuda',result_callback=None,progress_callback=None):
        if temperature<=0 or (training and temperature!=1):raise ValueError('Invalid sampling temperature')
        if bf16:raise ValueError('CPU FP32 rollout requires FP32 PPO probability recomputation')
        if self.shared_model is None:self._start(model)
        else:self._sync(model)
        start=last_report=last_event=time.monotonic();queue=deque(cases);active=set();current={}
        results=[];episodes=[];done_actions=0;largest_segment=0
        def launch(slot):
            if queue:
                case=queue.popleft();current[slot]=dict(actions=0,round=0)
                self.conns[slot].send(('reset',case,version,cap,training,temperature));active.add(slot)
        for slot in range(min(self.workers,len(queue))):launch(slot)
        while active:
            for c in wait([self.conns[i] for i in active],timeout=1):
                msg=c.recv();kind,slot=msg[:2];last_event=time.monotonic()
                if kind=='progress':current[slot]=msg[2]
                elif kind=='done':
                    result,descriptor=msg[2:]
                    if training:
                        segment=shared_memory.SharedMemory(name=descriptor['name'])
                        try:trajectory=pickle.loads(segment.buf[:descriptor['size']])
                        finally:segment.close()
                        self.conns[slot].send(('received',version))
                        if not trajectory or not trajectory[-1]['done']:raise RuntimeError('Incomplete CPU trajectory')
                        episodes.append(trajectory);largest_segment=max(largest_segment,descriptor['size'])
                    results.append(result);done_actions+=result['policy_decisions']
                    active.remove(slot);current.pop(slot,None)
                    if result_callback:result_callback(result)
                    launch(slot)
                else:raise RuntimeError(msg)
            now=time.monotonic()
            if now-last_event>180:raise TimeoutError('No CPU actor event for 180 seconds')
            if now-last_report>=20:
                actions=done_actions+sum(x['actions'] for x in current.values())
                if progress_callback:progress_callback(dict(event='rollout_progress',finished=len(results),planned=len(cases),actions=actions,
                    seconds=round(now-start,1),actions_per_sec=round(actions/(now-start),1),avg_batch=1.,
                    rounds=[x['round'] for x in current.values()],policy_backend='cpu_local_fp32'))
                last_report=now
        elapsed=time.monotonic()-start
        stats=dict(episodes=len(results),wins=sum(r['victory'] for r in results),win_rate=sum(r['victory'] for r in results)/max(1,len(results)),
            avg_rounds=sum(r['rounds_passed'] for r in results)/max(1,len(results)),forced=sum(sum(r['forced']) for r in results),
            rejected=sum(r['rejected'] for r in results),actions=done_actions,elapsed_sec=elapsed,avg_batch=1.,
            inference_sec=sum(r['local_policy_seconds'] for r in results),inference_timing_scope='sum_cpu_worker_seconds',sim_errors=0,
            break_cycles=False,temperature=temperature,policy_backend='cpu_local_fp32',workers=self.workers,
            trajectory_transport='shared_memory',largest_trajectory_bytes=largest_segment,engine_patch_hits=sum(r['engine_patch_hits'] for r in results))
        stats['layout']={k:sum(r.get('layout_stats',{}).get(k,0) for r in results) for k in ('attempts','complete','blocked','fallbacks','engine_moves','empty_ready')}
        stats['actions_per_sec']=done_actions/elapsed
        return episodes,results,stats
