"""Persistent CPU simulators, shared observations, one batched GPU policy.

One chronological trajectory per room; seat-local preparation counters. No
cycle breaker. Forced progress is an environment intervention, never a PPO action.
"""
from __future__ import annotations

from collections import deque
from multiprocessing import get_context
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from stronghold_sim import RoomClient
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import encode_frame_into, NUM_TOKENS
from .bootstrap import ADAPTER, DATA


def arrays(buffer, workers, tokens):
    size = workers * tokens
    cat = np.ndarray((workers, tokens, 12), np.int32, buffer=buffer)
    cont = np.ndarray((workers, tokens, 28), np.float32, buffer=buffer, offset=size*12*4)
    valid = np.ndarray((workers, tokens), np.bool_, buffer=buffer, offset=size*40*4)
    return cat, cont, valid


def actor_worker(slot, workers, tokens, shm_name, conn, worker_priority, battle_audit):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['STRONG_TEAM_OBS'] = '1' if tokens > NUM_TOKENS else '0'
    os.environ['STRONG_BATTLE_AUDIT'] = '1' if battle_audit else '0'
    torch.set_num_threads(1)
    shm = SharedMemory(name=shm_name)
    cat, cont, valid = (a[slot] for a in arrays(shm.buf, workers, tokens))
    catalog = get_catalog(DATA)
    room = None
    try:
        room = RoomClient(worker_script=ADAPTER/'coop_worker.mjs',
                          below_normal_priority=worker_priority=='below-normal')
        conn.send(('ready', slot, os.getpid(), room.process.pid))
        while True:
            cmd = conn.recv()
            if cmd[0] == 'close':
                break
            if cmd[0] != 'reset':
                raise ValueError(cmd[0])
            case, version, cap = cmd[1:]
            sim_time=encode_time=policy_wait=0.
            tick=time.perf_counter()
            frame = room.reset(case['seed'], case['mode'], version, compact=True)
            sim_time+=time.perf_counter()-tick
            prep = [0]*4
            rounds = [-1]*4
            global_round = -1
            forced = [0]*4
            action_types=[[0]*19 for _ in range(4)]
            round_starts=[];rejection_examples=[];last_phase=None;battle_events=[]
            penalized = set()
            steps = rejected = 0
            start = time.perf_counter()
            while True:
                if battle_audit:
                    battle_events.extend(frame.get('battleAudit') or [])
                if frame.get('terminal'):
                    conn.send(('done',slot,dict(case, victory=bool(frame['victory']),
                        rounds_passed=int(frame['roundsPassed']),boss=frame.get('bossId'),
                        hidden_reached=bool(frame.get('hiddenReached')),hidden_cleared=bool(frame.get('hiddenCleared')),
                        forced=forced,rejected=rejected,steps=steps,timeouts=len(penalized),
                        final_round=int(frame.get('round',global_round)),last_decision_phase=last_phase,
                        boss_damage_ratio=frame.get('bossDmgRatio'),round_starts=round_starts,
                        engine_timings=frame.get('engineTimings'),
                        model_action_types_by_seat=action_types,rejection_examples=rejection_examples,
                        **(dict(battle_audit=battle_events,battle_audit_summary=frame.get('battleAuditSummary'),
                                settlement=frame.get('settlement')) if battle_audit else {}),
                        simulation_seconds=sim_time,encoding_seconds=encode_time,policy_wait_seconds=policy_wait,
                        actions_by_seat=frame['actionsBySeat'],elapsed=time.perf_counter()-start)))
                    break
                if steps >= 16000:
                    raise RuntimeError(f'Room action limit: {case}, round={frame["pub"]["round"]}')
                seat, rnd = int(frame['seat']), int(frame['pub']['round'])
                if rnd != global_round:
                    global_round=rnd
                    prep=[0]*4
                    rounds=[rnd]*4
                    round_starts.append(dict(round=rnd,phase=frame['phase'],
                        players=[{k:p.get(k) for k in ('seat','alive','lp','bandId','shopLevel','boardCount')}
                                 for p in frame['pub']['players']]))
                last_phase=frame['phase']
                if rounds[seat] != rnd:
                    rounds[seat], prep[seat] = rnd, 0
                tick=time.perf_counter()
                dec = encode_frame_into(frame,catalog,cat[:121],cont[:121],valid[:121],prep_steps=prep[seat])
                encode_time+=time.perf_counter()-tick
                if frame['phase']=='PREP' and prep[seat] >= cap:
                    action = dec.pick_force_unblock_action()
                    forced[seat] += 1
                    penalized.add((seat,rnd))
                else:
                    if tokens > NUM_TOKENS:
                        from .team import encode_team_into
                        tick=time.perf_counter()
                        encode_team_into(frame,catalog,cat[121:],cont[121:],valid[121:],prep)
                        encode_time+=time.perf_counter()-tick
                    players=frame['pub']['players']
                    meta={'seat':seat,'round':rnd,'phase':frame['phase'],
                          'progress':max(0,min(14,rnd-1)), 'timeouts':len(penalized),
                          'forced':sum(forced),'steps':steps,'rejected':rejected,
                          'lp':sum(max(0,float(p['lp'])) for p in players),
                          'boss':frame['pub'].get('bossId')}
                    conn.send(('obs',slot,meta,dec.mask_spec))
                    tick=time.perf_counter()
                    reply = conn.recv()
                    policy_wait+=time.perf_counter()-tick
                    if reply[0]=='close':
                        return
                    if reply[0]!='act' or reply[1]!=version:
                        raise RuntimeError('Stale policy version or unexpected command')
                    action_types[seat][int(reply[2])]+=1
                    action=dec.decode(*reply[2:])
                is_prep=frame['phase']=='PREP'
                tick=time.perf_counter()
                frame=room.step(frame['decision_id'],action,version)
                sim_time+=time.perf_counter()-tick
                receipt=frame.get('previous') or {}
                if receipt.get('accepted') is False:
                    rejected+=1
                    if len(rejection_examples)<4:
                        rejection_examples.append(dict(round=rnd,phase=last_phase,seat=seat,
                            code=receipt.get('code'),detail=receipt.get('detail'),action=receipt.get('action')))
                prep[seat] += int(is_prep)
                steps += 1
    except EOFError:
        pass
    except BaseException:
        conn.send(('fatal',slot,traceback.format_exc()))
    finally:
        if room is not None:
            room.close()
        shm.close()
        conn.close()


class CoopPool:
    def __init__(self,workers=8,team=False,min_batch=0,batch_ms=3,worker_priority='normal',battle_audit=False):
        if worker_priority not in ('normal','below-normal'):raise ValueError(worker_priority)
        self.workers=workers
        self.tokens=605 if team else 121
        self.min_batch=min_batch or max(1,min(16,workers//2))
        self.batch_ms=batch_ms
        self.shm=SharedMemory(create=True,size=workers*self.tokens*161)
        self.cat,self.cont,self.valid=arrays(self.shm.buf,workers,self.tokens)
        self.conns=[]
        self.procs=[]
        ctx=get_context('spawn')
        try:
            for slot in range(workers):
                parent,child=ctx.Pipe()
                proc=ctx.Process(target=actor_worker,args=(slot,workers,self.tokens,self.shm.name,child,worker_priority,battle_audit),daemon=True)
                proc.start()
                child.close()
                self.conns.append(parent)
                self.procs.append(proc)
            pending=set(range(workers))
            deadline=time.monotonic()+120
            while pending:
                if time.monotonic()>deadline:
                    raise TimeoutError(f'Worker startup {pending}')
                for conn in wait([self.conns[i] for i in pending],timeout=1):
                    msg=conn.recv()
                    if msg[0]!='ready':
                        raise RuntimeError(msg)
                    pending.remove(msg[1])
            self.by_conn={c:i for i,c in enumerate(self.conns)}
        except BaseException:
            self.close()
            raise

    def close(self):
        for c,p in zip(self.conns,self.procs):
            if p.is_alive():
                try:c.send(('close',))
                except (BrokenPipeError,EOFError,OSError):pass
        for p in self.procs:
            p.join(8)
            if p.is_alive():p.terminate();p.join(3)
        for c in self.conns:c.close()
        self.shm.close()
        self.shm.unlink()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def collect(self,model,cases,*,version=0,temperature=.7,cap=80,training=False,
                bf16=False,device='cuda',result_callback=None,progress_callback=None):
        if temperature<=0:raise ValueError('This experiment uses stochastic sampling only')
        start=last_report=time.perf_counter()
        queue=deque(cases)
        inflight=set()
        ready={}
        buffers={}
        samplers={}
        results=[]
        episodes=[]
        gpu_seconds=batches=items=0
        last_event=time.monotonic()
        model.eval()

        def launch(slot):
            if queue:
                case=queue.popleft()
                buffers[slot]=[]
                samplers[slot]=np.random.default_rng(int(case['seed']) ^ 0x519A17)
                self.conns[slot].send(('reset',case,version,cap))
                inflight.add(slot)

        def accrue(buf,progress,timeouts,done=False,result=None):
            if not buf:return
            tr=buf[-1]
            delta=max(0,progress-tr['progress'])
            tr['reward']+=.03*delta-.10*max(0,timeouts-tr['timeouts'])
            tr['discount']=.97**delta
            tr['round_end']=delta>0
            if done:
                tr['reward']+=1.5 if result['victory'] else -1.5
                tr['reward']+=.25*result['hidden_cleared']
                tr['done']=True

        for s in range(min(self.workers,len(queue))):launch(s)
        while inflight or ready:
            timeout=0 if ready else .2
            readable=wait([self.conns[s] for s in inflight],timeout=timeout) if inflight else []
            deadline=time.perf_counter()+self.batch_ms/1000
            while True:
                for conn in readable:
                    msg=conn.recv();kind,slot=msg[:2]
                    last_event=time.monotonic()
                    inflight.discard(slot)
                    if kind=='obs':
                        ready[slot]=(msg[2],msg[3])
                    elif kind=='done':
                        result=msg[2]
                        if training:
                            accrue(buffers[slot],min(14,result['rounds_passed']),result['timeouts'],True,result)
                            episodes.append(buffers.pop(slot))
                        else:buffers.pop(slot,None)
                        results.append(result)
                        if result_callback:result_callback(result)
                        launch(slot)
                    else:raise RuntimeError(msg)
                remaining=deadline-time.perf_counter()
                if len(ready)>=self.min_batch or remaining<=0 or not inflight:break
                readable=wait([self.conns[s] for s in inflight],timeout=remaining)
                if not readable:break
            if time.monotonic()-last_event>180:
                live=[(p.pid,p.is_alive(),p.exitcode) for p in self.procs]
                raise TimeoutError(f'No worker events in 180 seconds: {live}')
            if not ready:continue
            slots=list(ready)
            observations=[ready.pop(s) for s in slots]
            cat=torch.from_numpy(self.cat[slots])
            cont=torch.from_numpy(self.cont[slots])
            valid=torch.from_numpy(self.valid[slots])
            t=time.perf_counter()
            with torch.no_grad():
                uniforms=torch.from_numpy(np.stack([samplers[s].random(4,dtype=np.float32) for s in slots]))
                fast=getattr(model,'_fast_policies',None)
                if fast is not None:
                    if bf16 not in fast:
                        from .fast_policy import FastPolicy
                        fast[bf16]=FastPolicy(model,bf16=bf16)
                    out=fast[bf16].act(cat,cont,valid,[o[1] for o in observations],uniforms,temperature)
                else:
                    out=model.act_batch_tensors(cat,cont,valid,[o[1] for o in observations],
                        deterministic=False,temperature=temperature,device=device,amp_bf16=bf16,sample_uniforms=uniforms)
            gpu_seconds+=time.perf_counter()-t
            batches+=1;items+=len(slots)
            for i,(slot,(meta,spec)) in enumerate(zip(slots,observations)):
                action=[int(out[k][i]) for k in ('a_type','a_src','a_tgt','a_opt')]
                self.conns[slot].send(('act',version,*action))
                inflight.add(slot)
                if training:
                    buf=buffers[slot]
                    accrue(buf,meta['progress'],meta['timeouts'])
                    tr=dict(meta,cat_ids=cat[i].to(torch.int16),cont_feats=cont[i],valid_mask=valid[i],
                            old_log_prob=float(out['log_prob'][i]),value=float(out['value'][i]),
                            reward=-.0002 if meta['phase']=='PREP' else 0.,
                            done=False,round_end=False,discount=1.)
                    for k,a in zip(('a_type','a_src','a_tgt','a_opt'),action):tr[k]=a
                    for k in ('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt'):
                        tr[k]=out[k][i].clone()
                    buf.append(tr)
            now=time.perf_counter()
            if now-last_report>=20:
                p={'event':'rollout_progress','finished':len(results),'planned':len(cases),
                   'actions':items,'seconds':round(now-start,1),'actions_per_sec':round(items/(now-start),1),
                   'avg_batch':round(items/batches,2),'rounds':[o[0]['round'] for o in observations]}
                if progress_callback:progress_callback(p)
                last_report=now
        stats={'episodes':len(results),'wins':sum(r['victory'] for r in results),
               'win_rate':sum(r['victory'] for r in results)/max(1,len(results)),
               'avg_rounds':sum(r['rounds_passed'] for r in results)/max(1,len(results)),
               'forced':sum(sum(r['forced']) for r in results),'rejected':sum(r['rejected'] for r in results),
               'actions':items,'elapsed_sec':time.perf_counter()-start,'avg_batch':items/max(1,batches),
               'inference_sec':gpu_seconds,'sim_errors':0,'break_cycles':False,'temperature':temperature}
        stats['actions_per_sec']=items/stats['elapsed_sec']
        return episodes,results,stats
