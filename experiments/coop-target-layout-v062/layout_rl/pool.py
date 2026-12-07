"""Persistent CPU simulators, shared observations, one batched GPU policy.

One chronological trajectory per room; seat-local preparation counters. No
cycle breaker. Forced progress is an environment intervention, never a PPO action.
"""
from __future__ import annotations

from collections import deque
from multiprocessing import get_context
from multiprocessing.connection import wait
import os
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from stronghold_sim import WorkerError
from .timed_client import TimedRoomClient as RoomClient
from stronghold_rl.catalog import get_catalog
from .observation import encode_observation,pack_observations
from .runtime import ROOT, WORKER, DATA
from .reward_tracking import RewardTracker
from .training_checks import CooperationTracker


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


def actor_worker(slot, conn, worker_priority, battle_audit, trace_dir):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['STRONG_TEAM_OBS'] = '1'
    os.environ['STRONG_BATTLE_AUDIT'] = '1' if battle_audit else '0'
    torch.set_num_threads(1)
    catalog = get_catalog(DATA)
    room = None
    try:
        room = RoomClient(worker_script=WORKER,timeout_log_dir=trace_dir,timeout_worker=slot,
                          below_normal_priority=worker_priority=='below-normal')
        conn.send(('ready', slot, os.getpid(), room.process.pid))
        while True:
            cmd = conn.recv()
            if cmd[0] == 'close':
                break
            if cmd[0] != 'reset':
                raise ValueError(cmd[0])
            case, version, cap = cmd[1:]
            steps=0
            try:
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
                reward_tracker=RewardTracker()
                cooperation=CooperationTracker()
                steps = rejected = 0
                start = time.perf_counter()
                while True:
                    if battle_audit:
                        battle_events.extend(frame.get('battleAudit') or [])
                    if frame.get('terminal'):
                        reward_tracker.terminal(frame.get('reward_public'))
                        conn.send(('done',slot,dict(case, victory=bool(frame['victory']),
                            rounds_passed=int(frame['roundsPassed']),boss=frame.get('bossId'),
                            hidden_reached=bool(frame.get('hiddenReached')),hidden_cleared=bool(frame.get('hiddenCleared')),
                            forced=forced,rejected=rejected,steps=steps,timeouts=len(penalized),
                            timeouts_by_seat=[sum(1 for s,_ in penalized if s==i) for i in range(4)],
                            **reward_tracker.fields(),
                            **cooperation.fields(),
                            final_round=int(frame.get('round',global_round)),last_decision_phase=last_phase,
                            boss_damage_ratio=frame.get('bossDmgRatio'),round_starts=round_starts,
                            engine_timings=frame.get('engineTimings'),
                            engine_patch=frame.get('engine_patch'),engine_patch_hits=frame.get('engine_patch_hits',0),
                            model_action_types_by_seat=action_types,rejection_examples=rejection_examples,
                            **(dict(battle_audit=battle_events,battle_audit_summary=frame.get('battleAuditSummary'),
                                    settlement=frame.get('settlement')) if battle_audit else {}),
                            layout_stats=frame.get('layout_stats',{}),
                            simulation_seconds=sim_time,encoding_seconds=encode_time,policy_wait_seconds=policy_wait,
                            actions_by_seat=frame['actionsBySeat'],elapsed=time.perf_counter()-start)))
                        break
                    if steps >= 16000:
                        raise WorkerError(f'Room action limit: {case}, round={frame["pub"]["round"]}')
                    seat, rnd = int(frame['seat']), int(frame['pub']['round'])
                    reward_tracker.observe(frame)
                    cooperation.observe(frame)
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
                    is_layout=bool(frame.get('layout_spec'))
                    observation,dec=encode_observation(frame,catalog,prep,is_layout)
                    encode_time+=time.perf_counter()-tick
                    if frame['phase']=='PREP' and not is_layout and prep[seat] >= cap:
                        action = dec.pick_force_unblock_action()
                        forced[seat] += 1
                        penalized.add((seat,rnd))
                    else:
                        players=frame['pub']['players']
                        cooperation.prep_decisions+=int(frame['phase']=='PREP')
                        reward_tracker.observe(frame,decision=True,is_layout=is_layout)
                        meta={'seat':seat,'round':rnd,'phase':frame['phase'],
                              **reward_tracker.fields(),
                              'progress':max(0,min(14,rnd-1)), 'timeouts':len(penalized),
                              'timeouts_by_seat':[sum(1 for s,_ in penalized if s==i) for i in range(4)],
                              'forced':sum(forced),'steps':steps,'rejected':rejected,
                              'lp':sum(max(0,float(p['lp'])) for p in players),
                              'boss':frame['pub'].get('bossId'),'kind':'layout' if is_layout else 'economy'}
                        conn.send(('obs',slot,meta,frame['layout_spec'] if is_layout else dec.mask_spec,observation))
                        tick=time.perf_counter()
                        reply = conn.recv()
                        policy_wait+=time.perf_counter()-tick
                        if reply[0]=='close':
                            return
                        if reply[0] not in ('act','layout') or reply[1]!=version:
                            raise RuntimeError('Stale policy version or unexpected command')
                        if is_layout:
                            if reply[0]!='layout':raise RuntimeError('Expected target plan')
                            action=reply[2]
                        else:
                            action_types[seat][int(reply[2])]+=1
                            action=dec.decode(*reply[2:])
                    is_prep=frame['phase']=='PREP'
                    purchase_id=cooperation.purchase(frame,action) if not is_layout else None
                    tick=time.perf_counter()
                    if is_layout:
                        frame=room.request(dict(op='layout',decision_id=frame['decision_id'],policy_version=version,**action))
                    else:
                        frame=room.step(frame['decision_id'],action,version)
                    execution=frame.get('layout_execution')
                    if execution and trace_dir:
                        with (Path(trace_dir)/f'worker-{slot:02d}.jsonl').open('a',encoding='utf-8') as log:
                            log.write(json.dumps(dict(case=case,policy_version=version,seat=seat,round=rnd,
                                requested=action if is_layout else None,execution=execution))+'\n')
                    if execution and execution['status']=='fallback':
                        forced[seat]+=1;penalized.add((seat,rnd))
                    sim_time+=time.perf_counter()-tick
                    receipt=frame.get('previous') or {}
                    if purchase_id and receipt.get('accepted') is True:cooperation.buys[seat][purchase_id]+=1
                    if receipt.get('accepted') is False:
                        rejected+=1
                        if len(rejection_examples)<4:
                            rejection_examples.append(dict(round=rnd,phase=last_phase,seat=seat,
                                code=receipt.get('code'),detail=receipt.get('detail'),action=receipt.get('action')))
                    prep[seat] += int(is_prep and not is_layout)
                    steps += 1
            except WorkerError:
                # A JS failure invalidates the whole room, not the other actors.
                error=traceback.format_exc();failed_pid=room.process.pid
                room.close();room=None
                room=RoomClient(worker_script=WORKER,timeout_log_dir=trace_dir,timeout_worker=slot,
                                below_normal_priority=worker_priority=='below-normal')
                conn.send(('room_error',slot,dict(case=case,error=error,
                    failed_node_pid=failed_pid,replacement_node_pid=room.process.pid,
                    steps=steps if 'steps' in locals() else 0)))
    except EOFError:
        pass
    except BaseException:
        conn.send(('fatal',slot,traceback.format_exc()))
    finally:
        if room is not None:
            room.close()
        conn.close()


class LayoutPool:
    def __init__(self,workers=8,team=False,min_batch=0,batch_ms=3,worker_priority='normal',battle_audit=False,trace_dir=None,worker_target=None):
        if worker_priority not in ('normal','below-normal'):raise ValueError(worker_priority)
        self.workers=workers
        if trace_dir:Path(trace_dir).mkdir(parents=True,exist_ok=True)
        if not team:raise ValueError('Full-inventory training requires team views')
        self.min_batch=min_batch or max(1,min(16,workers//2))
        self.batch_ms=batch_ms
        self.conns=[]
        self.procs=[]
        ctx=get_context('spawn')
        try:
            for slot in range(workers):
                parent,child=ctx.Pipe()
                proc=ctx.Process(target=worker_target or actor_worker,args=(slot,child,worker_priority,battle_audit,str(trace_dir) if trace_dir else None),daemon=True)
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

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

    def collect(self,model,cases,*,version=0,temperature=.7,cap=80,training=False,
                bf16=False,device='cuda',result_callback=None,progress_callback=None):
        if temperature<=0:raise ValueError('This experiment uses stochastic sampling only')
        if training and temperature!=1.:raise ValueError('PPO collection requires temperature=1')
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
                        ready[slot]=(msg[2],msg[3],msg[4])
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
            cat,cont,valid=pack_observations([o[2] for o in observations])
            t=time.perf_counter()
            predicted={}
            with torch.no_grad():
                for kind in ('economy','layout'):
                    indices=[i for i,o in enumerate(observations) if o[0]['kind']==kind]
                    if not indices:continue
                    if kind=='economy':
                        uniforms=torch.from_numpy(np.stack([samplers[slots[i]].random(4,dtype=np.float32) for i in indices]))
                        out=model.act_batch_tensors(cat[indices],cont[indices],valid[indices],[observations[i][1] for i in indices],
                            deterministic=False,temperature=temperature,device=device,amp_bf16=bf16,sample_uniforms=uniforms)
                        for j,i in enumerate(indices):
                            action=[int(out[k][j]) for k in ('a_type','a_src','a_tgt','a_opt')]
                            extra={k:out[k][j].clone() for k in ('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt')}
                            extra.update(zip(('a_type','a_src','a_tgt','a_opt'),action))
                            predicted[i]=( ('act',version,*action),extra,float(out['log_prob'][j]),float(out['value'][j]) )
                    else:
                        out=model.act_layout(cat[indices],cont[indices],valid[indices],[observations[i][1] for i in indices],
                            [samplers[slots[i]] for i in indices],temperature=temperature,device=device,bf16=bf16)
                        for j,i in enumerate(indices):
                            predicted[i]=( ('layout',version,out['plans'][j]),dict(layout=out['records'][j],a_type=-1),float(out['log_prob'][j]),float(out['value'][j]) )
            gpu_seconds+=time.perf_counter()-t
            batches+=1;items+=len(slots)
            for i,(slot,(meta,spec,raw_observation)) in enumerate(zip(slots,observations)):
                message,extra,old_lp,value=predicted[i]
                self.conns[slot].send(message)
                inflight.add(slot)
                if training:
                    buf=buffers[slot]
                    accrue(buf,meta['progress'],meta['timeouts'])
                    tr=dict(meta,cat_ids=cat[i].to(torch.int16),cont_feats=cont[i],valid_mask=valid[i],
                            old_log_prob=old_lp,value=value,
                            reward=-.0002 if meta['phase']=='PREP' else 0.,
                            done=False,round_end=False,discount=1.,**extra)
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
        stats['layout']={k:sum(r.get('layout_stats',{}).get(k,0) for r in results) for k in ('attempts','complete','blocked','fallbacks','engine_moves','empty_ready')}
        stats['actions_per_sec']=items/stats['elapsed_sec']
        return episodes,results,stats
