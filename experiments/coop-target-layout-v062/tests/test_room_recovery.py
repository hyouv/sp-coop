import json
from pathlib import Path
import threading
import unittest
from multiprocessing import Pipe
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from layout_rl.gpu_pool import AsyncGPUPool
from layout_rl.pool import actor_worker
from stronghold_sim import WorkerError


class RecoveryChecks(unittest.TestCase):
    def collect(self,training,skip=True):
        pool=AsyncGPUPool.__new__(AsyncGPUPool)
        pool.workers=2;pool.min_batch=2;pool.batch_ms=0
        pool.copy_stream=None;pool.inference_stream=None
        pool.conns=[];threads=[];errors=[]
        raw=(np.zeros((5,12),np.int32),np.zeros((5,36),np.float32),np.ones(5,bool))
        def actor(conn,slot):
            try:
                while True:
                    msg=conn.recv()
                    if msg[0]=='close':return
                    _,case,version,_=msg
                    meta=dict(kind='economy',phase='PREP',progress=0,timeouts=0,round=1,
                              case_seed=case['seed'])
                    conn.send(('obs_shared',slot,meta,None,raw))
                    reply=conn.recv()
                    if reply[0]=='close':return
                    if case['seed']==10:
                        conn.send(('room_error',slot,dict(case=case,error='injected JS failure')))
                    else:
                        conn.send(('done',slot,dict(case,victory=True,rounds_passed=14,
                                  timeouts=0,hidden_cleared=False,forced=[0]*4,rejected=0)))
            finally:conn.close()
        for slot in range(2):
            parent,child=Pipe();pool.conns.append(parent)
            t=threading.Thread(target=actor,args=(child,slot));t.start();threads.append(t)
        pool._read=lambda slot,descriptor:descriptor
        def predict(model,batch,version,*args):
            return {i:(('act',version,0,0,0,0),dict(a_type=0),0.,0.)
                    for i in range(len(batch['slots']))},0.
        pool._predict=predict
        try:
            return pool.collect(SimpleNamespace(eval=lambda:None),
                [dict(seed=10,mode='normal'),dict(seed=20,mode='normal')],
                version=18,temperature=1 if training else 0,training=training,
                device='cpu',skip_failed_rooms=skip,error_callback=errors.append),errors
        finally:
            for conn in pool.conns:
                try:conn.send(('close',))
                except (OSError,EOFError):pass
            for t in threads:t.join(3);self.assertFalse(t.is_alive())
            for conn in pool.conns:conn.close()

    def test_partial_failed_room_is_discarded_and_replaced_with_complete_room(self):
        (episodes,results,stats),errors=self.collect(True)
        self.assertEqual(len(episodes),2);self.assertEqual(len(results),2)
        self.assertEqual(stats['sim_errors'],1);self.assertEqual(stats['replacement_rooms'],1)
        self.assertEqual(errors[0]['discarded_transitions'],1)
        self.assertEqual({r['seed'] for r in results},{20,2147483648+1800000+1})
        for episode,result in zip(episodes,results):
            self.assertTrue(episode[-1]['done'])
            self.assertTrue(all(row['case_seed']==result['seed'] for row in episode))
        self.assertNotIn(10,[t['case_seed'] for ep in episodes for t in ep])

    def test_failed_fixed_eval_seed_is_not_replaced_or_removed_from_denominator(self):
        (episodes,results,stats),errors=self.collect(False)
        self.assertEqual(episodes,[]);self.assertEqual(len(results),1)
        self.assertEqual(stats['requested_episodes'],2);self.assertEqual(stats['win_rate'],.5)
        self.assertEqual(stats['replacement_rooms'],0)
        self.assertFalse(stats['selection_eligible']);self.assertNotIn('replacement_case',errors[0])

    def test_recovery_remains_opt_in(self):
        with self.assertRaisesRegex(RuntimeError,'room_error'):self.collect(True,False)

    def test_actor_recreates_engine_after_worker_error_then_handles_next_room(self):
        created=[];sent=[]
        class Room:
            def __init__(self,**kwargs):
                created.append(self);self.process=SimpleNamespace(pid=len(created));self.closed=False
            def reset(self,seed,*args,**kwargs):
                if seed==10:raise WorkerError('engine error')
                return dict(terminal=True,victory=True,roundsPassed=14,actionsBySeat=[0]*4,
                            reward_public=dict(players=[]))
            def close(self):self.closed=True
        commands=iter([('reset',dict(seed=10,mode='normal'),18,80),
                       ('reset',dict(seed=20,mode='normal'),18,80),('close',)])
        conn=SimpleNamespace(recv=lambda:next(commands),send=sent.append,close=lambda:None)
        with patch('layout_rl.pool.RoomClient',Room),patch('layout_rl.pool.get_catalog',return_value=None):
            actor_worker(0,conn,'normal',False,None)
        self.assertEqual([m[0] for m in sent],['ready','room_error','done'])
        self.assertEqual(len(created),2);self.assertTrue(all(r.closed for r in created))
        self.assertEqual(sent[1][2]['failed_node_pid'],1)
        self.assertEqual(sent[1][2]['replacement_node_pid'],2)

    def test_continuous_config_preserves_schedule_and_refuses_unsupported_recovery(self):
        from layout_rl.experiment import validate_config
        from layout_rl.repository_ppo import schedule
        cfg=json.loads((Path(__file__).resolve().parents[1]/'config/ppo-coop-seat-bc10-continuous.json').read_text())
        validate_config(cfg)
        self.assertTrue(cfg['continue_until_stopped'])
        self.assertEqual(schedule(cfg,360),schedule(cfg,1000))
        with self.assertRaisesRegex(ValueError,'recovery'):
            validate_config(dict(cfg,policy_backend='central_gpu'))


if __name__=='__main__':unittest.main()
