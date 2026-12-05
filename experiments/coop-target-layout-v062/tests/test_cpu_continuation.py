import unittest
from copy import deepcopy
from unittest.mock import patch
import torch
import test_learning as legacy
from layout_rl.ppo import make_optimizer,update,kl_exceeded,kl_limits
from layout_rl.pool import accrue
from layout_rl.cpu_pool import LocalPolicyConnection
from layout_rl.observation import encode_observation

class CPUContinuationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):legacy.LearningChecks.setUpClass()
    def fixture(self):
        f=legacy.LearningChecks();f.setUp();return f

    def test_independent_layout_threshold(self):
        cfg=dict(target_kl=.02,target_kl_layout=.05)
        self.assertEqual(kl_limits(cfg),dict(economy=.02,layout=.05))
        self.assertFalse(kl_exceeded(dict(economy=.019,layout=.049),cfg))
        self.assertTrue(kl_exceeded(dict(economy=.021,layout=.001),cfg))
        self.assertTrue(kl_exceeded(dict(economy=.001,layout=.051),cfg))

    def test_microbatches_preserve_one_logical_optimizer_step(self):
        f=self.fixture();rows,_=f.records()
        for i,r in enumerate(rows):r.update(reward=1.5 if i==1 else 0.,discount=1.,done=i==1,round_end=False)
        a=f.model;b=deepcopy(a);cfg=dict(f.cfg,epochs=1,minibatch=2,target_kl=100.)
        oa,ga=make_optimizer(a,cfg);ob,gb=make_optimizer(b,cfg)
        rng=torch.get_rng_state();sa=update(a,oa,ga,[deepcopy(rows)],cfg,'cpu');torch.set_rng_state(rng)
        sb=update(b,ob,gb,[deepcopy(rows)],dict(cfg,microbatch=1),'cpu')
        self.assertEqual(sa['optimizer_steps'],sb['optimizer_steps']);self.assertEqual(sb['optimizer_steps'],1)
        for name in ('loss','policy','value','entropy','kl','clip_fraction'):
            self.assertAlmostEqual(sa[name],sb[name],places=5,msg=name)
        for (name,p),(_,q) in zip(a.named_parameters(),b.named_parameters()):
            torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-5,msg=name)

    def test_high_kl_finishes_first_epoch_then_skips_remaining_epochs(self):
        for microbatch in (None,1):
            with self.subTest(microbatch=microbatch):
                f=self.fixture();rows,_=f.records()
                for i,r in enumerate(rows):r.update(old_log_prob=r['old_log_prob']-1.,reward=1.,discount=1.,done=i==1,round_end=False)
                cfg=dict(f.cfg,epochs=3,minibatch=4)
                if microbatch:cfg['microbatch']=microbatch
                opt,groups=make_optimizer(f.model,cfg)
                result=update(f.model,opt,groups,[deepcopy(rows) for _ in range(5)],cfg,'cpu')
                self.assertEqual(result['optimizer_steps'],3)  # 4 + 4 + 2, not just the first batch
                self.assertEqual(result['samples_processed'],10)
                self.assertEqual(result['epochs_completed'],1)
                self.assertEqual(result['data_passes'],1.)
                self.assertTrue(result['early_stop'])
                self.assertEqual(result['epoch_statistics'][0]['branch_counts'],dict(economy=5,layout=5))
                self.assertTrue(opt.state)
                self.assertTrue(all(p.grad is None for p in f.model.parameters()))

    def test_nonfinite_ratio_still_fails_before_optimizer_step(self):
        for microbatch in (None,1):
            with self.subTest(microbatch=microbatch):
                f=self.fixture();rows,_=f.records()
                for i,r in enumerate(rows):r.update(old_log_prob=float('-inf'),reward=1.,discount=1.,done=i==1,round_end=False)
                cfg=dict(f.cfg,epochs=2,minibatch=2)
                if microbatch:cfg['microbatch']=microbatch
                opt,groups=make_optimizer(f.model,cfg);before=deepcopy(f.model.state_dict())
                with self.assertRaisesRegex(FloatingPointError,'Nonfinite PPO ratio'):update(f.model,opt,groups,[rows],cfg,'cpu')
                self.assertFalse(opt.state)
                self.assertTrue(all(p.grad is None for p in f.model.parameters()))
                for name,p in f.model.state_dict().items():torch.testing.assert_close(p,before[name],rtol=0,atol=0)

    def test_local_connection_does_not_send_decisions_to_parent(self):
        f=self.fixture()
        class Connection:
            def __init__(self):self.sent=[]
            def recv(self):return ('reset',dict(seed=123),7,80,True,1.)
            def poll(self):return False
            def send(self,msg):self.sent.append(msg)
        parent=Connection();proxy=LocalPolicyConnection(parent,f.model)
        self.assertEqual(proxy.recv()[0],'reset')
        for kind in ('economy','layout'):
            frame=f.fixture[kind];raw,decision=encode_observation(frame,f.catalog,[0]*4,kind=='layout')
            meta=dict(kind=kind,phase='PREP',progress=1,timeouts=0,round=2)
            proxy.send(('obs',0,meta,frame['layout_spec'] if kind=='layout' else decision.mask_spec,raw))
            reply=proxy.recv();self.assertEqual(reply[1],7)
        self.assertEqual(parent.sent,[]);self.assertEqual(len(proxy.buffer),2)
        accrue(proxy.buffer,3,1,True,dict(victory=False,hidden_cleared=False))
        self.assertTrue(proxy.buffer[-1]['done']);self.assertAlmostEqual(proxy.buffer[-1]['reward'],-.0002+.06-.1-1.5)

if __name__=='__main__':unittest.main()
