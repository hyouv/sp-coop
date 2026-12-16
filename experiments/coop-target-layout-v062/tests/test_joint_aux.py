import json
import tempfile
import unittest
from pathlib import Path

import torch
import test_learning as legacy
from test_aux_pretrain import fixture
from layout_rl import repository_ppo as repo
from layout_rl.checkpoint import load, save
from layout_rl.experiment import validate_config, evaluation_due
from layout_rl.joint_aux import attach_targets, expert_kl, pack_targets, log_progress
from layout_rl.ppo import make_optimizer
from layout_rl.runtime import ROOT


class JointTraining(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'config/ppo-coop-hard-joint.json').read_text())

    def test_hard_only_and_frozen_anchor(self):
        cfg=self.cfg
        validate_config(cfg)
        self.assertEqual(cfg['train_modes'],['mode_multi_hard'])
        self.assertEqual(cfg['eval_modes'],cfg['train_modes'])
        self.assertEqual(repo.schedule(cfg,cfg['updates'])['reference_coefficient'],.02)
        self.assertEqual(repo.schedule(cfg,cfg['updates'])['train_probabilities'],[1.])
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,seat_sync_interval=20))
        annealed=dict(cfg,reference_coefficient=0.02,reference_coefficient_end=0.0,reference_anneal_updates=100,critic_warmup_updates=0)
        validate_config(annealed)
        self.assertAlmostEqual(repo.schedule(annealed,1)['reference_coefficient'],0.02)
        self.assertAlmostEqual(repo.schedule(annealed,51)['reference_coefficient'],0.01)
        self.assertAlmostEqual(repo.schedule(annealed,101)['reference_coefficient'],0.0)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,reference_coefficient_end=-0.01))

    def test_validation_schedule(self):
        cfg = self.cfg
        self.assertEqual([i for i in range(1,cfg['updates']+1) if evaluation_due(cfg,i)],
                         [20,40,60,80,100,120])
        self.assertTrue(evaluation_due(dict(cfg,updates=27),27))
        self.assertTrue(evaluation_due(dict(cfg,early_eval_updates=[1]),1))

    def test_critic_schedule(self):
        cfg=self.cfg
        for number in range(1,cfg['updates']+1):
            self.assertAlmostEqual(repo.schedule(cfg,number)['learning_rates']['critic'],1e-5)
        for invalid in (0,4,True,1.5):
            with self.assertRaises(ValueError):
                validate_config(dict(cfg,critic_epochs=invalid))

    def test_progress_does_not_duplicate_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for event in (dict(event='rollout_progress',phase='collecting',finished=4,planned=80),
                          dict(event='validation',wins=96,requested_episodes=128,win_rate=.75),
                          dict(phase='updated',rollout={'win_rate':.5},explained_variance=.4,
                               coop_public=.4,coop_central=.5,kl=.01,reference_penalty=.02)):
                log_progress(root,dict(event,time=0,update=2),self.cfg)
            self.assertFalse((root/'summary.log').exists())
            self.assertEqual(len((root/'progress.log').read_text().splitlines()),3)

    def test_kl_and_gradient_against_exact(self):
        logits=torch.tensor([-.3,.5],requires_grad=True)
        ref=torch.tensor([.8,.2])
        curr=logits.log_softmax(0)
        old=torch.tensor([.25,.75])
        ix=torch.tensor([0,1,1,1])
        estimate=expert_kl(curr[ix],old.log()[ix],ref.log()[ix])
        exact=(curr.exp()*(curr-ref.log())).sum()
        torch.testing.assert_close(estimate,exact)
        torch.testing.assert_close(torch.autograd.grad(estimate,logits,retain_graph=True)[0],
                                   torch.autograd.grad(exact,logits)[0])

    def test_hidden_decisions_stay_in_ppo_only(self):
        rows=[dict(round=r,seat=2,kind='economy',phase='PREP') for r in (8,14,15)]
        attach_targets([rows],[dict(fixture(),seed=4)])
        ix,targets=pack_targets(rows)
        self.assertEqual(ix.tolist(),[0,1])
        self.assertEqual(targets['normal'].tolist(),[1.,0.])
        self.assertIsNone(pack_targets(rows[-1:]))

    def test_joint_update_and_restore(self):
        case=legacy.LearningChecks
        case.setUpClass()
        obj=case()
        obj.setUp()
        model=obj.model
        model.enable_personal_critic()
        rows,_=obj.records()
        cfg=dict(self.cfg,model=model.cfg.to_dict(),bf16=False,microbatch=2,minibatch=2,target_kl=100.)
        for i,row in enumerate(rows):
            row.update(round=8,progress=7,phase='PREP',seat=2,mode='mode_multi_hard',
                       personal_value=0.,seat_rewards=[0.,0.,-.1,0.],shared_reward=1.,done=i==1)
        attach_targets([rows],[dict(fixture(),seed=5)])
        opt,groups=make_optimizer(model,cfg)
        initial={k:t.clone() for k,t in opt.coop_heads.state_dict().items()}
        current=repo.configure_update(model,opt,cfg,1)
        metrics=repo.update(model,opt,groups,[rows],current,'cpu',reference=model)
        self.assertEqual(metrics['optimizer_steps'],3)
        self.assertEqual(metrics['critic_optimizer_steps'],1)
        self.assertEqual(metrics['critic_epochs_completed'],1)
        for params,steps in ((groups['critic'],1),(opt.coop_heads.central.parameters(),1),
                             (opt.coop_heads.public.parameters(),3),(groups['actor'],3)):
            self.assertEqual({int(opt.state[p]['step']) for p in params if p in opt.state},{steps})
        for key in ('grad_actor','grad_critic','grad_coop_heads','coop_public','coop_central'):
            self.assertGreater(metrics[key],0)
        for head in ('central','public'):
            self.assertFalse(torch.equal(initial[head+'.3.weight'],opt.coop_heads[head][3].weight))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'last.pt'
            save(p,model,opt,cfg,1,None)
            _,restored,_,payload=load(p,obj.catalog,'cpu')
            self.assertEqual(payload['extra']['update'],1)
            torch.testing.assert_close(restored.coop_heads.state_dict(),opt.coop_heads.state_dict())
            self.assertEqual(restored.state_dict()['param_groups'],opt.state_dict()['param_groups'])
            torch.testing.assert_close(restored.state_dict()['state'],opt.state_dict()['state'])
