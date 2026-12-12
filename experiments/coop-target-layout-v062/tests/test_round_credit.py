"""Shared team clock, private termination and M0 checkpoint migration."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

import test_learning as legacy
from layout_rl import repository_ppo as repo
from layout_rl.checkpoint import load, save
from layout_rl.experiment import validate_config
from layout_rl.ppo import make_optimizer
from layout_rl.reward_tracking import RewardTracker
from layout_rl.runtime import ROOT


def config():
    return json.loads((ROOT/'config/ppo-coop-v4-m0-ddp2-hard-abyss-v3.json').read_text())


def step(s, rnd, team=0., private=0., tv=0., pv=0.):
    rewards = [0.] * 4
    rewards[s] = private
    return dict(seat=s, round=rnd, progress=rnd-1, kind='layout', phase='PREP',
                a_type=-1, done=False, shared_reward=team, seat_rewards=rewards,
                value=tv+pv, personal_value=pv)


class RoundCredit(unittest.TestCase):
    def test_eliminated_seat_uses_same_team_nodes_no_private_bootstrap(self):
        cfg = config()
        validate_config(cfg)
        for count in (1, 10, 30):
            ep = [step(0,9),step(1,9,.1),step(1,10,tv=.4,pv=-.2)]
            ep[1]['seat_rewards'][0] = -.3
            ep += [step(1,10) for _ in range(count)] + [step(1,11,team=1.,private=-.1,tv=.5)]
            ep[-1]['done'] = True
            flat, _, ret = repo.advantages([ep], cfg)
            self.assertEqual(len(flat),len(ep))
            expected = .1 + .97*(.05*.4 + .95*.97*(.05*.5 + .95))
            for r in ep[:2]:
                self.assertAlmostEqual(r['team_return'],expected)
            self.assertAlmostEqual(ep[0]['personal_return'],-.3)
            self.assertAlmostEqual(float(ret[0]),expected-.3,places=6)
            self.assertAlmostEqual(ep[1]['personal_return'],.97*(.05*(-.2)+.95*.995**count*.97*.95*(-.1)))

    def test_intra_only_own_actions_and_no_double_counting(self):
        ep = [step(0,1,.2,-.01), step(1,1,.1,-.02), step(0,1,.5,-.03,tv=.4,pv=-.1)]
        ep[-1]['done'] = True
        repo.advantages([ep], config())
        self.assertAlmostEqual(ep[0]['team_return'],.3+.005*.4+.995*.5)
        self.assertAlmostEqual(ep[0]['personal_return'],-.01-.005*.1-.995*.03)
        self.assertAlmostEqual(ep[1]['team_return'],.6)
        self.assertAlmostEqual(ep[1]['personal_return'],-.02)

    def test_lp_before_and_after_merge(self):
        tracker = RewardTracker()
        def frame(r, lp):
            return dict(pub=dict(round=r,bossRound=14,players=[dict(seat=0,lp=lp)]))
        tracker.observe(frame(13,20))
        tracker.observe(frame(13,15))  # voluntary spend during preparation
        tracker.observe(frame(14,10))
        tracker.terminal(frame(14,0)['pub'])
        self.assertEqual(tracker.personal_loss_fractions[0],.25)
        self.assertEqual(tracker.seat_loss_fractions[0],.75)

    def test_labels_and_penalties_per_seat(self):
        ep=[step(s,9) for s in range(4)]
        for r in ep:
            r.update(team_lp_loss_fraction=0.,personal_loss_fractions=[0.]*4,
                     seat_lp_loss_fractions=[0.]*4,timeouts_by_seat=[0]*4,repeat_states_by_seat=[0]*4)
        ep[-1]['done']=True
        result=dict(ep[-1],mode='mode_multi_abyss',victory=True,hidden_cleared=False,
                    bands_by_seat=list('abcd'),force_band='b',team_lp_loss_fraction=.25,
                    personal_loss_fractions=[1.,0.,0.,0.],rounds_passed=9)
        repo.reweight_rooms([ep],[result],config())
        self.assertEqual([r['band'] for r in ep],list('abcd'))
        self.assertEqual([r['forced_band'] for r in ep],[False,True,False,False])
        self.assertTrue(all(r['policy_weight']==1 for r in ep))
        self.assertEqual(ep[-1]['seat_rewards'],[-.30,0.,0.,0.])
        self.assertAlmostEqual(ep[-1]['shared_reward'],1.5+.05-.025)

    def test_warm_restart_two_heads_full_update_and_resume(self):
        legacy.LearningChecks.setUpClass()
        f=legacy.LearningChecks()
        f.setUp()
        rows,_=f.records()
        cfg=dict(config(),model=f.cfg['model'],bf16=False,minibatch=2,microbatch=2,
                 epochs=1,reference_coefficient=0.)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.pt'
            opt,_=make_optimizer(f.model,f.cfg)
            save(path,f.model,opt,f.cfg,20,None)
            m,opt,groups,_=load(path,f.catalog,'cpu',load_optimizer=False,optimizer_cfg=cfg)
            for k,v in f.model.state_dict().items():
                self.assertTrue(torch.equal(m.state_dict()[k],v))
            self.assertEqual(m.critic_personal[-1].weight.count_nonzero(),0)
            for i,r in enumerate(rows):
                r.update(seat=0,round=1,progress=0,phase='PREP',personal_value=0.,done=i==1,
                         shared_reward=float(i),seat_rewards=[-.1,0.,0.,0.])
            for number in (1,6):
                current=repo.configure_update(m,opt,cfg,number)
                stats=repo.update(m,opt,groups,[rows],current,'cpu')
                self.assertGreater(stats['team_value_loss'],0)
                self.assertGreater(stats['personal_value_loss'],0)
                self.assertEqual(stats['grad_actor']==0,number==1)
            self.assertGreater(m.critic_personal[-1].weight.count_nonzero(),0)
            save(path,m,opt,cfg,6,None)
            resumed,restored,_,_=load(path,f.catalog,'cpu')
            self.assertEqual(len(restored.state),len(opt.state))
            self.assertTrue(torch.equal(resumed.critic_personal[-1].weight,m.critic_personal[-1].weight))

    def test_v4_elimination_credit_and_schedule(self):
        from layout_rl.training_checks import result_diagnostics
        cfg = json.loads((ROOT/'config/ppo-coop-v4-m0-ddp2-hard-abyss-v4.json').read_text())
        validate_config(cfg)
        self.assertTrue(repo.schedule(cfg,20)['critic_only'])
        self.assertFalse(repo.schedule(cfg,21)['critic_only'])
        for victory, deaths in [(True,[9,13,14,None]), (False,[9,13,13,13])]:
            ep = [step(0,9), step(0,9), step(1,9), step(1,13), step(2,13), step(3,13)]
            if victory:
                ep += [step(2,14),step(3,14)]
            for r in ep:
                r.update(team_lp_loss_fraction=0., personal_loss_fractions=[0.]*4,
                         seat_lp_loss_fractions=[0.]*4, timeouts_by_seat=[0]*4, repeat_states_by_seat=[0]*4)
            ep[-1]['done'] = True
            result = dict(ep[-1], victory=victory, hidden_cleared=False, rounds_passed=14 if victory else 12,
                          boss_round=14, eliminated_rounds_by_seat=deaths)
            repo.reweight_rooms([ep],[result],config())
            repo.advantages([ep],config())
            shared = [r['team_return'] for r in ep]
            repo.reweight_rooms([ep],[result],cfg)
            repo.advantages([ep],cfg)
            self.assertEqual([r['team_return'] for r in ep],shared)
            self.assertEqual(ep[0]['seat_rewards'],[0.]*4)
            self.assertEqual(ep[1]['seat_rewards'],[-.4,0.,0.,0.])
            self.assertAlmostEqual(ep[1]['personal_return'],-.4)
            self.assertAlmostEqual(ep[0]['personal_return'],-.4*.995)
            self.assertEqual(ep[3]['seat_rewards'],[0.,-.2,0.,0.])
            self.assertAlmostEqual(ep[5]['personal_return'],0. if victory else -.2)
            total = -.6 if victory else -1.
            self.assertAlmostEqual(sum(r['reward_components']['death'] for r in ep),total/4)
            self.assertAlmostEqual(result_diagnostics([result],cfg)['reward_totals']['death'],total/4)
        capped = dict(result,eliminated_rounds_by_seat=[5,7,14,15])
        self.assertEqual(repo.elimination_penalties(capped,cfg['reward']),{0:-.5,1:-.5})
