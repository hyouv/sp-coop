import json
from pathlib import Path
import tempfile
import unittest

import torch
import test_learning as legacy
from test_round_credit import step
from layout_rl.checkpoint import save, load
from layout_rl.experiment import validate_config
from layout_rl.ppo import make_optimizer
from layout_rl.repository_ppo import advantages, configure_update, update
from layout_rl.runtime import ROOT
from layout_rl.seat_cycle import SeatCycle, select_policy_batch


def config():
    return json.loads((ROOT/'config/ppo-coop-v6-m0-ddp2-seat20.json').read_text())


class CycleTests(unittest.TestCase):
    def test_schedule_and_routing(self):
        cfg = config()
        validate_config(cfg)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg, paired_win_weight=.5))
        model = torch.nn.Linear(2, 2)
        cycle = SeatCycle(model, cfg['seat_sync_interval'])
        self.assertFalse(cycle.frozen.training)
        self.assertFalse(any(p.requires_grad for p in cycle.frozen.parameters()))
        self.assertNotEqual(cycle.frozen.weight.data_ptr(), model.weight.data_ptr())
        last = model.weight.detach().clone()
        for number in range(1, 82):
            seat = ((number-1)//20)%4
            self.assertEqual(cycle.seat, seat)
            self.assertEqual(cycle.synced, (number-1)//20*20)
            ready = {i: (dict(seat=i%4, kind='layout' if i<4 else 'economy'),) for i in range(8)}
            while ready:
                policy, slots = select_policy_batch(ready, model, cycle)
                for i in slots:
                    self.assertIs(policy, model if i%4==seat else cycle.frozen)
                    del ready[i]
            with torch.no_grad():
                model.weight.add_(1.)
            self.assertTrue(torch.equal(last, cycle.frozen.weight))
            cycle.finish(model, number)
            if number%20==0:
                last = model.weight.detach().clone()
            self.assertTrue(torch.equal(last, cycle.frozen.weight))
            if number==20:
                self.assertIsNone(cycle.checkpoint(20))
                self.assertEqual(SeatCycle(model,20,20).seat, 1)
        with self.assertRaises(ValueError):
            SeatCycle(model,20,81)

    def test_only_learner_rows_but_full_team_outcome(self):
        cfg = dict(config(), learning_seat=2)
        episodes = []
        for sign in (-1,1):
            ep = [step(1,12,private=20.),step(2,12,private=-.25),
                  step(3,12),step(0,13),step(1,14,team=sign*1.5)]
            ep[-1]['done'] = True
            episodes.append(ep)
        flat, adv, ret = advantages(episodes,cfg,distributed=False)
        self.assertEqual([r['seat'] for r in flat],[2,2])
        self.assertAlmostEqual(float(ret[1]),-.25+1.5*(.97*.95)**2,places=6)
        self.assertAlmostEqual(float(adv.sum()),0.,places=6)
        self.assertGreater(adv[1],0.)

    def test_ppo_and_mid_block_restore(self):
        legacy.LearningChecks.setUpClass()
        fx = legacy.LearningChecks()
        fx.setUp()
        m = fx.model
        m.enable_personal_critic()
        cfg = dict(config(),model=fx.cfg['model'],bf16=False,minibatch=2,microbatch=2,
                   epochs=1,reference_coefficient=0.)
        opt,groups = make_optimizer(m,cfg)
        cycle = SeatCycle(m,20)
        before = {k:v.clone() for k,v in m.state_dict().items()}
        rows,_ = fx.records()
        for r in rows:
            r.update(seat=0,round=1,progress=0,phase='PREP',personal_value=0.,done=False,
                     shared_reward=0.,seat_rewards=[-.1,0.,0.,0.])
        # Frozen transitions intentionally have no observation/action tensors.
        rows.extend([step(1,1),step(2,1),step(3,2,team=1.)])
        rows[-1]['done']=True
        current = dict(configure_update(m,opt,cfg,1),learning_seat=cycle.seat)
        stats = update(m,opt,groups,[rows],current,'cpu')
        self.assertEqual(stats['transitions'],2)
        self.assertGreater(stats['grad_actor'],0)
        self.assertGreater(stats['grad_critic'],0)
        cycle.finish(m,1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'last.pt'
            save(path,m,opt,cfg,1,None,seat_cycle=cycle)
            restored,optimizer,_,payload = load(path,fx.catalog,'cpu')
            self.assertEqual(len(optimizer.state),len(opt.state))
            resumed = SeatCycle(restored,20,1,payload['seat_cycle'])
            self.assertTrue(all(torch.equal(v,before[k]) for k,v in resumed.frozen.state_dict().items()))
            self.assertTrue(any(not torch.equal(v,before[k]) for k,v in restored.state_dict().items()))
