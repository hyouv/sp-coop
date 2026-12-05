import json
import unittest
from copy import deepcopy
import torch
from layout_rl.runtime import ROOT
from layout_rl.repository_ppo import advantages,reweight_rooms
from layout_rl.seat_credit import project_episode
from layout_rl.reward_tracking import RewardTracker
from layout_rl.training_checks import CooperationTracker,result_diagnostics
from layout_rl.bc_select import room_split,ValidationMetrics


def row(seat,reward=0.,done=False,round_end=False,discount=1.):
    return dict(seat=seat,kind='economy',a_type=0,value=0.,reward=reward,done=done,round_end=round_end,discount=discount)


class SeatCreditChecks(unittest.TestCase):
    def setUp(self):self.cfg=json.loads((ROOT/'config/ppo-coop-seat.json').read_text())

    def test_teammate_zero_reward_steps_do_not_decay_own_gae(self):
        short=[row(0),row(1),row(0,1.5,True)]
        long=[row(0)]+[row(1) for _ in range(100)]+[row(0,1.5,True)]
        _,_,a=advantages([short],self.cfg);_,_,b=advantages([long],self.cfg)
        self.assertAlmostEqual(float(a[0]),float(b[0]));self.assertAlmostEqual(float(a[0]),1.5*.95)

    def test_shared_result_reaches_every_seats_last_action_once(self):
        ep=[row(i,reward=1.5 if i==3 else 0.,done=i==3) for i in range(4)]
        groups,projected=project_episode(ep)
        self.assertEqual(len(groups),4)
        self.assertTrue(all(t['done'] and t['reward']==1.5 for t in projected.values()))
        _,_,ret=advantages([ep],self.cfg);torch.testing.assert_close(ret,torch.full((4,),1.5))
        self.assertEqual(sum(t['reward'] for t in ep),1.5)

    def test_multiple_round_gaps_discount_rewards_and_next_bootstrap(self):
        ep=[row(0,.04,round_end=True,discount=.97),row(1,.04,round_end=True,discount=.97),row(0,1.5,True)]
        _,projected=project_episode(ep)
        self.assertAlmostEqual(projected[0]['reward'],.04+.97*.04)
        self.assertAlmostEqual(projected[0]['discount'],.97**2)
        self.assertEqual(projected[0]['next_index'],2)

    def test_other_seat_values_do_not_bootstrap_this_seat(self):
        a=[row(0),row(1),row(0,1.,True)];b=deepcopy(a);b[1]['value']=1000.
        _,_,ra=advantages([a],self.cfg);_,_,rb=advantages([b],self.cfg)
        self.assertEqual(float(ra[0]),float(rb[0]))

    def test_sparse_seat_waits_to_terminal_without_truncation(self):
        ep=[row(0,.04,round_end=True,discount=.97),row(1,.04,round_end=True,discount=.97),row(1,1.5,True)]
        _,projected=project_episode(ep)
        self.assertTrue(projected[0]['done']);self.assertIsNone(projected[0]['next_index'])
        self.assertAlmostEqual(projected[0]['reward'],.04+.97*.04+.97**2*1.5)

    def test_four_seat_penalties_have_solo_scale(self):
        tr=dict(row(0,done=True),phase='PREP',progress=0,timeouts=0,repeat_states=0,team_lp_loss_fraction=0.)
        result=dict(rounds_passed=0,timeouts=4,repeat_states=4,team_lp_loss_fraction=0.,victory=False,hidden_cleared=False)
        reweight_rooms([[tr]],[result],self.cfg)
        self.assertEqual(tr['reward_components']['forced'],-.25)
        self.assertEqual(tr['reward_components']['repeat'],-.015)
        self.assertEqual(tr['reward_components']['prep'],-.000125)
        self.assertAlmostEqual(tr['reward'],sum(tr['reward_components'].values()))

    def test_terminal_lp_loss_counted_without_second_round_snapshot(self):
        tracker=RewardTracker();players=[dict(seat=i,lp=10) for i in range(4)]
        tracker.observe(dict(pub=dict(round=1,players=players)))
        final=[dict(p,lp=0 if p['seat']==0 else 10) for p in players]
        tracker.terminal(dict(round=1,players=final));self.assertEqual(tracker.loss_fraction,.25)
        tracker.terminal(dict(round=1,players=final));self.assertEqual(tracker.loss_fraction,.25)

    def test_purchase_diagnostics_require_a_valid_buy_slot(self):
        tracker=CooperationTracker();frame=dict(actions=[dict(t='g.buy',slot=0)],own=dict(shop=dict(slots=[dict(id='unit_a')])))
        self.assertEqual(tracker.purchase(frame,0),'unit_a');self.assertIsNone(tracker.purchase(frame,3))
        tracker.buys[0]['unit_a']=1;tracker.buys[1]['unit_a']=2
        self.assertEqual(tracker.fields()['purchase_overlap'][0]['jaccard'],1.)

    def test_fixed_room_holdout_is_disjoint_and_stratified(self):
        shards=[dict(mode='normal' if i<480 else 'hard',seed=i) for i in range(600)]
        split=room_split(shards)
        self.assertEqual(split['training_rooms'],540);self.assertEqual(split['validation_rooms'],60)
        self.assertEqual(split['validation_by_mode'],dict(normal=48,hard=12))
        self.assertFalse(set(split['training_indices'])&set(split['validation_indices']))
        self.assertEqual(split,room_split(shards))

    def test_validation_selection_uses_branch_sample_counts(self):
        metrics=ValidationMetrics()
        for lp in ([-1.,-2.,-6.],[-3.,-8.]):
            n=len(lp);batch=dict(reductions=dict(economy=dict(indices=torch.arange(n-1),scale=torch.ones(n-1)),
                layout=dict(indices=torch.tensor([n-1]),scale=torch.tensor([2]))),returns=torch.zeros(n),size=n,branches=[])
            metrics.add(dict(log_prob=torch.tensor(lp),value=torch.zeros(n)),batch)
        result=metrics.result();self.assertEqual(result['economy_nll'],2.)
        self.assertEqual(result['layout_nll'],3.5);self.assertEqual(result['selection_score'],5.5)

    def test_zero_value_output_does_not_change_policy_probabilities(self):
        import test_learning as legacy
        from layout_rl.ppo import evaluate_rows
        legacy.LearningChecks.setUpClass();fixture=legacy.LearningChecks();fixture.setUp();rows,_=fixture.records()
        with torch.no_grad():
            before=evaluate_rows(fixture.model,rows,'cpu')
            fixture.model.critic_head[-1].weight.zero_();fixture.model.critic_head[-1].bias.zero_()
            after=evaluate_rows(fixture.model,rows,'cpu')
        torch.testing.assert_close(before['log_prob'],after['log_prob'],rtol=0,atol=0)
        torch.testing.assert_close(before['entropy'],after['entropy'],rtol=0,atol=0)
        torch.testing.assert_close(after['value'],torch.zeros(2),rtol=0,atol=0)


if __name__=='__main__':unittest.main()
