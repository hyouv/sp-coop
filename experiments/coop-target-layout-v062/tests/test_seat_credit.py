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
        torch.testing.assert_close(after['value'],torch.zeros(2),rtol=0,atol=1e-7)

    def _v2_row(self,seat,*,phase='CHOICE',progress=0,timeouts_by_seat=None,repeat_states_by_seat=None,seat_lp_loss_fractions=None,done=False):
        tb=list(timeouts_by_seat or [0,0,0,0])
        rb=list(repeat_states_by_seat or [0,0,0,0])
        sb=list(seat_lp_loss_fractions or [0.,0.,0.,0.])
        return dict(seat=seat,kind='economy',a_type=0,value=0.,phase=phase,progress=progress,
            timeouts=sum(tb),timeouts_by_seat=tb,repeat_states=sum(rb),repeat_states_by_seat=rb,
            team_lp_loss_fraction=sum(sb)/4,seat_lp_loss_fractions=sb,done=done,round_end=False,discount=1.)

    def test_v2_private_penalties_only_affect_triggering_seat(self):
        cfg=dict(self.cfg,credit_assignment='seat_local_plus_team_reward_v2',local_penalty_divisor=1,own_lp_weight=0.5)
        ep=[
            self._v2_row(0,phase='PREP',timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0]),
            self._v2_row(1,phase='CHOICE',timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[1,0,0,0]),
            self._v2_row(2,phase='CHOICE',timeouts_by_seat=[2,0,0,0],repeat_states_by_seat=[1,0,0,0]),
            self._v2_row(3,phase='CHOICE',timeouts_by_seat=[2,0,0,0],repeat_states_by_seat=[1,0,0,0]),
            self._v2_row(0,phase='CHOICE',timeouts_by_seat=[2,0,0,0],repeat_states_by_seat=[1,0,0,0],done=True),
        ]
        result=dict(rounds_passed=0,timeouts=2,timeouts_by_seat=[2,0,0,0],
            repeat_states=1,repeat_states_by_seat=[1,0,0,0],
            team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],victory=True,hidden_cleared=False)
        reweight_rooms([ep],[result],cfg)
        self.assertAlmostEqual(ep[0]['seat_reward_components'][0]['prep'],-0.0005)
        self.assertAlmostEqual(ep[0]['seat_reward_components'][0]['repeat'],-0.015)
        self.assertAlmostEqual(ep[1]['seat_reward_components'][0]['forced'],-0.5)
        for s in (1,2,3):
            self.assertEqual(ep[0]['seat_reward_components'][s]['prep'],0.)
            self.assertEqual(ep[0]['seat_reward_components'][s]['repeat'],0.)
            self.assertEqual(ep[1]['seat_reward_components'][s]['forced'],0.)
        _,projected=project_episode(ep,mode='seat_local_plus_team_reward_v2')
        self.assertAlmostEqual(projected[0]['reward'],-0.0005-0.015-0.5)
        for i in (1,2,3,4):self.assertAlmostEqual(projected[i]['reward'],1.5)
        _,_,ret=advantages([ep],cfg)
        self.assertAlmostEqual(float(ret[0]),-0.5155+0.95*1.5,places=5)
        for i in (1,2,3,4):self.assertAlmostEqual(float(ret[i]),1.5,places=5)

    def test_v2_lp_loss_splits_own_and_team_with_exact_scale_conservation(self):
        for own_w in (0.5,0.0,1.0):
            cfg=dict(self.cfg,credit_assignment='seat_local_plus_team_reward_v2',local_penalty_divisor=1,own_lp_weight=own_w)
            ep=[self._v2_row(s,done=s==3) for s in range(4)]
            result=dict(rounds_passed=0,timeouts=0,timeouts_by_seat=[0]*4,repeat_states=0,repeat_states_by_seat=[0]*4,
                team_lp_loss_fraction=0.25,seat_lp_loss_fractions=[1.,0.,0.,0.],victory=False,hidden_cleared=False)
            reweight_rooms([ep],[result],cfg)
            _,_,ret=advantages([ep],cfg)
            expected_s0=-1.5-0.15*(own_w*1.0+(1.0-own_w)*0.25)
            expected_other=-1.5-0.15*(own_w*0.0+(1.0-own_w)*0.25)
            self.assertAlmostEqual(float(ret[0]),expected_s0,places=5)
            for s in (1,2,3):self.assertAlmostEqual(float(ret[s]),expected_other,places=5)
            self.assertAlmostEqual(float(ret.mean()),-1.5-0.15*0.25,places=5)

    def test_v2_reward_tracker_tracks_per_seat_lp_and_repeats(self):
        tracker=RewardTracker()
        def frame(seat,rnd,lps):return dict(seat=seat,phase='PREP',own={},pub=dict(round=rnd,players=[dict(seat=i,lp=lp) for i,lp in enumerate(lps)]))
        tracker.observe(frame(0,1,[10,10,10,10]),decision=True)
        tracker.observe(frame(0,1,[10,10,10,10]),decision=True)
        tracker.observe(frame(2,1,[10,10,10,10]),decision=True)
        tracker.observe(frame(2,1,[10,10,10,10]),decision=True)
        tracker.observe(frame(1,2,[5,10,10,8]),decision=True)
        tracker.terminal(dict(round=2,players=[dict(seat=i,lp=lp) for i,lp in enumerate([5,6,10,8])]))
        f=tracker.fields()
        self.assertEqual(f['repeat_states'],2)
        self.assertEqual(f['repeat_states_by_seat'],[1,0,1,0])
        self.assertEqual(f['seat_lp_loss_fractions'],[0.5,0.4,0.0,0.2])
        self.assertAlmostEqual(f['team_lp_loss_fraction'],0.275)

    def test_v2_eliminated_seat_stops_taking_private_penalties_but_keeps_shared_terminal(self):
        cfg=dict(self.cfg,credit_assignment='seat_local_plus_team_reward_v2',local_penalty_divisor=1,own_lp_weight=0.5)
        ep=[
            self._v2_row(0,phase='CHOICE',progress=0),
            self._v2_row(1,phase='PREP',progress=1,timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],seat_lp_loss_fractions=[0.,0.,0.,0.]),
            self._v2_row(1,phase='CHOICE',progress=1,timeouts_by_seat=[0,1,0,0],repeat_states_by_seat=[0,1,0,0],seat_lp_loss_fractions=[0.,0.,0.,0.],done=True),
        ]
        result=dict(rounds_passed=2,timeouts=1,timeouts_by_seat=[0,1,0,0],repeat_states=1,repeat_states_by_seat=[0,1,0,0],
            team_lp_loss_fraction=0.125,seat_lp_loss_fractions=[0.,0.5,0.,0.],victory=True,hidden_cleared=False)
        reweight_rooms([ep],[result],cfg)
        _,projected=project_episode(ep,mode='seat_local_plus_team_reward_v2')
        expected_s0=0.04+0.97*(0.04+0.5*(-0.15)*0.125+1.5)
        self.assertAlmostEqual(projected[0]['reward'],expected_s0,places=6)
        self.assertAlmostEqual(projected[1]['reward'],-0.0005-0.25-0.015,places=6)
        self.assertAlmostEqual(projected[2]['reward'],0.04+0.5*(-0.15)*(0.5+0.125)+1.5,places=6)

if __name__=='__main__':unittest.main()
