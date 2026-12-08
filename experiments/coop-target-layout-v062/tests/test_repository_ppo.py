import json
import unittest
from copy import deepcopy
import torch
import test_learning as legacy
from layout_rl.runtime import ROOT
from layout_rl import repository_ppo as repo
from layout_rl.ppo import make_optimizer
from layout_rl.experiment import validate_config
from layout_rl.reward_tracking import RewardTracker


class RepositoryMathChecks(unittest.TestCase):
    def setUp(self):self.cfg=json.loads((ROOT/'config/ppo-repository-normal.json').read_text())

    def test_schedule_preserves_repository_horizon_and_warmup(self):
        validate_config(self.cfg)
        for n in range(1,6):self.assertTrue(repo.schedule(self.cfg,n)['critic_only'])
        first=repo.schedule(self.cfg,6);last=repo.schedule(self.cfg,360)
        self.assertFalse(first['critic_only']);self.assertEqual(first['learning_rates']['actor'],2.5e-5)
        self.assertEqual(first['learning_rates']['critic'],1e-4)
        self.assertEqual(repo.schedule(self.cfg,106)['reference_coefficient'],0.)
        self.assertEqual(last['learning_rates']['actor'],4e-6)
        self.assertEqual(last['learning_rates']['critic'],3e-5)
        self.assertAlmostEqual(last['entropy_coefficient'],.0008)
        self.assertGreater(repo.schedule(self.cfg,25)['learning_rates']['actor'],2.4e-5)

    def test_gae_opening_mc_and_intra_round_decay(self):
        ep=[dict(kind='economy',a_type=a,done=i==3,value=0.,reward=float(i==3),round_end=i==1)
            for i,a in enumerate([14,0,16,0])]
        _,adv,ret=repo.advantages([ep],self.cfg)
        torch.testing.assert_close(ret,torch.tensor([.97,.97*.95*.95,1.,1.]))
        self.assertAlmostEqual(float(adv[[0,2]].mean()),0.,places=5)
        self.assertAlmostEqual(float(adv[[1,3]].mean()),0.,places=5)

    def test_microbatch_conditional_entropy_has_exact_logical_gradient(self):
        cfg=dict(self.cfg,critic_only=False)
        rows=[dict(kind='economy',phase='CHOICE' if i==3 else 'PREP',a_type=0,old_log_prob=0.) for i in range(5)]
        p=torch.tensor(.13,requires_grad=True)
        def output(n):
            return dict(log_prob=p.expand(n),value=(p*2).expand(n),entropy=(p*3).expand(n),full_entropy=(p*4).expand(n))
        whole,_=repo.objective(output(5),rows,torch.ones(5),torch.zeros(5),cfg,torch.zeros(5),5,1)
        expected=torch.autograd.grad(whole,p)[0]
        pieces=[]
        for start in (0,2,4):
            sub=rows[start:start+2];n=len(sub)
            loss,_=repo.objective(output(n),sub,torch.ones(n),torch.zeros(n),cfg,torch.zeros(n),5,1)
            pieces.append(loss*n/5)
        actual=torch.autograd.grad(sum(pieces),p)[0]
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)

    def test_reward_counters_include_terminal_and_forced_interventions(self):
        def row(i):return dict(kind='economy',phase='PREP',progress=i,timeouts=i,repeat_states=i,
            team_lp_loss_fraction=i*.1,done=i==1,value=0.,a_type=0)
        ep=[row(0),row(1)]
        result=dict(rounds_passed=2,timeouts=2,repeat_states=3,team_lp_loss_fraction=.3,victory=False,hidden_cleared=False)
        repo.reweight_rooms([ep],[result],self.cfg)
        self.assertAlmostEqual(ep[0]['reward'],-.0005+.04-.25-.015-.015)
        self.assertAlmostEqual(ep[1]['reward'],-.0005+.04-.25-.03-.03-1.5)

    def test_repeat_tracking_is_per_seat_and_excludes_intentional_layout_phase(self):
        def frame(seat,rnd,lps):return dict(seat=seat,phase='PREP',own={},pub=dict(round=rnd,players=[dict(seat=i,lp=lp) for i,lp in enumerate(lps)]))
        t=RewardTracker()
        t.observe(frame(0,1,[10]*4),decision=True)
        t.observe(frame(1,1,[10]*4),decision=True)
        t.observe(frame(0,1,[10]*4),decision=True,is_layout=True)
        self.assertEqual(t.repeats,0)
        t.observe(frame(0,1,[10]*4),decision=True)
        self.assertEqual(t.repeats,1)
        t.observe(frame(0,2,[5,10,10,10]),decision=True)
        self.assertEqual(t.loss_fraction,.125)
        self.assertEqual(t.repeats,1)

    def test_stage2_config_validates_and_schedules_warm_restart(self):
        cfg=json.loads((ROOT/'config/ppo-coop-seat-bc10-stage2.json').read_text(encoding='utf-8'))
        validate_config(cfg)
        self.assertNotIn('critic_initialization',cfg)
        self.assertEqual(cfg['critic_warmup_updates'],0)
        self.assertEqual(cfg['reference_coefficient'],0.0)
        first=repo.schedule(cfg,1)
        last=repo.schedule(cfg,150)
        self.assertFalse(first['critic_only'])
        self.assertEqual(first['stage'],'full')
        self.assertAlmostEqual(first['learning_rates']['actor'],1.2e-5)
        self.assertAlmostEqual(first['learning_rates']['layout'],1.2e-5)
        self.assertAlmostEqual(first['learning_rates']['critic'],4.8e-5)
        self.assertAlmostEqual(first['entropy_coefficient'],0.0015)
        self.assertAlmostEqual(first['strategic_entropy_coefficient'],0.0006)
        self.assertEqual(first['reference_coefficient'],0.0)
        self.assertAlmostEqual(last['learning_rates']['actor'],5e-6)
        self.assertAlmostEqual(last['learning_rates']['critic'],2e-5)
        self.assertAlmostEqual(last['entropy_coefficient'],0.001)
        self.assertAlmostEqual(last['strategic_entropy_coefficient'],0.0004)
        self.assertEqual(last['reference_coefficient'],0.0)
        mixed=dict(cfg,train_modes=['mode_multi_normal','mode_multi_hard'],train_probabilities=[0.8,0.2])
        validate_config(mixed)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,reference_coefficient=-0.01))

    def test_stage2_local_reward_config_validates_and_schedules(self):
        cfg=json.loads((ROOT/'config/ppo-coop-seat-bc10-stage2-local-reward.json').read_text(encoding='utf-8'))
        validate_config(cfg)
        self.assertEqual(cfg['credit_assignment'],'seat_local_plus_team_reward_v2')
        self.assertEqual(cfg['local_penalty_divisor'],1)
        self.assertEqual(cfg['own_lp_weight'],0.5)
        for n in range(1,6):
            s=repo.schedule(cfg,n)
            self.assertTrue(s['critic_only'])
            self.assertAlmostEqual(s['learning_rates']['critic'],1e-4)
        s6=repo.schedule(cfg,6)
        self.assertFalse(s6['critic_only'])
        self.assertAlmostEqual(s6['learning_rates']['actor'],1.2e-5)
        self.assertAlmostEqual(s6['learning_rates']['critic'],4.8e-5)
        self.assertEqual(s6['reference_coefficient'],0.0)
        s150=repo.schedule(cfg,150)
        self.assertAlmostEqual(s150['learning_rates']['actor'],5e-6)
        self.assertAlmostEqual(s150['learning_rates']['critic'],2e-5)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,local_penalty_divisor=4))
        for bad_w in (-0.1,1.2):
            with self.assertRaises(ValueError):
                validate_config(dict(cfg,own_lp_weight=bad_w))

    def test_hard_curriculum_config_validates_and_anneals_train_probabilities(self):
        cfg=json.loads((ROOT/'config/ppo-coop-seat-bc10-stage2-local-hard.json').read_text(encoding='utf-8'))
        validate_config(cfg)
        self.assertEqual(cfg['train_modes'],['mode_multi_normal','mode_multi_hard'])
        for n in (1,5,6):
            p=repo.schedule(cfg,n)['train_probabilities']
            self.assertAlmostEqual(p[0],0.3);self.assertAlmostEqual(p[1],0.7)
        p_mid=repo.schedule(cfg,35)['train_probabilities']
        self.assertAlmostEqual(p_mid[0],0.3-0.1*(29/59),places=6)
        self.assertAlmostEqual(p_mid[1],0.7+0.1*(29/59),places=6)
        for n in (65,150):
            p_end=repo.schedule(cfg,n)['train_probabilities']
            self.assertAlmostEqual(p_end[0],0.2);self.assertAlmostEqual(p_end[1],0.8)
        self.assertAlmostEqual(cfg['learning_rates']['actor'],2.5e-5)
        self.assertAlmostEqual(cfg['actor_lr_end'],8e-6)
        self.assertAlmostEqual(cfg['entropy_coefficient'],0.0015)
        self.assertAlmostEqual(cfg['entropy_coefficient_end'],0.001)
        self.assertAlmostEqual(cfg['strategic_entropy_multiplier'],2.0)
        self.assertAlmostEqual(cfg['strategic_entropy_coefficient'],0.0006)
        self.assertAlmostEqual(cfg['strategic_entropy_coefficient_end'],0.0004)
        self.assertAlmostEqual(cfg['reward']['late_round_progress'],0.10)
        self.assertEqual(cfg['reward']['late_round_start'],7)
        self.assertAlmostEqual(cfg['reward']['boss_damage'],0.6)
        self.assertAlmostEqual(cfg['reward']['shop_level_5'],0.0)
        self.assertAlmostEqual(cfg['reward']['shop_level_6'],0.0)
        self.assertAlmostEqual(cfg['hard_win_policy_weight'],4.0)
        self.assertAlmostEqual(cfg['hard_boss_policy_weight'],1.5)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,train_probabilities_end=[0.5,0.6]))
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,train_probabilities_anneal_updates=0))

    def test_level_up_is_strategic_action_type(self):
        from layout_rl.inventory_codec import TYPE_LEVEL_UP,TYPE_BUY,TYPE_REFRESH
        self.assertIn(TYPE_LEVEL_UP,repo.STRATEGIC_ACTION_TYPES)
        self.assertTrue(repo.strategic(dict(kind='economy',phase='PREP',a_type=TYPE_LEVEL_UP)))
        self.assertFalse(repo.strategic(dict(kind='economy',phase='PREP',a_type=TYPE_BUY)))
        self.assertFalse(repo.strategic(dict(kind='economy',phase='PREP',a_type=TYPE_REFRESH)))
        self.assertFalse(repo.strategic(dict(kind='layout',phase='PREP',a_type=TYPE_LEVEL_UP)))

    def test_late_progress_boss_damage_and_shop_level_milestones(self):
        cfg=json.loads((ROOT/'config/ppo-coop-seat-bc10-stage2-local-reward.json').read_text(encoding='utf-8'))
        cfg['reward']=dict(cfg['reward'],late_round_progress=0.10,late_round_start=7,boss_damage=0.6,shop_level_5=0.06,shop_level_6=0.04)
        validate_config(cfg)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,reward=dict(cfg['reward'],boss_damage=-0.1)))
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,reward=dict(cfg['reward'],late_round_start=15)))
        # RewardTracker monotonic max_shop_levels_by_seat
        def frame(rnd,lvs):
            return dict(seat=0,phase='PREP',own={},pub=dict(round=rnd,players=[dict(seat=i,lp=20,shopLevel=lv) for i,lv in enumerate(lvs)]))
        tracker=RewardTracker()
        tracker.observe(frame(1,[1,1,1,1]))
        tracker.observe(frame(8,[5,4,4,4]))
        tracker.observe(frame(9,[4,6,4,4]))
        self.assertEqual(tracker.fields()['max_shop_levels_by_seat'],[5,6,4,4])
        # reweight_rooms v2: seat 0 reaches L5 between step 0->1, seat 1 reaches L5+L6 between step 1->terminal; progress spans R6->R8
        def row(seat,prog,lvs,done=False):
            return dict(kind='economy',phase='PREP',seat=seat,progress=prog,timeouts=0,repeat_states=0,
                timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],
                team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],
                max_shop_levels_by_seat=list(lvs),done=done,value=0.,a_type=0)
        ep=[row(0,5,[4,4,4,4]),row(1,8,[5,4,4,4],done=True)]
        result=dict(rounds_passed=14,timeouts=0,repeat_states=0,timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],
            team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],max_shop_levels_by_seat=[5,6,4,4],
            boss_damage_ratio=0.5,victory=False,hidden_cleared=False)
        repo.reweight_rooms([ep],[result],cfg)
        # Step 0->1: rounds 6 (0.04), 7 (0.10), 8 (0.10) = 0.24; seat 0 gets L5 (+0.06), prep (-0.0005)
        self.assertAlmostEqual(ep[0]['shared_reward'],0.04+0.10+0.10,places=6)
        self.assertAlmostEqual(ep[0]['seat_rewards'][0],0.06-0.0005,places=6)
        self.assertAlmostEqual(ep[0]['seat_rewards'][1],0.0,places=6)
        # Step 1->terminal: rounds 9..14 (6*0.10=0.60) + boss_damage (0.6*0.5=0.30) + failure (-1.5); seat 1 gets L5+L6 (+0.10) + prep (-0.0005)
        self.assertAlmostEqual(ep[1]['shared_reward'],0.60+0.30-1.5,places=6)
        self.assertAlmostEqual(ep[1]['seat_rewards'][1],0.06+0.04-0.0005,places=6)
        self.assertAlmostEqual(ep[1]['seat_rewards'][0],0.0,places=6)

    def test_summary_log_formatters(self):
        from layout_rl.training_checks import format_update_summary,format_validation_summary
        m=dict(update=6,stage='full',kl=0.005,clip_fraction=0.05,explained_variance=0.95,entropy=0.61,strategic_entropy=0.92,
            effective_learning_rates=dict(actor=2.5e-5),optimizer_seconds=100.0,
            epoch_statistics=[dict(branch_kl=dict(economy=0.006,layout=0.003))],
            rollout=dict(avg_rounds=11.5,elapsed_sec=240.0,sim_errors=0,layout=dict(blocked=0),
                by_mode=dict(mode_multi_normal=dict(wins=60,games=70),mode_multi_hard=dict(wins=10,games=170))))
        rooms=[dict(max_shop_levels_by_seat=[5,6,4,4])]
        line=format_update_summary(m,rooms)
        self.assertIn('u006 (full)',line);self.assertIn('L5=50.0% L6=25.0%',line);self.assertIn('kl=0.0050',line)
        vline=format_validation_summary(dict(update=6,win_rate=0.3333,avg_rounds=11.4,sim_errors=0,layout=dict(blocked=0),
            by_mode=dict(mode_multi_normal=dict(wins=14,games=16),mode_multi_hard=dict(wins=2,games=16))),rooms)
        self.assertIn('VAL u006',vline);self.assertIn('normal:14/16 hard:2/16',vline);self.assertIn('L5=50.0% L6=25.0%',vline)

    def test_hard_win_policy_weight_upweights_policy_only(self):
        cfg=json.loads((ROOT/'config/ppo-coop-seat-bc10-stage2-local-reward.json').read_text(encoding='utf-8'))
        cfg.update(hard_win_policy_weight=4.0,hard_boss_policy_weight=1.5)
        validate_config(cfg)
        with self.assertRaises(ValueError):
            validate_config(dict(cfg,hard_win_policy_weight=0.5))
        def make_ep():
            return [dict(kind='economy',phase='PREP',seat=0,progress=13,timeouts=0,repeat_states=0,
                timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],
                team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],done=True,value=0.,a_type=0,old_log_prob=0.)]
        ep_hw,ep_hb,ep_hl,ep_nw=make_ep(),make_ep(),make_ep(),make_ep()
        res=[
            dict(mode='mode_multi_hard',rounds_passed=14,timeouts=0,repeat_states=0,timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],boss_damage_ratio=1.0,victory=True,hidden_cleared=False),
            dict(mode='mode_multi_hard',rounds_passed=13,timeouts=0,repeat_states=0,timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],boss_damage_ratio=0.6,victory=False,hidden_cleared=False),
            dict(mode='mode_multi_hard',rounds_passed=10,timeouts=0,repeat_states=0,timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],boss_damage_ratio=0.0,victory=False,hidden_cleared=False),
            dict(mode='mode_multi_normal',rounds_passed=14,timeouts=0,repeat_states=0,timeouts_by_seat=[0,0,0,0],repeat_states_by_seat=[0,0,0,0],team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.],boss_damage_ratio=1.0,victory=True,hidden_cleared=False),
        ]
        repo.reweight_rooms([ep_hw,ep_hb,ep_hl,ep_nw],res,cfg)
        self.assertEqual(ep_hw[0]['policy_weight'],4.0)
        self.assertEqual(ep_hb[0]['policy_weight'],1.5)
        self.assertEqual(ep_hl[0]['policy_weight'],1.0)
        self.assertEqual(ep_nw[0]['policy_weight'],1.0)
        lp=torch.tensor([0.1],requires_grad=True)
        v=torch.tensor([0.5],requires_grad=True)
        out=dict(log_prob=lp,value=v,entropy=torch.tensor([0.0]),full_entropy=torch.tensor([0.0]))
        base_cfg=dict(cfg,critic_only=False,reference_coefficient=0.0,value_coefficient=0.5,entropy_coefficient=0.0,strategic_entropy_coefficient=0.0)
        loss1,info1=repo.objective(out,[ep_nw[0]],torch.tensor([1.0]),torch.tensor([0.0]),base_cfg,None,1,0)
        loss4,info4=repo.objective(out,[ep_hw[0]],torch.tensor([1.0]),torch.tensor([0.0]),base_cfg,None,1,0)
        self.assertAlmostEqual(float(info4['policy'].item()),4.0*float(info1['policy'].item()),places=6)
        self.assertAlmostEqual(float(info4['value'].item()),float(info1['value'].item()),places=6)


class RepositoryLearningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):legacy.LearningChecks.setUpClass()

    def fixture(self):
        fixture=legacy.LearningChecks();fixture.setUp();rows,_=fixture.records()
        for i,row in enumerate(rows):row.update(reward=float(i==1),done=i==1,round_end=False,phase='CHOICE' if i==0 else 'PREP')
        cfg=json.loads((ROOT/'config/ppo-repository-normal.json').read_text())
        cfg.update(model=fixture.cfg['model'],bf16=False,minibatch=4,microbatch=2,epochs=2,target_kl=100.)
        return fixture,rows,cfg

    def test_warmup_freezes_actor_and_joint_phase_resets_optimizer(self):
        f,rows,cfg=self.fixture();opt,groups=make_optimizer(f.model,cfg)
        before={n:p.detach().clone() for n,p in f.model.named_parameters()}
        current=repo.configure_update(f.model,opt,cfg,1)
        stats=repo.update(f.model,opt,groups,[rows],current,'cpu')
        self.assertEqual(stats['stage'],'critic');self.assertGreater(stats['grad_critic'],0)
        self.assertEqual(stats['grad_actor'],0);self.assertEqual(stats['data_passes'],2)
        for n,p in f.model.named_parameters():
            if not n.startswith(('critic_head.','critic_encoder.','critic_own_proj.','critic_team_proj.')):self.assertTrue(torch.equal(p,before[n]),n)
        self.assertTrue(opt.state)
        current=repo.configure_update(f.model,opt,cfg,6)
        self.assertFalse(opt.state)
        self.assertTrue(all(p.requires_grad for p in groups['actor']))
        self.assertTrue(all(not p.requires_grad for n,p in f.model.named_parameters() if n.startswith('value_head.')))

    def test_full_update_consumes_epoch_and_reference_stays_unchanged(self):
        f,rows,cfg=self.fixture();reference=deepcopy(f.model).requires_grad_(False)
        before={n:p.detach().clone() for n,p in reference.named_parameters()}
        opt,groups=make_optimizer(f.model,cfg);current=repo.configure_update(f.model,opt,cfg,6)
        current['target_kl']=1e-9
        for row in rows:row['old_log_prob']=float(row['old_log_prob'])+1.
        stats=repo.update(f.model,opt,groups,[deepcopy(rows) for _ in range(3)],current,'cpu',reference)
        self.assertEqual(stats['samples_processed'],6);self.assertEqual(stats['optimizer_steps'],2)
        self.assertTrue(stats['early_stop']);self.assertEqual(stats['data_passes'],1)
        for key in ('actor','adapter','layout','critic'):self.assertGreater(stats['grad_'+key],0)
        for n,p in reference.named_parameters():self.assertTrue(torch.equal(p,before[n]),n)

    def test_greedy_layout_is_rng_independent(self):
        import numpy as np
        f,_,_=self.fixture();c,x,v,_=legacy.encode(f.fixture['layout'],f.catalog,True)
        def act(seed):return f.model.act_layout(c[None],x[None],v[None],[f.fixture['layout']['layout_spec']],
            [np.random.default_rng(seed)],temperature=0,device='cpu')['plans']
        self.assertEqual(act(1),act(99))

    def test_driver_resume_at_warmup_boundary_preserves_reference_and_selection(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from contextlib import nullcontext
        from layout_rl.experiment import train,digest
        from layout_rl.checkpoint import save,load
        f,rows,cfg=self.fixture()
        cfg.update(initialization='random_all',workers=1,min_batch=1,updates=5,eval_every=20,
            episodes_per_update=1,eval_episodes_per_mode=1,eval_modes=['mode_multi_normal'],epochs=1)
        for i,row in enumerate(rows):row.update(progress=i,timeouts=0,repeat_states=0,team_lp_loss_fraction=0.)
        class StubPool:
            def __init__(self,*a,**kw):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def collect(self,model,cases,**kw):
                results=[dict(mode=c['mode'],victory=True,hidden_reached=False,hidden_cleared=False,
                    rounds_passed=2,timeouts=0,repeat_states=0,team_lp_loss_fraction=0.) for c in cases]
                return ([deepcopy(rows)] if kw['training'] else []),results,dict(win_rate=1.,avg_rounds=2.,episodes=len(results))
        with tempfile.TemporaryDirectory(dir=ROOT/'reports') as temp:
            directory=Path(temp);ref=directory/'reference.pt';start=directory/'start.pt';run=directory/'run'
            opt,_=make_optimizer(f.model,cfg);save(ref,f.model,opt,cfg,0,None)
            cfg.update(reference_checkpoint=str(ref),reference_sha256=digest(ref));save(start,f.model,opt,cfg,0,None)
            with patch('layout_rl.gpu_pool.AsyncGPUPool',StubPool),patch('layout_rl.experiment.Resources',lambda _:nullcontext()),patch('layout_rl.experiment.emit'):
                train(cfg,run,start,'cpu')
                _,_,_,p=load(run/'last.pt',f.catalog,'cpu')
                self.assertEqual(p['extra']['update'],5);self.assertEqual(p['extra']['best_score'],(1.,0.,2.))
                train(dict(cfg,updates=6),run,run/'last.pt','cpu',resume=True)
                _,optimizer,_,p=load(run/'last.pt',f.catalog,'cpu')
                self.assertEqual(p['extra']['update'],6)
                self.assertTrue(all(int(s['step'])==1 for s in optimizer.state.values()))
                self.assertEqual(p['provenance']['frozen_bc_reference']['sha256'],digest(ref))
                self.assertEqual(json.loads((run/'status.json').read_text())['phase'],'completed_paused')


    def test_per_operator_layout_ppo_clips_independently(self):
        import numpy as np
        f,rows,cfg=self.fixture()
        lay_row=rows[1]
        self.assertIn('old_step_log_probs',lay_row['layout'])
        self.assertAlmostEqual(float(lay_row['layout']['old_step_log_probs'].sum()),float(lay_row['old_log_prob']),places=5)
        base_op=dict(f.fixture['layout']['layout_spec']['operators'][0]);spec={'playerId':'p0','round':1,'basedOn':0,'deployCap':2,'maxStash':10,'operators':[dict(base_op,uid='u0'),dict(base_op,uid='u1')],'summons':[]}
        c=lay_row['cat_ids'][None];x=lay_row['cont_feats'][None];v=lay_row['valid_mask'][None]
        cpu_out=f.model.act_layout(c,x,v,[spec],[np.random.default_rng(3)],temperature=1.,device='cpu')
        self.assertEqual(len(cpu_out['records'][0]['old_step_log_probs']),2)
        self.assertAlmostEqual(float(cpu_out['records'][0]['old_step_log_probs'].sum()),float(cpu_out['log_prob'][0]),places=5)
        if torch.cuda.is_available():
            m_gpu=deepcopy(f.model).cuda()
            gpu_out=m_gpu.act_layout(c.cuda(),x.cuda(),v.cuda(),[spec],[np.random.default_rng(3)],temperature=1.,device='cuda',decode_on_cpu=False)
            self.assertAlmostEqual(float(gpu_out['records'][0]['old_step_log_probs'].sum()),float(gpu_out['log_prob'][0]),places=5)
        step_lp=torch.tensor([[0.5],[0.05]],requires_grad=True)
        out=dict(log_prob=step_lp.sum().unsqueeze(0),entropy=torch.tensor([0.5]),full_entropy=torch.tensor([0.5]),value=torch.tensor([0.0]),
            layout_steps=dict(indices=torch.tensor([0]),step_log_probs=step_lp,old_step_log_probs=torch.tensor([[0.0],[0.0]]),
                active=torch.tensor([[True],[True]]),lengths=torch.tensor([2]),has_old=True))
        synth=[dict(kind='economy',phase='PREP',a_type=0,old_log_prob=0.0)]
        adv=torch.tensor([1.0]);ret=torch.tensor([0.0])
        base_cfg=dict(cfg,critic_only=False,reference_coefficient=0.0,value_coefficient=0.0,entropy_coefficient=0.0,strategic_entropy_coefficient=0.0,clip_epsilon=0.2)
        validate_config(dict(cfg,layout_ppo_mode='per_operator'))
        loss_per,info_per=repo.objective(out,synth,adv,ret,dict(base_cfg,layout_ppo_mode='per_operator'),None,1,0)
        self.assertAlmostEqual(float(info_per['clip_fraction'].item()),0.5,places=5)
        self.assertAlmostEqual(float(info_per['kl'].item()),0.5*(0.5**2+0.05**2)/2,places=6)
        loss_per.backward()
        self.assertAlmostEqual(float(step_lp.grad[0,0].item()),0.0,places=6)
        self.assertLess(float(step_lp.grad[1,0].item()),-1.0/2*0.9)
        validate_config(dict(cfg,layout_ppo_mode='per_operator',layout_policy_weight=3.0))
        step_lp3=torch.tensor([[0.5],[0.05]],requires_grad=True)
        out3=dict(out,log_prob=step_lp3.sum().unsqueeze(0),layout_steps=dict(out['layout_steps'],step_log_probs=step_lp3))
        loss_w,info_w=repo.objective(out3,synth,adv,ret,dict(base_cfg,layout_ppo_mode='per_operator',layout_policy_weight=3.0),None,1,0)
        self.assertAlmostEqual(float(info_w['clip_fraction'].item()),float(info_per['clip_fraction'].item()),places=6)
        self.assertAlmostEqual(float(info_w['kl'].item()),float(info_per['kl'].item()),places=6)

    def test_per_mode_advantages_asymmetric_huber_and_opening_entropy(self):
        # 1. Mode-stratified advantage normalization isolates Hard variance from Normal variance
        def make_ep(mode,rewards):
            return [dict(kind='economy',mode=mode,phase='PREP',a_type=0,done=i==len(rewards)-1,
                value=0.,reward=r,round_end=True) for i,r in enumerate(rewards)]
        eps=[make_ep('mode_multi_normal',[0.,3.0]),make_ep('mode_multi_normal',[0.,-3.0]),
             make_ep('mode_multi_hard',[0.,-1.40]),make_ep('mode_multi_hard',[0.,-1.44])]
        _,adv_global,_=repo.advantages(eps,dict(self.cfg,adv_norm_mode='global'))
        _,adv_strat,_=repo.advantages(eps,dict(self.cfg,adv_norm_mode='per_mode'))
        hard_std_global=float(adv_global[4:].std())
        hard_std_strat=float(adv_strat[4:].std())
        self.assertLess(hard_std_global,0.1)
        self.assertAlmostEqual(hard_std_strat,1.0,places=5)
        # 2. Asymmetric Huber reference anchor bounds gradient & relaxes positive-adv upgrades
        cfg_h=dict(self.cfg,critic_only=False,reference_coefficient=1.0,reference_anchor_mode='asymmetric_huber',
            value_coefficient=0.,entropy_coefficient=0.,strategic_entropy_coefficient=0.)
        rows=[dict(kind='economy',phase='PREP',a_type=0,old_log_prob=0.),
              dict(kind='economy',phase='PREP',a_type=16,old_log_prob=0.)]
        lp=torch.tensor([10.0,10.0],requires_grad=True)
        out=dict(log_prob=lp,value=torch.zeros(2),entropy=torch.zeros(2),full_entropy=torch.tensor([0.5,1.0]))
        _,info=repo.objective(out,rows,torch.tensor([1.0,-1.0]),torch.zeros(2),cfg_h,torch.zeros(2),2,0,opening_count=1)
        info['reference_penalty'].backward()
        self.assertAlmostEqual(float(lp.grad[0]),0.5*0.25,places=5)
        self.assertAlmostEqual(float(lp.grad[1]),0.5*1.0,places=5)
        # 3. Proportional layout LR & opening_entropy_coefficient microbatch invariance
        cfg_lr=dict(self.cfg,learning_rates=dict(actor=2e-5,adapter=2e-5,layout=6e-5,critic=8e-5),
            opening_entropy_coefficient=0.02,opening_entropy_coefficient_end=0.01)
        validate_config(cfg_lr)
        s6=repo.schedule(cfg_lr,6)
        self.assertAlmostEqual(s6['learning_rates']['layout'],6e-5)
        self.assertAlmostEqual(s6['opening_entropy_coefficient'],0.02)
        p=torch.tensor(0.2,requires_grad=True)
        def mkout(n):return dict(log_prob=p.expand(n),value=p.expand(n),entropy=(p*2).expand(n),full_entropy=(p*3).expand(n))
        open_rows=[dict(kind='economy',phase='PREP',a_type=16 if i==1 else 0,old_log_prob=0.) for i in range(4)]
        cfg_oe=dict(cfg_lr,critic_only=False,reference_coefficient=0.,value_coefficient=0.,entropy_coefficient=0.,strategic_entropy_coefficient=0.)
        whole,_=repo.objective(mkout(4),open_rows,torch.ones(4),torch.zeros(4),cfg_oe,None,4,0,opening_count=1)
        g_whole=torch.autograd.grad(whole,p)[0]
        parts=[repo.objective(mkout(2),open_rows[s:s+2],torch.ones(2),torch.zeros(2),cfg_oe,None,4,0,opening_count=1)[0]*0.5 for s in (0,2)]
        g_micro=torch.autograd.grad(sum(parts),p)[0]
        torch.testing.assert_close(g_micro,g_whole,rtol=1e-6,atol=1e-7)
        loss_w.backward()
        self.assertAlmostEqual(float(step_lp3.grad[0,0].item()),0.0,places=6)
        self.assertAlmostEqual(float(step_lp3.grad[1,0].item()),3.0*float(step_lp.grad[1,0].item()),places=5)
        step_lp2=torch.tensor([[0.5],[0.05]],requires_grad=True)
        out2=dict(out,log_prob=step_lp2.sum().unsqueeze(0),layout_steps=dict(out['layout_steps'],step_log_probs=step_lp2))
        loss_seq,info_seq=repo.objective(out2,synth,adv,ret,base_cfg,None,1,0)
        self.assertAlmostEqual(float(info_seq['clip_fraction'].item()),1.0,places=5)
        loss_seq.backward()
        self.assertAlmostEqual(float(step_lp2.grad.abs().max().item()),0.0,places=6)

    def test_warm_restart_loads_all_weights_resets_update_and_optimizer_without_reference(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from contextlib import nullcontext
        from layout_rl.experiment import train
        from layout_rl.checkpoint import save,load
        f,rows,base_cfg=self.fixture()
        for i,row in enumerate(rows):
            row.update(seat=i%4,progress=i,timeouts=0,repeat_states=0,team_lp_loss_fraction=0.)
        stage1_cfg=dict(base_cfg,initialization='random_all',workers=1,min_batch=1,episodes_per_update=1,
            updates=300,schedule_total_updates=360,eval_modes=['mode_multi_normal'],eval_episodes_per_mode=1)
        opt,groups=make_optimizer(f.model,stage1_cfg)
        repo.update(f.model,opt,groups,[deepcopy(rows)],repo.configure_update(f.model,opt,stage1_cfg,6),'cpu',f.model)
        with torch.no_grad():
            f.model.critic_head[-1].weight.fill_(0.25)
            f.model.critic_head[-1].bias.fill_(0.5)
        expected_critic_w=f.model.critic_head[-1].weight.detach().clone()
        for state in opt.state.values():
            if 'step' in state:state['step']=torch.tensor(500.)
        stage2_cfg=dict(stage1_cfg,episodes_per_update=2,minibatch=4,microbatch=2,epochs=1,
            updates=2,schedule_total_updates=150,critic_warmup_updates=0,
            learning_rates=dict(actor=1.2e-5,adapter=1.2e-5,layout=1.2e-5,critic=4.8e-5),
            actor_lr_end=5e-6,critic_lr_min=2e-5,
            entropy_coefficient=0.0015,entropy_coefficient_end=0.001,
            strategic_entropy_multiplier=2.0,strategic_entropy_coefficient=0.0006,strategic_entropy_coefficient_end=0.0004,
            reference_coefficient=0.0,reference_checkpoint='does/not/exist.pt',reference_sha256='0'*64,
            train_modes=['mode_multi_normal','mode_multi_hard'],train_probabilities=[0.8,0.2],
            eval_modes=['mode_multi_normal'],eval_episodes_per_mode=1,eval_every=20,eval_initial=False,
            early_eval_updates=[],early_monitor_updates=0,credit_assignment='seat_shared_room_reward_v1',
            local_penalty_divisor=4,minimum_available_ram_gib=0.1)
        validate_config(stage2_cfg)
        seen_initial_critic=[]
        class StubPool:
            def __init__(self,*a,**kw):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def collect(self,model,cases,**kw):
                if kw.get('training') and kw.get('version')==1:
                    seen_initial_critic.append(model.critic_head[-1].weight.detach().clone().cpu())
                results=[dict(mode=c['mode'],victory=True,hidden_reached=False,hidden_cleared=False,
                    rounds_passed=2,timeouts=0,repeat_states=0,team_lp_loss_fraction=0.,forced=[0]*4,rejected=0) for c in cases]
                return ([deepcopy(rows) for _ in cases] if kw['training'] else []),results,dict(win_rate=1.,avg_rounds=2.,episodes=len(results))
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);ckpt=directory/'update_0300.pt';run=directory/'stage2_run'
            save(ckpt,f.model,opt,stage1_cfg,300,(0.86,0.1,13.0))
            with self.assertRaisesRegex(ValueError,'zero_output_after_bc'):
                train(dict(stage2_cfg,critic_initialization='zero_output_after_bc'),directory/'bad_run',ckpt,'cpu',warm_restart=True)
            with patch('layout_rl.gpu_pool.AsyncGPUPool',StubPool),patch('layout_rl.experiment.Resources',lambda _:nullcontext()),patch('layout_rl.experiment.emit'):
                train(stage2_cfg,run,ckpt,'cpu',warm_restart=True)
            self.assertEqual(len(seen_initial_critic),1)
            torch.testing.assert_close(seen_initial_critic[0],expected_critic_w.cpu())
            _,restarted_opt,_,payload=load(run/'last.pt',f.catalog,'cpu')
            self.assertEqual(payload['extra']['update'],2)
            self.assertTrue(all(int(s['step'])<=2 for s in restarted_opt.state.values() if 'step' in s))
            updates=[json.loads(line) for line in (run/'updates.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([u['update'] for u in updates],[1,2])
            self.assertAlmostEqual(updates[0]['effective_learning_rates']['actor'],1.2e-5)
            self.assertAlmostEqual(updates[0]['effective_learning_rates']['critic'],4.8e-5)
            self.assertEqual(updates[0]['effective_reference_coefficient'],0.0)
            self.assertEqual(set(updates[0]['rollout']['by_mode']),{'mode_multi_normal','mode_multi_hard'})
            cfg_meta=json.loads((run/'config.json').read_text(encoding='utf-8'))
            self.assertIsNone(cfg_meta['provenance']['frozen_bc_reference'])
            self.assertEqual(cfg_meta['provenance']['warm_restart_origin']['source_update'],300)

    def test_warm_restart_v2_runs_critic_warmup_then_full_update(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from contextlib import nullcontext
        from layout_rl.experiment import train
        from layout_rl.checkpoint import save,load
        f,rows,base_cfg=self.fixture()
        for i,row in enumerate(rows):
            row.update(seat=i%4,phase='PREP',progress=i,timeouts=0,timeouts_by_seat=[0,0,0,0],
                repeat_states=0,repeat_states_by_seat=[0,0,0,0],
                team_lp_loss_fraction=0.,seat_lp_loss_fractions=[0.,0.,0.,0.])
        stage1_cfg=dict(base_cfg,initialization='random_all',workers=1,min_batch=1,episodes_per_update=1,
            updates=300,schedule_total_updates=360,eval_modes=['mode_multi_normal'],eval_episodes_per_mode=1)
        opt,groups=make_optimizer(f.model,stage1_cfg)
        save_rows=deepcopy(rows)
        repo.update(f.model,opt,groups,[save_rows],repo.configure_update(f.model,opt,stage1_cfg,6),'cpu',f.model)
        stage2_v2_cfg=dict(stage1_cfg,episodes_per_update=2,minibatch=4,microbatch=2,epochs=1,
            updates=2,schedule_total_updates=150,critic_warmup_updates=1,critic_warmup_lr=1e-4,
            learning_rates=dict(actor=1.2e-5,adapter=1.2e-5,layout=1.2e-5,critic=4.8e-5),
            actor_lr_end=5e-6,critic_lr_min=2e-5,
            entropy_coefficient=0.0015,entropy_coefficient_end=0.001,
            strategic_entropy_multiplier=2.0,strategic_entropy_coefficient=0.0006,strategic_entropy_coefficient_end=0.0004,
            reference_coefficient=0.0,reference_checkpoint='does/not/exist.pt',reference_sha256='0'*64,
            train_modes=['mode_multi_normal','mode_multi_hard'],train_probabilities=[0.8,0.2],
            eval_modes=['mode_multi_normal'],eval_episodes_per_mode=1,eval_every=20,eval_initial=False,
            early_eval_updates=[],early_monitor_updates=2,
            credit_assignment='seat_local_plus_team_reward_v2',local_penalty_divisor=1,own_lp_weight=0.5,
            minimum_available_ram_gib=0.1)
        validate_config(stage2_v2_cfg)
        class StubPool:
            def __init__(self,*a,**kw):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def collect(self,model,cases,**kw):
                results=[dict(mode=c['mode'],victory=True,hidden_reached=False,hidden_cleared=False,
                    rounds_passed=2,timeouts=0,timeouts_by_seat=[0]*4,
                    repeat_states=0,repeat_states_by_seat=[0]*4,
                    team_lp_loss_fraction=0.125,seat_lp_loss_fractions=[0.5,0.,0.,0.],
                    forced=[0]*4,rejected=0) for c in cases]
                return ([deepcopy(rows) for _ in cases] if kw['training'] else []),results,dict(win_rate=1.,avg_rounds=2.,episodes=len(results))
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);ckpt=directory/'update_0300.pt';run=directory/'stage2_v2_run'
            save(ckpt,f.model,opt,stage1_cfg,300,(0.86,0.1,13.0))
            with patch('layout_rl.gpu_pool.AsyncGPUPool',StubPool),patch('layout_rl.experiment.Resources',lambda _:nullcontext()),patch('layout_rl.experiment.emit'):
                train(stage2_v2_cfg,run,ckpt,'cpu',warm_restart=True)
            updates=[json.loads(line) for line in (run/'updates.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual([u['stage'] for u in updates],['critic','full'])
            self.assertEqual(updates[0]['grad_actor'],0.0)
            self.assertGreater(updates[1]['grad_actor'],0.0)
            self.assertEqual(updates[0]['credit_assignment'],'seat_local_plus_team_reward_v2')
            self.assertEqual(updates[0]['effective_train_probabilities'],[0.8,0.2])
            self.assertAlmostEqual(updates[0]['rollout']['diagnostics']['mean_seat_lp_loss_gap'],0.5)
            _,restarted_opt,_,payload=load(run/'last.pt',f.catalog,'cpu')
            self.assertEqual(payload['extra']['update'],2)
            self.assertTrue(all(int(s['step'])<=1 for s in restarted_opt.state.values() if 'step' in s))

if __name__=='__main__':unittest.main()
