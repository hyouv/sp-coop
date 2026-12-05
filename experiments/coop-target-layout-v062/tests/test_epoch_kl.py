import json
import unittest
from copy import deepcopy
import torch
import test_learning as legacy
from layout_rl.ppo import EpochPolicyStats,make_optimizer,update,objective
from layout_rl.experiment import validate_config
from layout_rl.runtime import ROOT


class EpochKLChecks(unittest.TestCase):
    def test_infinite_old_probability_does_not_hide_behind_a_finite_zero_ratio(self):
        values=torch.zeros(2)
        out=dict(log_prob=values,value=values,entropy=values)
        with self.assertRaisesRegex(FloatingPointError,'Nonfinite PPO ratio'):
            objective(out,torch.full((2,),float('inf')),values,torch.ones(2),values,
                      dict(clip_epsilon=.2,value_coefficient=.5,entropy_coefficient=.005))

    def test_single_batch_spike_uses_sample_weighted_complete_epoch_mean(self):
        cfg=dict(target_kl=.02,target_kl_layout=.05,epochs=2)
        stats=EpochPolicyStats()
        stats.add(dict(economy=.12,layout=.20),dict(economy=1.,layout=1.),dict(economy=1,layout=1))
        stats.add(dict(economy=0.,layout=0.),dict(economy=0.,layout=0.),dict(economy=9,layout=9))
        record=stats.finish(1,cfg)
        self.assertAlmostEqual(record['kl']['economy'],.012)
        self.assertAlmostEqual(record['kl']['layout'],.020)
        self.assertAlmostEqual(record['clip_fraction']['layout'],.1)
        self.assertEqual(record['samples'],20)
        self.assertFalse(record['stop_before_next_epoch'])

    def test_rare_layout_is_not_diluted_by_economy_or_last_epoch_misreported(self):
        cfg=dict(target_kl=.02,target_kl_layout=.05,epochs=2)
        stats=EpochPolicyStats()
        stats.add(dict(economy=0.,layout=.12),dict(economy=0.,layout=1.),dict(economy=1000,layout=2))
        self.assertTrue(stats.finish(1,cfg)['stop_before_next_epoch'])
        last=stats.finish(2,cfg)
        self.assertTrue(last['threshold_exceeded'])
        self.assertFalse(last['stop_before_next_epoch'])

    def test_missing_branch_is_supported(self):
        stats=EpochPolicyStats();stats.add(dict(economy=.01),dict(economy=0.),dict(economy=4))
        record=stats.finish(1,dict(target_kl=.02,epochs=2))
        self.assertEqual(set(record['kl']),{'economy'})
        self.assertFalse(record['stop_before_next_epoch'])

    def test_explicit_configuration_and_doubled_complete_room_budget(self):
        cfg=json.loads((ROOT/'config/ppo-epoch-kl96.json').read_text())
        validate_config(cfg)
        self.assertEqual(cfg['episodes_per_update'],96)
        self.assertEqual(cfg['workers'],16)
        self.assertEqual(cfg['minibatch'],256)
        self.assertEqual(cfg['epochs'],2)
        self.assertEqual(cfg['kl_stop_mode'],'epoch')
        self.assertFalse(cfg.get('run_until_plateau',False))
        with self.assertRaisesRegex(ValueError,'complete-epoch'):
            validate_config(dict(cfg,kl_stop_mode='minibatch'))


class CompleteEpochLearningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):legacy.LearningChecks.setUpClass()

    def test_low_kl_consumes_every_row_once_per_epoch_on_both_paths(self):
        for prepared in (False,True):
            with self.subTest(prepared=prepared):
                fixture=legacy.LearningChecks();fixture.setUp();rows,_=fixture.records()
                for i,row in enumerate(rows):row.update(reward=1.5 if i else 0.,discount=1.,done=i==1,round_end=False)
                cfg=dict(fixture.cfg,epochs=2,minibatch=4,microbatch=4,prepared_ppo=prepared,target_kl=100.)
                opt,groups=make_optimizer(fixture.model,cfg)
                result=update(fixture.model,opt,groups,[deepcopy(rows) for _ in range(3)],cfg,'cpu')
                self.assertEqual(result['optimizer_steps'],4)
                self.assertEqual(result['samples_processed'],12)
                self.assertEqual(result['data_passes'],2.)
                self.assertFalse(result['early_stop'])
                self.assertIsNone(result['early_stop_trigger_kl'])
                self.assertEqual([x['samples'] for x in result['epoch_statistics']],[6,6])


if __name__=='__main__':unittest.main()
