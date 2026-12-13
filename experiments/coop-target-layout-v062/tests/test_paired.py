import json
import unittest

from layout_rl.experiment import validate_config
from layout_rl.paired import attach_pairs, expert_cases, mix_advantage, pair_summary
from layout_rl.repository_ppo import advantages, schedule
from layout_rl.runtime import ROOT
from test_round_credit import step


def config():
    return json.loads((ROOT/'config/ppo-coop-v5-m0-ddp2-paired.json').read_text())


class PairTests(unittest.TestCase):
    def test_draft_and_no_second_warmup(self):
        cfg = config()
        validate_config(cfg)
        self.assertEqual(set(cfg['allowed_bands']),
                         {'band_weakness', 'band_bonus', 'band_ioleta', 'band_jesica'})
        self.assertFalse(schedule(cfg, 1)['critic_only'])
        for extra in (dict(allowed_bands=['band_bonus']*4), dict(paired_win_weight=1.01),
                      dict(critic_warmup_updates=20), dict(allowed_bands=['foo','bar','a','b'])):
            with self.assertRaises(ValueError):
                validate_config(dict(cfg, **extra))

    def test_out_of_order_replacement_and_missing_expert(self):
        rows = [dict(mode=m, seed=s, update=7, victory=w, split='train')
                for m,s,w in [('a',9,True),('b',9,False),('a',2147483650,True),('b',5,False)]]
        rows[2]['replaces_seed'] = 12
        cases = expert_cases(rows)
        self.assertEqual(cases[2], dict(mode='a',seed=2147483650,update=7,split='expert'))
        refs = [dict(cases[i], victory=i>0) for i in (2,1,0)]
        eps = [[{}] for _ in rows]
        attach_pairs(eps, rows, refs, 1)
        self.assertEqual([ep[0]['paired_win_delta'] for ep in eps], [1,-1,0,None])
        summary = pair_summary(rows)
        self.assertEqual([summary[k] for k in ('pairs','gains','losses','ties','missing')], [3,1,1,1,1])
        self.assertEqual(summary['by_mode']['b']['losses'], 1)
        for bad in (refs[:2], refs+[refs[0]], [dict(c,update=8) for c in refs]):
            with self.assertRaises(ValueError):
                attach_pairs(eps, rows, bad, 1)

    def test_only_actor_advantage_changes(self):
        cfg = config()
        self.assertEqual(mix_advantage([0.,1.],1,cfg), [1.5,2.])
        self.assertEqual(mix_advantage([0.,1.],-1,cfg), [-1.5,-1.])
        self.assertEqual(mix_advantage([0.,1.],0,cfg), [0.,.5])
        self.assertEqual(mix_advantage([0.,1.],None,cfg), [0.,1.])
        eps = []
        for delta in (1,-1,0):
            ep = [step(0, 13, private=-.2), step(1, 14, team=1.5)]
            ep[0]['paired_win_delta'] = delta
            ep[-1]['done'] = True
            eps.append(ep)
        flat, adv, ret = advantages(eps, cfg, distributed=False)
        targets = [(r['team_return'],r['personal_return']) for r in flat]
        self.assertGreater(adv[0], adv[4])
        self.assertGreater(adv[4], adv[2])
        self.assertGreater(adv[1], adv[3])
        del cfg['paired_win_weight']
        flat, _, original = advantages(eps, cfg, distributed=False)
        self.assertTrue(ret.equal(original))
        self.assertEqual(targets, [(r['team_return'],r['personal_return']) for r in flat])
