import copy
import gzip
import json
import unittest
import torch
from layout_rl.runtime import ROOT,DATA
from layout_rl.teacher_data import convert,target_record
from layout_rl.bc_train import bc_objective
from layout_rl.model import TargetPolicy,PolicyConfig
from layout_rl.ppo import evaluate_rows,make_optimizer
from stronghold_rl.catalog import get_catalog

class TeacherChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
        cls.path=ROOT/'datasets/bot600_full_inventory_20261203/raw/mode_multi_normal_420000010.jsonl.gz'
        if not cls.path.exists():raise unittest.SkipTest('Requires the captured equipment-replacement fixture room')
        cls.rows,cls.summary=convert(cls.path);cls.catalog=get_catalog(DATA)
        with gzip.open(cls.path,'rt',encoding='utf-8') as f:
            cls.example=next(r for r in (json.loads(x) for x in f) if r.get('kind')=='layout' and r['spec']['operators'])

    def test_same_original_bot_room_after_label_normalization(self):
        old=ROOT/'datasets/bot600_20261203/raw/mode_multi_normal_420000010.jsonl.gz'
        with gzip.open(old,'rt',encoding='utf-8') as f:
            for line in f:last=line
        previous=json.loads(last)
        for key in ('round','roundsPassed','victory','fields','recorded','hidden_reached','hidden_cleared'):
            self.assertEqual(previous[key],self.summary[key],key)
        self.assertFalse(self.summary['examples']['unsupported'])
        self.assertGreater(self.summary['examples']['canonical_equipment'],0)
        self.assertEqual(self.summary['examples']['economy'],previous['examples']['economy']+sum(previous['examples']['unsupported'].values()))

    def test_teacher_masks_roundtrip_and_reject_duplicate_identity(self):
        r=self.example;record=target_record(r['spec'],r['target'],self.catalog)
        self.assertTrue(record['masks'].gather(1,record['choices'][:,None]).all())
        target=copy.deepcopy(r['target']);target['operators'][0]['uid']=-100
        with self.assertRaises(ValueError):target_record(r['spec'],target,self.catalog)

    def test_bc_joint_layout_normalization_and_real_gradients(self):
        rows=[next(r for r in self.rows if r['kind']=='economy' and r['a_type']==1),
              next(r for r in self.rows if r['kind']=='layout' and len(r['layout']['choices']))]
        model=TargetPolicy(self.catalog,PolicyConfig(d_model=64,n_heads=4,n_layers=1,dim_ff=128,dropout=0));model.randomize_all()
        cfg=json.loads((ROOT/'config/bot600-ppo.json').read_text());opt,groups=make_optimizer(model,cfg)
        out=evaluate_rows(model,rows,'cpu');loss,parts=bc_objective(out,rows)
        torch.testing.assert_close(parts['layout_nll'],-out['log_prob'][1]/len(rows[1]['layout']['choices']))
        self.assertTrue(torch.isfinite(loss));loss.backward()
        for name,params in groups.items():
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in params if p.grad is not None),0,name)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in params if p.grad is not None),name)
        opt.step()

if __name__=='__main__':unittest.main()
