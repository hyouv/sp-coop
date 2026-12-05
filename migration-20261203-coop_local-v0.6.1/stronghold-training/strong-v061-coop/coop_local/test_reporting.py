"""Guard validation selection against partially completed and duplicate runs."""
import json
from pathlib import Path
import tempfile
import unittest

from .report import evaluation_rows,summarize


class Reporting(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)

    def tearDown(self):self.temp.cleanup()

    def rows(self,directory,items):
        directory.mkdir(exist_ok=True)
        (directory/'results.jsonl').write_text('\n'.join(json.dumps(r) for r in items),encoding='utf-8')

    def test_unfinished_latest_validation_is_not_reported_as_final(self):
        self.rows(self.root,[{'mode':'mode_multi_hard','seed':1,'update':4},
                             {'mode':'mode_multi_hard','seed':1,'update':8}])
        (self.root/'validation_0004.json').write_text(json.dumps({'episodes':1}))
        rows,update=evaluation_rows(self.root)
        self.assertEqual(update,4)
        self.assertEqual([r['update'] for r in rows],[4])
        with self.assertRaises(ValueError):evaluation_rows(self.root,8)

    def test_duplicate_seed_does_not_count_as_independent_game(self):
        row={'mode':'mode_multi_hard','seed':1}
        self.rows(self.root,[row,row])
        (self.root/'summary.json').write_text(json.dumps({'episodes':2}))
        with self.assertRaisesRegex(ValueError,'Duplicate'):evaluation_rows(self.root)

    def test_pairing_uses_requested_completed_baseline_checkpoint(self):
        base=self.root/'base';run=self.root/'run'
        row={'mode':'mode_multi_hard','seed':1,'boss':'boss_1','forced':[0]*4,
             'hidden_cleared':False,'rejected':0,'rounds_passed':14,'victory':True}
        self.rows(run,[dict(row,update=4)])
        self.rows(base,[dict(row,update=4,victory=False,rounds_passed=13),dict(row,update=8)])
        (run/'validation_0004.json').write_text(json.dumps({'episodes':1}))
        for update in (4,8):(base/f'validation_{update:04d}.json').write_text(json.dumps({'episodes':1}))
        report=summarize(run,base,4,4)
        self.assertEqual(report['modes']['mode_multi_hard']['paired']['gains'],1)
        self.assertEqual(summarize(run,base)['modes']['mode_multi_hard']['paired']['gains'],0)

    def test_main_success_and_full_clear_are_separate_outcomes(self):
        run=self.root/'run';base=self.root/'base'
        common={'mode':'mode_multi_hard','boss':'boss_1','forced':[0]*4,'rejected':0,
                'hidden_cleared':False,'hidden_reached':False,'victory':False}
        rows=[dict(common,seed=1,rounds_passed=8),
              dict(common,seed=2,rounds_passed=13),
              dict(common,seed=3,rounds_passed=14,victory=True),
              dict(common,seed=4,rounds_passed=14,victory=True,hidden_reached=True),
              dict(common,seed=5,rounds_passed=15,victory=True,hidden_reached=True,hidden_cleared=True)]
        self.rows(run,rows)
        self.rows(base,[dict(r,hidden_cleared=False) for r in rows])
        for directory in (run,base):(directory/'summary.json').write_text(json.dumps({'episodes':5}))
        r=summarize(run,base)['modes']['mode_multi_hard']
        self.assertEqual(r['wins'],3)
        self.assertEqual(r['full_clear_rate'],.2)
        self.assertEqual(r['hidden_reached'],2)
        self.assertEqual(r['hidden_entry_rate_given_main_clear'],2/3)
        self.assertEqual(r['outcomes'],dict(ordinary_loss=1,main_boss_loss=1,main_clear_no_hidden=1,
                                           hidden_loss=1,full_clear=1,unknown_hidden_status=0))
        self.assertEqual(r['paired']['gains'],0)
        self.assertEqual(r['full_clear_paired']['gains'],1)


if __name__=='__main__':unittest.main(verbosity=2)
