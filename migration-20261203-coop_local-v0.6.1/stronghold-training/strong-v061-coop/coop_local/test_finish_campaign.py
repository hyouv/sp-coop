"""Guard selection of inherited and newly improved checkpoints before holdout."""
import json
from pathlib import Path
import tempfile
import unittest

from .finish_campaign import resolve_evidence


class CandidateEvidence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.parent, self.extended = self.root/'parent', self.root/'extended'
        self.parent.mkdir(); self.extended.mkdir()
        self.write_validation(self.parent, 4, 25)
        (self.extended/'selection.json').write_text(json.dumps({
            'chosen':{'run':'parent', 'update':4}, 'used_holdout':False}))

    def tearDown(self):
        self.temp.cleanup()

    def write_validation(self, directory, update, wins):
        rows = [dict(mode=mode, seed=2200000+i, update=update, victory=False)
                for i in range(32) for mode in ('mode_multi_hard','mode_multi_abyss')]
        for row in rows[:wins]:
            row['victory'] = True
        with (directory/'results.jsonl').open('a') as f:
            f.write('\n'.join(json.dumps(r) for r in rows)+'\n')
        (directory/f'validation_{update:04d}.json').write_text(json.dumps({'episodes':64}))

    def test_retained_starting_best_uses_its_original_evidence(self):
        self.write_validation(self.extended, 8, 20)
        result = resolve_evidence(self.root, self.extended, {'update':4,'best_score':25/64})
        self.assertEqual(result['run'], str(self.parent))
        self.assertEqual(result['wins'],25)

    def test_improved_checkpoint_uses_current_run(self):
        self.write_validation(self.extended,8,29)
        result = resolve_evidence(self.root, self.extended, {'update':8,'best_score':29/64})
        self.assertEqual(result['run'],str(self.extended))
        self.assertEqual(result['wins'],29)

    def test_mismatched_checkpoint_score_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'score disagrees'):
            resolve_evidence(self.root,self.extended,{'update':4,'best_score':29/64})

    def test_mismatched_inherited_update_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'selection record'):
            resolve_evidence(self.root,self.extended,{'update':6,'best_score':25/64})


if __name__=='__main__':
    unittest.main(verbosity=2)
