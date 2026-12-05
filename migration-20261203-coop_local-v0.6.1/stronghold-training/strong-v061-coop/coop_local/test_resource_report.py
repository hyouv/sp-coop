"""Check resumed worker-count segments and startup resource attribution."""
import json
from pathlib import Path
import tempfile
import unittest

from .resource_report import summarize


class ResourceSegments(unittest.TestCase):
    def test_resume_does_not_mix_worker_counts_or_inherit_previous_phase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'config_history.jsonl').write_text(json.dumps({'started_at':0,'workers':24,'pid':1})+'\n')
            (root/'config.json').write_text(json.dumps({'started_at':100,'workers':10,'pid':2}))
            events=[{'event':'collecting','update':8,'time':10},
                    {'event':'optimizing','update':8,'time':30},
                    {'event':'update','update':8,'time':40},
                    {'event':'collecting','update':9,'time':110}]
            samples=[{'time':20,'gpu_percent':50,'family_cpu_cores':10},
                     {'time':105,'gpu_percent':0,'family_cpu_cores':3},
                     {'time':120,'gpu_percent':30,'family_cpu_cores':6}]
            for name,rows in [('events.jsonl',events),('resources.jsonl',samples)]:
                (root/name).write_text('\n'.join(json.dumps(r) for r in rows))
            report=summarize(root)
            before,after=report['segments']
            self.assertEqual([before['workers'],after['workers']],[24,10])
            self.assertEqual(before['phases']['rollout']['gpu_percent']['median'],50)
            self.assertEqual(after['phases']['rollout']['gpu_percent']['median'],30)
            self.assertEqual(after['phases']['startup_or_unclassified']['samples'],1)
            self.assertNotIn('checkpoint',after['phases'])
            self.assertEqual(report['phases']['rollout']['gpu_percent']['median'],40)
            self.assertIn('mix',report['aggregate_note'])


if __name__=='__main__':unittest.main(verbosity=2)
