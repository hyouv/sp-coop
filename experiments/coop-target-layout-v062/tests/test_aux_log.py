import json
import os
from pathlib import Path
import tempfile
import unittest

from layout_rl import aux_log


CFG = dict(epochs=3, train_shards=40, rooms_per_shard=128, eval_interval=10, kl_limit=.02)
METRICS = dict(public=.6, central=.5, value_mse=2.1, actor_all_leak_brier=.15,
               critic_all_leak_brier=.13, kl_economy=.001, kl_layout=.0003)
STEP = dict(phase='trained', step=10, time=20, epoch=1, dev_rows=19951, dev=METRICS,
            train=dict(total=1.7), rows=19332, rooms_seen=1280, seconds=40, team_lr=8e-6)


class AuxLogTests(unittest.TestCase):
    def test_full_and_sampled_dev(self):
        full = aux_log.training(STEP,CFG)
        for field in ('010/120','全量 19,951','经济 KL 0.001000','1,280 局','1.7000'):
            self.assertIn(field,full)
        sample = aux_log.training(dict(STEP,step=11,dev_rows=2048),CFG)
        self.assertIn('抽样 2,048',sample)
        self.assertIn('续训',aux_log.training(dict(phase='start',resume=10),CFG))
        self.assertIn('异常',aux_log.training(dict(phase='error',message='boom'),None))

    def test_backfill_is_ordered_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            start = dict(phase='start',time=0,config=CFG,resume=0)
            (root/'events.jsonl').write_text('\n'.join(map(json.dumps,[start,STEP])))
            path = root/'eval_0000.json'
            path.write_text(json.dumps(dict(step=0,split='eval',wins=3,games=4,by_mode=dict(
                mode_multi_hard=dict(games=2,wins=2,reached_boss=2),
                mode_multi_abyss=dict(games=2,wins=1,reached_boss=2)))))
            os.utime(path,(10,10))
            aux_log.backfill(root)
            aux_log.append(root,'续训',30)
            with self.assertRaises(FileExistsError):
                aux_log.backfill(root)
            text = (root/'summary.log').read_text()
            self.assertTrue(text.startswith('[01-01 08:00:00]'))
            self.assertLess(text.index('综合 75.00%'),text.index('010/120'))
            self.assertTrue(text.endswith('续训\n'))

    def test_progress_is_throttled_and_resets_per_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for job in ('采集','实战'):
                report = aux_log.progress_reporter(root,job)
                for seconds in (20,40,60,80,100,120):
                    report(dict(seconds=seconds,finished=3,planned=128,actions_per_sec=300))
            self.assertEqual((root/'summary.log').read_text().count('3/128 局'),4)
