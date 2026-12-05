import json,tempfile,unittest
from pathlib import Path
from layout_rl.plateau import plateau_status

class PlateauChecks(unittest.TestCase):
    cfg=dict(run_until_plateau=True,plateau_patience=10,plateau_start_update=20,plateau_baseline_score=5/48,eval_every=5,
        eval_episodes_per_mode=16,eval_modes=['normal','hard','abyss'])
    def write(self,folder,number,wins):
        (Path(folder)/f'validation_{number:04d}.json').write_text(json.dumps(dict(episodes=48,win_rate=wins/48,sim_errors=0,
            by_mode={k:{} for k in self.cfg['eval_modes']})))
    def test_ten_completed_evaluations_stop_and_partial_files_do_not_count(self):
        with tempfile.TemporaryDirectory() as f:
            for number in range(20,65,5):self.write(f,number,5)
            self.write(f,13,0);self.write(f,15,0);self.write(f,22,0)
            (Path(f)/'validation_0065.tmp').write_text('incomplete')
            s=plateau_status(f,self.cfg);self.assertFalse(s['stop']);self.assertEqual(s['consecutive_non_improving'],9)
            self.write(f,65,5);self.assertTrue(plateau_status(f,self.cfg)['stop'])
            self.assertEqual(plateau_status(f,self.cfg),plateau_status(f,self.cfg))
    def test_improvement_resets_patience_and_ties_do_not(self):
        with tempfile.TemporaryDirectory() as f:
            for number in range(20,65,5):self.write(f,number,5)
            self.write(f,65,6);s=plateau_status(f,self.cfg)
            self.assertFalse(s['stop']);self.assertEqual(s['consecutive_non_improving'],0);self.assertEqual(s['last_improvement_update'],65)
            self.write(f,70,6);self.assertEqual(plateau_status(f,self.cfg)['consecutive_non_improving'],1)
    def test_bad_evaluation_is_not_silently_counted(self):
        with tempfile.TemporaryDirectory() as f:
            self.write(f,20,float('nan'))
            with self.assertRaises(ValueError):plateau_status(f,self.cfg)

    def test_driver_continues_past_numeric_limit_and_closes_at_plateau(self):
        from unittest.mock import patch
        from contextlib import nullcontext
        import test_learning as legacy
        from layout_rl.experiment import train
        from layout_rl.checkpoint import save
        from layout_rl.ppo import make_optimizer
        legacy.LearningChecks.setUpClass();f=legacy.LearningChecks();f.setUp()
        cfg=dict(f.cfg,updates=1,eval_every=1,eval_episodes_per_mode=1,eval_modes=['mode_multi_normal'],workers=1,min_batch=1,
            episodes_per_update=1,run_until_plateau=True,plateau_patience=3,plateau_start_update=1,plateau_baseline_score=0.)
        opt,_=make_optimizer(f.model,cfg)
        class Pool:
            def __init__(self,*a,**kw):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def collect(self,model,cases,**kw):
                games=[dict(mode=c['mode'],victory=False,hidden_reached=False,hidden_cleared=False) for c in cases]
                return [],games,dict(win_rate=0.,episodes=len(games))
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);checkpoint=folder/'start.pt';out=folder/'run'
            save(checkpoint,f.model,opt,cfg,0,0.)
            with patch('layout_rl.experiment.LayoutPool',Pool),patch('layout_rl.experiment.Resources',lambda _:nullcontext()),patch('layout_rl.experiment.emit'),patch('layout_rl.experiment.update',return_value={}):
                train(cfg,out,checkpoint,'cpu')
            state=json.loads((out/'status.json').read_text())
            self.assertEqual(state['phase'],'completed_plateau');self.assertEqual(state['update'],3)

if __name__=='__main__':unittest.main()
