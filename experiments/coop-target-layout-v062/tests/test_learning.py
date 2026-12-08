import json
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from layout_rl.runtime import ROOT,DATA
from layout_rl.model import TargetPolicy,PolicyConfig,can_match,can_deploy_at_least,choice_mask,STASH
from layout_rl.ppo import evaluate_rows,make_optimizer,objective,advantages,update
from layout_rl.checkpoint import save,load
from stronghold_rl.catalog import get_catalog
from layout_rl.inventory_codec import encode_frame_into
from layout_rl.inventory_team import encode_team_into

def encode(frame,catalog,layout=False):
    cat=np.empty((605,12),np.int32);cont=np.empty((605,28),np.float32);valid=np.empty(605,bool)
    dec=encode_frame_into(frame,catalog,cat[:121],cont[:121],valid[:121],prep_steps=0)
    encode_team_into(frame,catalog,cat[121:],cont[121:],valid[121:],[0]*4)
    if layout:
        for idx in (0,121,242,363,484):cont[idx,0]=1.
    return torch.from_numpy(cat),torch.from_numpy(cont),torch.from_numpy(valid),dec

class LearningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
        cls.catalog=get_catalog(DATA)
        r=subprocess.run(['node',str(ROOT/'tests/model_fixture.mjs')],capture_output=True,text=True,encoding='utf-8',check=True)
        cls.fixture=json.loads(r.stdout)
        cls.cfg=json.loads((ROOT/'config/train.json').read_text(encoding='utf-8'))
        cls.cfg['model']=dict(d_model=64,n_heads=4,n_layers=1,dim_ff=128,dropout=0.)
        cls.cfg['bf16']=False

    def setUp(self):
        torch.manual_seed(123)
        self.model=TargetPolicy(self.catalog,PolicyConfig.from_dict(self.cfg['model']))
        self.model.randomize_all();self.model.eval()

    def records(self):
        records=[]
        c,x,v,d=encode(self.fixture['economy'],self.catalog)
        with torch.no_grad():out=self.model.act_batch_tensors(c[None],x[None],v[None],[d.mask_spec],device='cpu',sample_uniforms=torch.tensor([[.2,.3,.4,.5]]))
        row=dict(kind='economy',cat_ids=c,cont_feats=x,valid_mask=v,old_log_prob=out['log_prob'][0],value=out['value'][0])
        for k in ('a_type','a_src','a_tgt','a_opt'):row[k]=int(out[k][0])
        for k in ('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt'):row[k]=out[k][0]
        records.append(row)
        c,x,v,_=encode(self.fixture['layout'],self.catalog,True)
        out=self.model.act_layout(c[None],x[None],v[None],[self.fixture['layout']['layout_spec']],[np.random.default_rng(1)],device='cpu')
        records.append(dict(kind='layout',cat_ids=c,cont_feats=x,valid_mask=v,old_log_prob=out['log_prob'][0],value=out['value'][0],layout=out['records'][0],a_type=-1))
        return records,out

    def test_exact_joint_probability_and_deterministic_rng(self):
        rows,out=self.records();evaluated=evaluate_rows(self.model,rows,'cpu')
        torch.testing.assert_close(evaluated['log_prob'],torch.tensor([r['old_log_prob'] for r in rows]),atol=3e-5,rtol=1e-5)
        torch.testing.assert_close(evaluated['value'],torch.tensor([r['value'] for r in rows]),atol=1e-6,rtol=1e-5)
        _,again=self.records();self.assertEqual(out['plans'],again['plans'])
        # Feed the sampled neural target back through the real original engine.
        r=subprocess.run(['node',str(ROOT/'tests/model_fixture.mjs'),'--execute'],input=json.dumps(out['plans'][0]),
            text=True,encoding='utf-8',capture_output=True,check=True)
        self.assertEqual(json.loads(r.stdout)['status'],'complete',r.stdout)

    def test_mixed_ppo_has_finite_nonzero_gradients_and_optimizer_state(self):
        rows,_=self.records();optimizer,groups=make_optimizer(self.model,self.cfg)
        self.model.train();out=evaluate_rows(self.model,rows,'cpu')
        old=torch.tensor([r['old_log_prob'] for r in rows]);value=torch.tensor([r['value'] for r in rows])
        loss,info=objective(out,old,value,torch.tensor([1.,-1.]),torch.tensor([.5,-.5]),self.cfg)
        loss.backward()
        for name,params in groups.items():
            grad=sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)
            self.assertGreater(grad,0,name)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in params if p.grad is not None),name)
        optimizer.step();self.assertTrue(optimizer.state)
        self.assertTrue(all(p.grad is None for n,p in self.model.named_parameters() if n.startswith('value_head.')))

    def test_checkpoint_schema_strict_load_optimizer_and_rng(self):
        rows,_=self.records();optimizer,_=make_optimizer(self.model,self.cfg)
        out=evaluate_rows(self.model,rows,'cpu');(out['value'].square().mean()+out['log_prob'].mean()).backward();optimizer.step()
        with tempfile.TemporaryDirectory(dir=ROOT/'reports') as directory:
            file=Path(directory)/'unit.pt';save(file,self.model,optimizer,self.cfg,1,.25)
            expected=torch.rand(4)
            other,opt,_,meta=load(file,self.catalog,'cpu',restore_rng=True)
            torch.testing.assert_close(torch.rand(4),expected,rtol=0,atol=0)
            self.assertEqual(meta['extra']['update'],1);self.assertEqual(len(opt.state),len(optimizer.state))
            for name,p in self.model.state_dict().items():torch.testing.assert_close(p,other.state_dict()[name],rtol=0,atol=0)
            torch.save({'state_dict':self.model.state_dict()},file)
            with self.assertRaises(ValueError):load(file,self.catalog,'cpu')

    def test_unique_assignment_lookahead(self):
        self.assertTrue(can_match([[1,1],[1,0]],set()))
        self.assertFalse(can_match([[1,0],[1,0]],set()))
        self.assertFalse(can_match([[1,0]],{0}))
        self.assertTrue(can_deploy_at_least([[1,0],[1,0]],set(),1))
        self.assertFalse(can_deploy_at_least([[1,0],[1,0]],set(),2))

    def test_choice_mask_enforces_deploy_cap_max_stash_and_stashed_summon(self):
        op0={'uid':1,'id':'a','source':12,'tiles':[1,1]+[0]*34}
        op1={'uid':2,'id':'a','source':48,'tiles':[1,0]+[0]*34}
        legal_tok=[0]*144*36
        legal_tok[1]=1  # tile 1 allowed if owner is at choice 0 (tile 0, RIGHT)
        spec={'deployCap':1,'maxStash':1,'operators':[op0,op1],
              'summons':[{'ownerUid':1,'id':'tok','count':1,'required':0,'ownerIndex':0,'legal':[legal_tok[i*36:(i+1)*36] for i in range(144)]}]}
        # op0 can either deploy to tile 0/1 OR stash (leaving op1 to deploy to tile 0).
        m0=choice_mask({'kind':0,'op':0},spec,set(),[])
        self.assertTrue(m0[0] and m0[4] and m0[STASH])
        # If op0 already deployed (cap=1), op1 can ONLY STASH.
        m1_after_deploy=choice_mask({'kind':0,'op':1},spec,{0},[0])
        self.assertFalse(m1_after_deploy[:STASH].any());self.assertTrue(m1_after_deploy[STASH])
        # If op0 stashed (maxStash=1), op1 CANNOT stash (must deploy to tile 0).
        m1_after_stash=choice_mask({'kind':0,'op':1},spec,set(),[STASH])
        self.assertTrue(m1_after_stash[0]);self.assertFalse(m1_after_stash[STASH])
        # Summon of stashed owner MUST only allow STASH; deployed owner allows tile 1 + STASH.
        ms_stashed=choice_mask({'kind':1,'group':spec['summons'][0]},spec,set(),[STASH,0])
        self.assertFalse(ms_stashed[:STASH].any());self.assertTrue(ms_stashed[STASH])
        ms_dep=choice_mask({'kind':1,'group':spec['summons'][0]},spec,{0},[0,STASH])
        self.assertTrue(ms_dep[4] and ms_dep[STASH])

    def test_choice_mask_fills_deploy_cap_when_legally_feasible(self):
        op0={'uid':1,'id':'a','source':12,'tiles':[1,1]+[0]*34}
        op1={'uid':2,'id':'a','source':48,'tiles':[1,1]+[0]*34}
        op2={'uid':3,'id':'a','source':49,'tiles':[1,1]+[0]*34}
        # total=2 <= deployCap=2 and both can deploy: STASH must be disallowed.
        spec_full={'deployCap':2,'maxStash':10,'operators':[op0,op1],'summons':[]}
        m0=choice_mask({'kind':0,'op':0},spec_full,set(),[])
        self.assertTrue(m0[0] and m0[4]);self.assertFalse(m0[STASH])
        # total=3 > deployCap=2: op0 may stash, but once stashed op1 & op2 must both deploy.
        spec_over={'deployCap':2,'maxStash':10,'operators':[op0,op1,op2],'summons':[]}
        m0_over=choice_mask({'kind':0,'op':0},spec_over,set(),[])
        self.assertTrue(m0_over[0] and m0_over[STASH])
        m1_after_stash=choice_mask({'kind':0,'op':1},spec_over,set(),[STASH])
        self.assertTrue(m1_after_stash[0]);self.assertFalse(m1_after_stash[STASH])
        # Contested tile (only tile 0 legal for both): max feasible is 1 < deployCap=2; graceful fallback without error.
        c0={'uid':1,'id':'a','source':12,'tiles':[1]+[0]*35}
        c1={'uid':2,'id':'a','source':48,'tiles':[1]+[0]*35}
        spec_tight={'deployCap':2,'maxStash':10,'operators':[c0,c1],'summons':[]}
        mt0=choice_mask({'kind':0,'op':0},spec_tight,set(),[])
        self.assertTrue(mt0[0] and mt0[STASH])
        mt1=choice_mask({'kind':0,'op':1},spec_tight,{0},[0])
        self.assertFalse(mt1[:STASH].any());self.assertTrue(mt1[STASH])

    def test_full_update_function_on_disposable_unit_model(self):
        rows,_=self.records();cfg=dict(self.cfg,minibatch=2,epochs=1)
        for i,row in enumerate(rows):row.update(reward=1.5 if i==1 else 0.,discount=1.,done=i==1,round_end=False)
        optimizer,groups=make_optimizer(self.model,cfg)
        summary=update(self.model,optimizer,groups,[rows],cfg,'cpu')
        self.assertEqual(summary['optimizer_steps'],1)
        self.assertEqual(summary['layout_actions'],1);self.assertEqual(summary['economy_actions'],1)
        self.assertGreater(summary['grad_layout'],0)

    def test_training_driver_and_pending_validation_resume_with_stub_rooms(self):
        from layout_rl.experiment import train
        rows,_=self.records()
        for i,row in enumerate(rows):row.update(reward=1.5 if i==1 else 0.,discount=1.,done=i==1,round_end=False)
        cfg=dict(self.cfg,minibatch=2,epochs=1,updates=1,eval_every=1,workers=1,min_batch=1,episodes_per_update=1,
                 eval_episodes_per_mode=1,eval_modes=['mode_multi_normal'])
        optimizer,_=make_optimizer(self.model,cfg)
        class StubPool:
            def __init__(self,*a,**kw):pass
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def collect(self,model,cases,**kw):
                r=[dict(mode=c['mode'],victory=True,hidden_reached=False,hidden_cleared=False) for c in cases]
                for x in r:kw['result_callback'](x)
                return ([deepcopy(rows)] if kw.get('training') else []),r,dict(win_rate=1.,episodes=len(r))
        with tempfile.TemporaryDirectory(dir=ROOT/'reports') as directory:
            directory=Path(directory);start=directory/'start.pt';out=directory/'run'
            save(start,self.model,optimizer,cfg,0,None)
            with patch('layout_rl.experiment.LayoutPool',StubPool),patch('layout_rl.experiment.Resources',lambda _:nullcontext()),patch('layout_rl.experiment.emit'):
                train(cfg,out,start,'cpu')
                model,opt,_,payload=load(out/'last.pt',self.catalog,'cpu')
                self.assertEqual(payload['extra']['update'],1)
                self.assertFalse(payload['extra']['evaluation_pending'])
                save(out/'last.pt',model,opt,cfg,1,1.,provenance=payload['provenance'],evaluation_pending=True)
                train(cfg,out,out/'last.pt','cpu',resume=True)
                _,_,_,again=load(out/'last.pt',self.catalog,'cpu')
                self.assertFalse(again['extra']['evaluation_pending'])
                self.assertEqual(again['extra']['update'],1)
                self.assertEqual(json.loads((out/'status.json').read_text())['phase'],'completed_paused')

    def test_empty_layout_has_zero_policy_probability(self):
        c,x,v,_=encode(self.fixture['layout'],self.catalog,True)
        spec=dict(self.fixture['layout']['layout_spec'],operators=[],summons=[])
        out=self.model.act_layout(c[None],x[None],v[None],[spec],[np.random.default_rng(9)],device='cpu')
        self.assertEqual(out['log_prob'],[0.]);self.assertEqual(out['plans'],[dict(operators=[],summons=[])])
        evaluated=self.model.evaluate_layout(c[None],x[None],v[None],out['records'])
        self.assertEqual(float(evaluated['log_prob'][0]),0.)

    def test_macro_steps_preserve_round_boundary_returns(self):
        def transition(kind,done,reward,discount=1.,round_end=False):
            return dict(kind=kind,a_type=-1 if kind=='layout' else 0,done=done,reward=reward,value=0.,discount=discount,round_end=round_end)
        episode=[transition('economy',False,0),transition('layout',False,.03,.97,True),transition('economy',True,1.5)]
        _,_,ret=advantages([episode]);torch.testing.assert_close(ret,torch.tensor([.03+.97*.95*1.5,.03+.97*.95*1.5,1.5]))

if __name__=='__main__':unittest.main()
