"""Checks target information leakage, weight migration and PPO correctness."""
import os
import unittest
import numpy as np
import torch
from torch import nn
from stronghold_sim import RoomClient
from stronghold_rl.bc import load_checkpoint
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import encode_frame_into
from .bootstrap import CHECKPOINT,DATA,ADAPTER
from .team import load_team_checkpoint,encode_team_into
from .train import advantages
from .train import clip_gradients


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.backends.mha.set_fastpath_enabled(False)
        torch.manual_seed(42)
        os.environ['STRONG_TEAM_OBS']='1'
        cls.catalog=get_catalog(DATA)
        cls.base,_=load_checkpoint(CHECKPOINT,catalog=cls.catalog,device='cpu',dropout_override=0)
        cls.model,_=load_team_checkpoint(CHECKPOINT,cls.catalog,device='cpu')
        cls.base.eval();cls.model.eval()
        with RoomClient(worker_script=ADAPTER/'coop_worker.mjs') as room:
            frame=room.reset(81000001,'mode_multi_hard',0,compact=True)
            for _ in range(80):
                if frame['phase']=='PREP':break
                frame=room.step(frame['decision_id'],0,0)
            if frame['phase']!='PREP':raise AssertionError('Did not reach preparation')
            cat=np.empty((605,12),np.int32);cont=np.empty((605,28),np.float32);valid=np.empty(605,bool)
            dec=encode_frame_into(frame,cls.catalog,cat[:121],cont[:121],valid[:121],prep_steps=0)
            encode_team_into(frame,cls.catalog,cat[121:],cont[121:],valid[121:],[0]*4)
            cls.cat=torch.from_numpy(cat)[None];cls.cont=torch.from_numpy(cont)[None];cls.valid=torch.from_numpy(valid)[None]
            cls.spec=dec.mask_spec

    def setUp(self):
        self.model.zero_grad(set_to_none=True)
        self.model.eval()
        nn.init.zeros_(self.model.team_out.weight);nn.init.zeros_(self.model.team_out.bias)

    def test_zero_adapter_preserves_original_policy(self):
        with torch.no_grad():
            a=self.base.encode_tokens(self.cat[:,:121],self.cont[:,:121],self.valid[:,:121])
            b=self.model.encode_tokens(self.cat,self.cont,self.valid)
        torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_private_teammate_economy_cannot_reach_actor(self):
        nn.init.normal_(self.model.team_out.weight,std=.02)
        nn.init.normal_(self.model.critic_head[-1].weight,std=.02)
        changed=self.cont.clone()
        changed[:,121+121+4,:]+=5.
        changed[:,121+2*121+63:121+2*121+69,:]+=3.
        with torch.no_grad():
            a=self.model.encode_tokens(self.cat,self.cont,self.valid);va=self.model._team_value.clone()
            b=self.model.encode_tokens(self.cat,changed,self.valid);vb=self.model._team_value.clone()
        torch.testing.assert_close(a,b,rtol=0,atol=1e-6)
        self.assertGreater((va-vb).abs().max().item(),1e-5)

    def test_public_team_information_changes_actor(self):
        nn.init.normal_(self.model.team_out.weight,std=.02)
        changed=self.cont.clone();changed[:,121+121+1,2:4]+=1
        with torch.no_grad():
            a=self.model.encode_tokens(self.cat,self.cont,self.valid)
            b=self.model.encode_tokens(self.cat,changed,self.valid)
        self.assertGreater((a-b).abs().max().item(),1e-5)

    def test_critic_gradient_does_not_update_policy(self):
        self.model.configure_trainable('full')
        self.model.encode_tokens(self.cat,self.cont,self.valid)
        self.model._team_value.sum().backward()
        self.assertTrue(any(p.grad is not None for n,p in self.model.named_parameters() if n.startswith('critic_')))
        self.assertFalse(any(p.grad is not None for n,p in self.model.named_parameters() if not n.startswith('critic_')))

    def test_adapter_stage_preserves_actor_and_can_open_zero_residual(self):
        self.model.configure_trainable('adapter')
        original={n:p.detach().clone() for n,p in self.model.named_parameters()
                  if not n.startswith(('team_','critic_'))}
        opt=torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],lr=.01)
        h=self.model.encode_tokens(self.cat,self.cont,self.valid)
        # A nonconstant policy-side objective plus a separate value objective.
        (h[:,:,0].mean()+self.model._team_value.square().mean()).backward()
        self.assertGreater(self.model.team_out.weight.grad.abs().sum().item(),0)
        opt.step();opt.zero_grad(set_to_none=True)
        h=self.model.encode_tokens(self.cat,self.cont,self.valid)
        h[:,:,0].mean().backward()
        self.assertGreater(self.model.team_encoder.cont[0].weight.grad.abs().sum().item(),0)
        for n,p in self.model.named_parameters():
            if n in original:
                self.assertFalse(p.requires_grad)
                self.assertIsNone(p.grad)
                torch.testing.assert_close(p,original[n],rtol=0,atol=0)
        self.model.configure_trainable('full')

    def test_separate_clipping_prevents_large_critic_scaling_actor_gradient(self):
        a=nn.Parameter(torch.zeros(1));c=nn.Parameter(torch.zeros(1))
        a.grad=torch.tensor([.1]);c.grad=torch.tensor([100.])
        _,norms=clip_gradients({'actor':[a],'adapter':[],'critic':[c]},separate=True)
        torch.testing.assert_close(a.grad,torch.tensor([.1]))
        self.assertAlmostEqual(float(c.grad),.5,places=5)
        self.assertAlmostEqual(norms['actor'],.1,places=5)
        a.grad=torch.tensor([.1]);c.grad=torch.tensor([100.])
        clip_gradients({'actor':[a],'adapter':[],'critic':[c]},separate=False)
        self.assertLess(float(a.grad),.001)

    def test_sampled_joint_log_probability_recomputes(self):
        out=self.model.act_batch_tensors(self.cat,self.cont,self.valid,[self.spec],
            sample_uniforms=torch.tensor([[.15,.35,.55,.75]]),temperature=1.,device='cpu')
        batch={'cat_ids':self.cat,'cont_feats':self.cont,'valid_mask':self.valid}
        for k in ('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt'):batch[k]=out[k]
        for k in ('a_type','a_src','a_tgt','a_opt'):batch[k]=torch.tensor(out[k])
        with torch.no_grad():recomputed=self.model.evaluate_batch(batch)
        torch.testing.assert_close(recomputed['log_prob'],torch.tensor(out['log_prob']),atol=1e-5,rtol=1e-5)

    def test_room_reward_crosses_seat_boundaries_without_duplication(self):
        ep=[{'seat':i,'done':i==2,'reward':1.5 if i==2 else 0.,'discount':1.,'value':0.,'round_end':False,'a_type':1} for i in range(3)]
        _,adv,ret=advantages([ep])
        torch.testing.assert_close(ret,torch.full((3,),1.5))
        self.assertTrue(torch.isfinite(adv).all())
        self.assertEqual(sum(x['reward'] for x in ep),1.5)


if __name__=='__main__':unittest.main(verbosity=2)
