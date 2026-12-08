import copy
import json
import subprocess
import unittest
import numpy as np
import torch
from layout_rl.runtime import ROOT,DATA
from layout_rl.inventory_codec import encode_frame,_fill_features_numpy
from layout_rl.inventory_policy import extract_step_masks
from layout_rl.observation import encode_observation,pack_observations
from layout_rl.model import TargetPolicy,PolicyConfig
from layout_rl.ppo import evaluate_rows,MASK_KEYS,ACTION_KEYS
from stronghold_rl.catalog import get_catalog

class FullInventoryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
        audit_script=ROOT/'setup/audit_inventory.mjs'
        frames_path=ROOT/'reports/inventory-audit/codec-frames.json'
        if audit_script.exists():
            subprocess.run(['node',str(audit_script)],cwd=ROOT,check=True,capture_output=True)
        if not frames_path.exists():
            raise unittest.SkipTest('Requires setup/audit_inventory.mjs or pre-generated codec-frames.json')
        cls.frame=json.loads(frames_path.read_text(encoding='utf-8'))['full']
        cls.catalog=get_catalog(DATA)

    def test_all_40_overflow_instances_and_actions_are_encoded(self):
        f=self.frame;enc=encode_frame(f,self.catalog)
        self.assertEqual(len(enc.cat_ids),161)
        cat=np.empty((161,12),np.int32);cont=np.empty((161,36),np.float32);valid=np.empty(161,bool)
        uidmap,_=_fill_features_numpy(f,self.catalog,cat,cont,valid,0)
        self.assertEqual(set(uidmap),{p['uid'] for k in ('hand','temp','board') for p in f['own'][k] if p})
        self.assertEqual(len(uidmap),55)
        for i,a in enumerate(f['actions']):
            if a['t'] not in ('g.sell','g.destroy'):continue
            self.assertEqual(enc.action_tree.decode(*enc.action_tree.key_to_tuple[i]),i)
            self.assertEqual(enc.action_tree.key_to_tuple[i][1],uidmap[a['uid']])

    def test_variable_length_has_no_fixed_overflow_slot_limit(self):
        f=copy.deepcopy(self.frame)
        prototype=next(p for p in f['own']['temp'][5:] if p)
        f['own']['temp']+= [dict(prototype,uid=10000+i) for i in range(200)]
        enc=encode_frame(f,self.catalog)
        self.assertEqual(len(enc.cat_ids),361)
        self.assertTrue(enc.valid_mask[121:].all())

    def test_overflow_pointer_probability_replay_and_batch_padding(self):
        f=copy.deepcopy(self.frame)
        p=next(p for p in reversed(f['own']['temp']) if p['kind']=='chess')
        f['actions']=[dict(t='g.sell',uid=p['uid'])]
        obs,dec=encode_observation(f,self.catalog,[0]*4)
        model=TargetPolicy(self.catalog,PolicyConfig(d_model=64,n_heads=4,n_layers=1,dim_ff=128,dropout=0));model.randomize_all();model.eval()
        c,x,v=pack_observations([obs])
        out=model.act_batch_tensors(c,x,v,[dec.mask_spec],device='cpu',sample_uniforms=torch.tensor([[.2,.3,.4,.5]]))
        self.assertGreaterEqual(out['a_src'][0],121)
        self.assertEqual(dec.decode(*(out[k][0] for k in ACTION_KEYS)),0)
        row=dict(kind='economy',**dict(zip(('cat_ids','cont_feats','valid_mask'),[a[0] for a in (c,x,v)])))
        row.update({k:out[k][0] for k in MASK_KEYS+ACTION_KEYS})
        replay=evaluate_rows(model,[row],'cpu')
        torch.testing.assert_close(replay['log_prob'],torch.tensor(out['log_prob']),atol=1e-5,rtol=1e-5)
        # A second view with 17 extra masked positions per seat must not change
        # the first row's semantic indices, value or chosen action probability.
        padded=[]
        for a in obs:
            shape=(5,len(a)//5,*a.shape[1:]);b=a.reshape(shape)
            padding=[(0,0),(0,17)]+[(0,0)]*(a.ndim-1)
            padded.append(np.pad(b,padding).reshape(5*(shape[1]+17),*a.shape[1:]))
        c2,x2,v2=pack_observations([obs,tuple(padded)])
        again=model.act_batch_tensors(c2,x2,v2,[dec.mask_spec]*2,device='cpu',sample_uniforms=torch.tensor([[.2,.3,.4,.5]]*2))
        torch.testing.assert_close(torch.tensor(again['value']),torch.tensor(out['value']*2),atol=1e-5,rtol=1e-5)
        self.assertEqual(again['a_src'],out['a_src']*2)


class CompactActionsAndTeamReuseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
        r=subprocess.run(['node',str(ROOT/'tests/model_fixture.mjs')],cwd=ROOT,check=True,capture_output=True,text=True,encoding='utf-8')
        cls.frame=json.loads(r.stdout)['economy']
        cls.catalog=get_catalog(DATA)

    def test_cactions_purchase_tracking_and_encode_team_reuse_parity(self):
        from layout_rl.inventory_team import encode_team_into
        from layout_rl.training_checks import CooperationTracker
        f=copy.deepcopy(self.frame)
        f['cactions']=[[0],[1,0]]
        f['own']['shop']['slots']=[{'id':'chess_char_1_19_a','kind':'chess','sold':False,'price':2}]
        tracker=CooperationTracker()
        self.assertEqual(tracker.purchase(f,1),'chess_char_1_19_a')
        self.assertIsNone(tracker.purchase(f,0))
        # Parity between own_encoded reuse vs full 4-seat _fill_features_numpy path on an unmutated engine frame
        f_clean=copy.deepcopy(self.frame)
        views=[f_clean['own']]+[p['own'] for p in f_clean['team']]
        n=121+max(max(0,len(v.get('temp') or [])-5) for v in views)
        cat0=np.zeros((5*n,12),np.int32);cont0=np.zeros((5*n,36),np.float32);valid0=np.zeros(5*n,bool)
        from layout_rl.inventory_codec import encode_frame_into
        encode_frame_into(f_clean,self.catalog,cat0[:n],cont0[:n],valid0[:n],prep_steps=0)
        encode_team_into(f_clean,self.catalog,cat0[n:],cont0[n:],valid0[n:],[0]*4,own_encoded=None)
        (cat1,cont1,valid1),_=encode_observation(f_clean,self.catalog,[0]*4)
        np.testing.assert_array_equal(cat1,cat0)
        np.testing.assert_array_equal(cont1,cont0)
        np.testing.assert_array_equal(valid1,valid0)

if __name__=='__main__':unittest.main()
