import unittest
from copy import deepcopy
from unittest.mock import patch
import torch
from layout_rl.rollout_storage import RolloutArena,row_observation,pack_rollout_observation
from layout_rl.bc_batches import prepare_batch,evaluate_prepared,CudaBatchPrefetch
from layout_rl.ppo import make_optimizer
from layout_rl import repository_ppo as repo
import test_learning as legacy
import test_repository_ppo as repository

class PerformanceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):legacy.LearningChecks.setUpClass()

    def test_arena_owns_exact_variable_inventory_after_source_reuse(self):
        arena=RolloutArena(chunk_bytes=100000)
        rows=[];expected=[]
        for n in (605,665,1505,605):
            source=(torch.randint(0,32000,(n,12),dtype=torch.int16),torch.randn(n,28),torch.rand(n)>.5)
            source[1][0,0]=-0.;source[1][0,1]=1.23456789e-30
            expected.append([x.numpy().tobytes() for x in source])
            rows.append({'raw_observation':arena.append(*source)})
            for x in source:x.zero_()
        del arena
        for row,want in zip(rows,expected):self.assertEqual([x.numpy().tobytes() for x in row_observation(row)],want)

    def test_no_optimizer_mutation_on_nonfinite_probability(self):
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        opt,groups=make_optimizer(f.model,cfg);cfg=repo.configure_update(f.model,opt,cfg,6)
        reference=deepcopy(f.model).requires_grad_(False)
        before={k:v.clone() for k,v in f.model.state_dict().items()}
        rows[0]['old_log_prob']=float('inf')
        with self.assertRaises(FloatingPointError):repo.update(f.model,opt,groups,[rows],cfg,'cpu',reference)
        self.assertFalse(opt.state)
        for k,v in f.model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_one_prefetch_lifetime_per_reference_pass_and_epoch(self):
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        f.model.cuda();reference=deepcopy(f.model).requires_grad_(False)
        opt,groups=make_optimizer(f.model,cfg);cfg=repo.configure_update(f.model,opt,cfg,6)
        opens=[];closes=[]
        class Counted(CudaBatchPrefetch):
            def __init__(self,*a,**k):super().__init__(*a,**k);opens.append(1)
            def close(self):super().close();closes.append(1)
        with patch('layout_rl.bc_batches.CudaBatchPrefetch',Counted):
            result=repo.update(f.model,opt,groups,[deepcopy(rows) for _ in range(5)],cfg,'cuda',reference)
        self.assertEqual(result['optimizer_steps'],6)
        self.assertEqual(len(opens),3);self.assertEqual(len(closes),3)

    def test_reference_skips_only_critic_and_preserves_log_prob(self):
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        for row in rows:row['returns']=0.
        batch=prepare_batch(rows);calls=[]
        handle=f.model.critic_encoder.register_forward_hook(lambda *a:calls.append(1))
        with torch.no_grad():
            expected=evaluate_prepared(f.model,batch)['log_prob']
            actual=evaluate_prepared(f.model,batch,compute_value=False)['log_prob']
        handle.remove();self.assertEqual(len(calls),1)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_large_inventory_reduces_chunk_without_changing_logical_batch(self):
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        cfg['performance']={'reference_tokens_per_view':1}
        opt,groups=make_optimizer(f.model,cfg);cfg=repo.configure_update(f.model,opt,cfg,6)
        reference=deepcopy(f.model).requires_grad_(False)
        result=repo.update(f.model,opt,groups,[deepcopy(rows) for _ in range(3)],cfg,'cpu',reference)
        self.assertEqual(result['microbatch'],1)
        self.assertEqual(cfg['microbatch'],2)
        self.assertEqual(result['optimizer_steps'],4)
        self.assertEqual(result['samples_processed'],12)

    def test_inference_batch_padding_does_not_expand_row_inventory(self):
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        row=rows[0];row['returns']=0.
        expected=prepare_batch([row]);padded=deepcopy(row)
        for key in ('src_mask','tgt_mask'):
            padded[key]=torch.cat((padded[key],torch.zeros(40,dtype=torch.bool)))
        actual=prepare_batch([padded])
        for key in ('src_mask','tgt_mask'):
            torch.testing.assert_close(actual['branches'][0]['tensors'][key],expected['branches'][0]['tensors'][key],rtol=0,atol=0)
        with torch.no_grad():
            a=evaluate_prepared(f.model,actual);b=evaluate_prepared(f.model,expected)
        for key in a:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        padded['src_mask'][-1]=True
        with self.assertRaises(ValueError):prepare_batch([padded])

if __name__=='__main__':unittest.main()
