import unittest
from copy import deepcopy
import torch
import test_learning as legacy
import test_repository_ppo as repository_tests
from layout_rl.rollout_storage import pack_rollout_observation, unpack_rollout_observation, FIELDS
from layout_rl.bc_batches import prepare_batch, CudaBatchPrefetch
from layout_rl.ppo import make_optimizer
from layout_rl import repository_ppo as repo


def compressed_row(row):
    return dict({k:v for k,v in row.items() if k not in FIELDS},
        packed_observation=pack_rollout_observation(*(row[k] for k in FIELDS)))


def assert_tree(test, a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, dict):
        test.assertEqual(set(a), set(b))
        for k in a: assert_tree(test, a[k], b[k])
    elif isinstance(a, (list, tuple)):
        test.assertEqual(len(a), len(b))
        for x,y in zip(a,b): assert_tree(test, x, y)
    else: test.assertEqual(a, b)


class RolloutStorageChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls): legacy.LearningChecks.setUpClass()

    def test_variable_inventory_roundtrip_preserves_exact_float_bits(self):
        for n in (605, 760, 1505):
            cat=torch.randint(0, 32000, (n,12), dtype=torch.int16)
            cont=torch.randn(n,28);cont[0,0]=-0.;cont[0,1]=1.23456789e-30
            valid=torch.rand(n)>.5
            packed=pack_rollout_observation(cat,cont,valid)
            actual=unpack_rollout_observation(packed)
            for x,y in zip((cat,cont,valid),actual):
                self.assertEqual(x.numpy().tobytes(),y.numpy().tobytes())
            actual[1].zero_()
            self.assertTrue(torch.equal(unpack_rollout_observation(packed)[1],cont))

    def test_mixed_economy_layout_batches_and_cuda_prefetch_are_identical(self):
        f=legacy.LearningChecks();f.setUp();rows,_=f.records()
        for i,row in enumerate(rows):row['returns']=i-.5
        compact=[compressed_row(r) for r in rows]
        assert_tree(self,prepare_batch(rows),prepare_batch(compact))
        self.assertLess(sum(len(r['packed_observation'][1]) for r in compact),
            sum(sum(r[k].numel()*r[k].element_size() for k in FIELDS) for r in rows)/3)
        if torch.cuda.is_available():
            order=torch.tensor([1,0,1,0])
            with CudaBatchPrefetch(rows,order,batch_size=2) as a:original=list(a)
            with CudaBatchPrefetch(compact,order,batch_size=2) as b:compressed=list(b)
            assert_tree(self,original,compressed)

    def test_full_ppo_update_weights_and_metrics_equal_uncompressed(self):
        f,rows,cfg=repository_tests.RepositoryLearningChecks().fixture()
        other=deepcopy(f.model);reference=deepcopy(f.model).requires_grad_(False)
        a,ga=make_optimizer(f.model,cfg);b,gb=make_optimizer(other,cfg)
        ca=repo.configure_update(f.model,a,cfg,6);cb=repo.configure_update(other,b,cfg,6)
        torch.manual_seed(1234)
        left=repo.update(f.model,a,ga,[deepcopy(rows)],ca,'cpu',reference)
        torch.manual_seed(1234)
        right=repo.update(other,b,gb,[[compressed_row(r) for r in rows]],cb,'cpu',reference)
        assert_tree(self,left,right)
        assert_tree(self,f.model.state_dict(),other.state_dict())
        assert_tree(self,a.state_dict(),b.state_dict())

    def test_corrupt_length_is_rejected(self):
        packed=pack_rollout_observation(torch.zeros(605,12),torch.zeros(605,28),torch.ones(605,dtype=torch.bool))
        with self.assertRaises(ValueError):unpack_rollout_observation((610,packed[1]))


if __name__=='__main__':unittest.main()
