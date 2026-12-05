import random
import unittest
import numpy as np
import torch
from layout_rl.runtime import ROOT
from layout_rl.prefetch import RoomPrefetch
from layout_rl.teacher_data import read_shard

class PrefetchChecks(unittest.TestCase):
    def test_parallel_order_tensors_and_rng_are_unchanged(self):
        paths=sorted((ROOT/'datasets/bot600_full_inventory_20261203/encoded').glob('*.pkl.gz'))[:2]
        if len(paths)<2:raise unittest.SkipTest('Requires two captured demonstration shards')
        torch.set_num_threads(1);torch.manual_seed(7);random.seed(7);np.random.seed(7)
        state=(torch.get_rng_state().clone(),random.getstate(),np.random.get_state())
        expected=[read_shard(p)[0] for p in paths]
        with RoomPrefetch(paths,[[1],[0]],workers=16,prefetch_blocks=4) as prefetch:
            actual=[prefetch.take(0),prefetch.take(1)]
            self.assertLessEqual(prefetch.peak_reserved_bytes,3*2**30)
        self.assertEqual(prefetch.reserved_bytes,0)
        self.assertFalse(prefetch.memories)
        def equal(a,b):
            if isinstance(a,torch.Tensor):self.assertTrue(torch.equal(a,b));self.assertEqual(a.dtype,b.dtype)
            elif isinstance(a,dict):
                self.assertEqual(a.keys(),b.keys())
                for key in a:equal(a[key],b[key])
            elif isinstance(a,list):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):equal(x,y)
            else:self.assertEqual(a,b)
        equal(actual,[expected[1],expected[0]])
        self.assertTrue(torch.equal(torch.get_rng_state(),state[0]));self.assertEqual(random.getstate(),state[1])
        after=np.random.get_state();self.assertEqual(after[0],state[2][0]);self.assertTrue(np.array_equal(after[1],state[2][1]));self.assertEqual(after[2:],state[2][2:])

if __name__=='__main__':unittest.main()
