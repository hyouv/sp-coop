import unittest
from multiprocessing import shared_memory
import numpy as np
import torch
from layout_rl.gpu_pool import SharedObservationConnection,AsyncGPUPool
import test_learning as legacy

class GPUDispatchChecks(unittest.TestCase):
    def test_shared_observations_grow_without_truncation_and_preserve_dtype(self):
        class Pipe:
            def send(self,msg):self.msg=msg
            def close(self):pass
        pipe=Pipe();writer=SharedObservationConnection(pipe)
        pool=AsyncGPUPool.__new__(AsyncGPUPool);pool.shared_segments={}
        try:
            names=[]
            for n in (605,605,5005):
                source=(np.arange(n*12,dtype=np.int32).reshape(n,12),np.arange(n*36,dtype=np.float32).reshape(n,36)/7,np.arange(n)%2==0)
                writer.send(('obs',0,{},None,source));descriptor=pipe.msg[4];names.append(descriptor['name'])
                actual=pool._read(0,descriptor)
                for a,b in zip(source,actual):np.testing.assert_array_equal(a,b);self.assertEqual(a.dtype,b.dtype)
            self.assertEqual(names[0],names[1]);self.assertNotEqual(names[1],names[2])
        finally:
            writer.close()
            for segment in pool.shared_segments.values():segment.close()
        for name in set(names):
            with self.assertRaises(FileNotFoundError):shared_memory.SharedMemory(name=name)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_async_cuda_copy_and_reused_streams_are_deterministic(self):
        from layout_rl.observation import encode_observation,pack_observations
        legacy.LearningChecks.setUpClass();fixture=legacy.LearningChecks();fixture.setUp();model=fixture.model.cuda().eval()
        observations=[]
        for kind in ('economy','layout'):
            frame=fixture.fixture[kind];raw,decision=encode_observation(frame,fixture.catalog,[0]*4,kind=='layout')
            spec=frame['layout_spec'] if kind=='layout' else decision.mask_spec
            observations.extend([({'kind':kind},spec,raw)]*4)
        # Mix inventories in one inference batch, then train a shorter row alone.
        meta,spec,raw=observations[1];grown=[]
        for value in raw:
            shape=(5,len(value)//5,*value.shape[1:]);view=value.reshape(shape)
            grown.append(np.pad(view,[(0,0),(0,40)]+[(0,0)]*(value.ndim-1)).reshape(-1,*value.shape[1:]))
        observations[1]=(meta,spec,tuple(grown))
        pool=AsyncGPUPool.__new__(AsyncGPUPool);pool.copy_stream=torch.cuda.Stream();pool.inference_stream=torch.cuda.Stream()
        slots=list(range(8));rngs={i:np.random.default_rng(i+123) for i in slots}
        batch=pool._prepare(slots,observations,rngs,'cuda');actual,_=pool._predict(model,batch,9,1.,True,'cuda')
        # Re-run the identical prepared batch/uniforms, independent copy/compute streams.
        again=pool._prepare(slots,observations,{i:np.random.default_rng(i+123) for i in slots},'cuda')
        second,_=pool._predict(model,again,9,1.,True,'cuda')
        for i in slots:
            self.assertEqual(actual[i][0],second[i][0]);self.assertAlmostEqual(actual[i][2],second[i][2],places=6)
        self.assertTrue(all(np.isfinite(actual[i][2:]).all() for i in slots))
        from layout_rl.bc_batches import prepare_batch
        for i in slots:
            row=dict(observations[i][0],**actual[i][1],returns=0.,raw_observation=tuple(torch.from_numpy(x) for x in observations[i][2]))
            packed=prepare_batch([row])
            self.assertEqual(packed['observations'][0].shape[1],len(observations[i][2][0]))

if __name__=='__main__':unittest.main()
