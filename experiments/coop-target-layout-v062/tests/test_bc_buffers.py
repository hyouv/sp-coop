import unittest
from copy import deepcopy
import torch
import test_learning as legacy
from layout_rl.bc_train import bc_objective
from layout_rl.ppo import evaluate_rows
from layout_rl.ppo import make_optimizer
from layout_rl.bc_batches import prepare_batch,evaluate_prepared,prepared_objective,CudaBatchPrefetch
from stronghold_rl.model import amp_autocast

class BufferChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):legacy.LearningChecks.setUpClass()
    def fixture(self):
        fixture=legacy.LearningChecks();fixture.setUp();rows,_=fixture.records()
        for i,row in enumerate(rows):row['returns']=.5-i
        return fixture.model,rows
    def test_packed_values_loss_and_gradients_match_reference(self):
        model,rows=self.fixture();other=deepcopy(model)
        # Mixed ordering, variable records, and a legitimate zero-entity target.
        empty=deepcopy(rows[1])
        for k in empty['layout']:empty['layout'][k]=empty['layout'][k][:0]
        rows=[rows[1],rows[0],empty,deepcopy(rows[0])]
        reference=evaluate_rows(model,rows,'cpu');batch=prepare_batch(rows);actual=evaluate_prepared(other,batch)
        for k in reference:torch.testing.assert_close(actual[k],reference[k],atol=2e-6,rtol=1e-6)
        a,parts=bc_objective(reference,rows);b,newparts=prepared_objective(actual,batch)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        a.backward();b.backward()
        for (name,p),(_,q) in zip(model.named_parameters(),other.named_parameters()):
            if p.grad is None:self.assertIsNone(q.grad,name)
            else:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5,msg=name)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_async_cuda_order_probability_and_gradient(self):
        model,rows=self.fixture();model.cuda();other=deepcopy(model)
        order=torch.tensor([1,0,1,0]);expected=[rows[i] for i in order]
        state=torch.get_rng_state().clone();cuda_state=torch.cuda.get_rng_state().clone()
        copy_stream=torch.cuda.Stream()
        with CudaBatchPrefetch(rows,order,batch_size=2,copy_stream=copy_stream) as stream:
            self.assertIs(stream.stream,copy_stream)
            batches=list(stream)
        with CudaBatchPrefetch(rows,order,batch_size=2,copy_stream=copy_stream) as second:
            again=list(second)
        for first,last in zip(batches,again):torch.testing.assert_close(first['returns'],last['returns'],rtol=0,atol=0)
        self.assertTrue(torch.equal(state,torch.get_rng_state()));self.assertTrue(torch.equal(cuda_state,torch.cuda.get_rng_state()))
        for i,batch in enumerate(batches):
            self.assertTrue(batch['returns'].is_cuda)
            with amp_autocast('cuda',True):
                ref=evaluate_rows(model,expected[i*2:i*2+2],'cuda');actual=evaluate_prepared(other,batch)
                a,_=bc_objective(ref,expected[i*2:i*2+2]);b,_=prepared_objective(actual,batch)
            # Fused branch encoding changes BF16 GEMM batch shapes. Exact FP32
            # values/gradients remain checked above; BF16 uses the established
            # rollout/recompute KL budget, plus explicit value/loss bounds.
            delta=(actual['log_prob']-ref['log_prob']).float()
            self.assertLess(float(.5*delta.square().mean()),.001)
            torch.testing.assert_close(actual['value'],ref['value'],atol=.02,rtol=.002)
            torch.testing.assert_close(actual['entropy'],ref['entropy'],atol=.05,rtol=.002)
            torch.testing.assert_close(a,b,atol=.02,rtol=.002)
            a.backward();b.backward()
        left=[];right=[]
        for (name,p),(_,q) in zip(model.named_parameters(),other.named_parameters()):
            self.assertEqual(p.grad is None,q.grad is None,name)
            if p.grad is not None:left.append(p.grad.flatten());right.append(q.grad.flatten())
        left=torch.cat(left).float();right=torch.cat(right).float()
        self.assertLess(float((left-right).norm()/left.norm()),.02)
        self.assertGreater(float(torch.nn.functional.cosine_similarity(left,right,dim=0)),.999)
    def test_invalid_teacher_mask_is_rejected_before_gpu_copy(self):
        _,rows=self.fixture();record=rows[1]['layout']
        self.assertGreater(len(record['choices']),0)
        record['masks'][0,record['choices'][0]]=False
        with self.assertRaises(ValueError):prepare_batch(rows)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_economy_only_tail_has_empty_layout_grad_group(self):
        model,rows=self.fixture();model.cuda()
        _,groups=make_optimizer(model,legacy.LearningChecks.cfg)
        with CudaBatchPrefetch([rows[0]],torch.arange(1)) as batches:batch=next(batches)
        with amp_autocast('cuda',True):loss,_=prepared_objective(evaluate_prepared(model,batch),batch)
        loss.backward()
        norms={name:torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=False).to(loss.device,non_blocking=True) for name,params in groups.items()}
        self.assertTrue(torch.isfinite(torch.stack([loss.detach(),*norms.values()])).all())
        self.assertEqual(float(norms['layout']),0.)

if __name__=='__main__':unittest.main()
