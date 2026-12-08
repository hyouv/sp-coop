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
            source=(torch.randint(0,32000,(n,12),dtype=torch.int16),torch.randn(n,36),torch.rand(n)>.5)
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


    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_cpu_layout_decode_matches_gpu_fp32_and_bf16(self):
        import numpy as np
        from layout_rl.observation import encode_observation,pack_observations
        f=legacy.LearningChecks();f.setUp();model=f.model.cuda().eval()
        frame=f.fixture['layout'];raw,_=encode_observation(frame,f.catalog,[0]*4,True)
        spec=frame['layout_spec'];pk=pack_observations([raw])
        specs=[spec,spec];cat=pk[0].repeat(2,1,1);cont=pk[1].repeat(2,1,1);valid=pk[2].repeat(2,1)
        out_cpu=model.act_layout(cat,cont,valid,specs,[np.random.default_rng(7),np.random.default_rng(8)],temperature=1.,device='cuda',bf16=False,decode_on_cpu=True)
        out_gpu=model.act_layout(cat,cont,valid,specs,[np.random.default_rng(7),np.random.default_rng(8)],temperature=1.,device='cuda',bf16=False,decode_on_cpu=False)
        self.assertEqual(out_cpu['plans'],out_gpu['plans'])
        for a,b in zip(out_cpu['log_prob'],out_gpu['log_prob']):self.assertAlmostEqual(a,b,places=5)
        for a,b in zip(out_cpu['value'],out_gpu['value']):self.assertAlmostEqual(a,b,places=5)
        for a,b in zip(out_cpu['entropy'],out_gpu['entropy']):self.assertAlmostEqual(a,b,places=5)
        out_bf16=model.act_layout(cat,cont,valid,specs,[np.random.default_rng(7),np.random.default_rng(8)],temperature=1.,device='cuda',bf16=True,decode_on_cpu=True)
        rows=[dict(kind='layout',raw_observation=tuple(torch.from_numpy(x) for x in raw),layout=out_bf16['records'][i],a_type=-1,returns=0.) for i in range(2)]
        batch=prepare_batch(rows);batch['observations']=tuple(t.cuda() for t in batch['observations'])
        batch['branches'][0]['tensors']['layout']={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in batch['branches'][0]['tensors']['layout'].items()}
        batch['branches'][0]['indices']=batch['branches'][0]['indices'].cuda();batch['restore']=batch['restore'].cuda()
        with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.bfloat16):ev=evaluate_prepared(model,batch)
        for i in range(2):self.assertLess(abs(out_bf16['log_prob'][i]-float(ev['log_prob'][i])),1e-2)

    def test_cpu_layout_gru_cache_refreshes_after_weight_update(self):
        f,_,_=repository.RepositoryLearningChecks().fixture()
        before=tuple(t.clone() for t in f.model._cpu_layout_weights())
        with torch.no_grad():f.model.layout_gru.weight_ih.add_(0.25)
        after=f.model._cpu_layout_weights()
        torch.testing.assert_close(after[0],before[0]+0.25,rtol=1e-6,atol=1e-6)


    def test_small_team_encoder_sum_reduction_matches_loop_in_fp32(self):
        f,_,_=repository.RepositoryLearningChecks().fixture()
        enc=f.model.team_encoder.cpu().train()
        cat=torch.randint(0,5,(2,4,121,12),dtype=torch.long)
        cat[:,:,:,2:8]=torch.randint(0,4,(2,4,121,6))
        cont=torch.randn(2,4,121,36)
        valid=torch.ones(2,4,121,dtype=torch.bool);valid[:,:,95:]=False
        enc.vectorized_embeddings=False;enc.zero_grad(set_to_none=True)
        p0,u0=enc(cat,cont,valid);(p0.sum()+u0.sum()).backward()
        g0=[p.grad.detach().clone() for p in enc.parameters() if p.grad is not None]
        enc.vectorized_embeddings=True;enc.zero_grad(set_to_none=True)
        p1,u1=enc(cat,cont,valid);(p1.sum()+u1.sum()).backward()
        g1=[p.grad.detach().clone() for p in enc.parameters() if p.grad is not None]
        torch.testing.assert_close(p1,p0,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(u1,u0,rtol=1e-5,atol=1e-5)
        self.assertEqual(len(g0),len(g1))
        for a,b in zip(g0,g1):torch.testing.assert_close(b,a,rtol=2e-4,atol=1e-4)
        v0=torch.cat([g.reshape(-1) for g in g0]);v1=torch.cat([g.reshape(-1) for g in g1])
        self.assertLess(float((v1-v0).norm()/v0.norm().clamp_min(1e-8)),1e-5)


    def _collect_minibatch_grads(self,*,microbatch,vectorized,bf16,device):
        from layout_rl.performance import configure_performance
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        model=f.model.to(device).train()
        configure_performance(model,{'performance':{'vectorized_embeddings':vectorized}})
        batch_rows=[deepcopy(r) for _ in range(2) for r in rows]
        ep=[deepcopy(rows) for _ in range(2)]
        flat,adv,returns=repo.advantages(ep,cfg)
        prepared=[dict(r,returns=float(returns[i])) for i,r in enumerate(flat)]
        n=len(prepared);nstrat=sum(repo.strategic(r) for r in prepared)
        adv_d=adv.to(device);ret_d=returns.to(device)
        refs_d=torch.tensor([float(r['old_log_prob']) for r in prepared],device=device)
        model.zero_grad(set_to_none=True)
        lps=[];losses=[]
        for start in range(0,n,microbatch):
            sub=slice(start,start+microbatch)
            subrows=prepared[sub]
            b=prepare_batch(subrows)
            b['observations']=tuple(t.to(device) for t in b['observations'])
            b['restore']=b['restore'].to(device)
            for br in b['branches']:
                br['indices']=br['indices'].to(device)
                if br['kind']=='economy':
                    br['tensors']={k:v.to(device) for k,v in br['tensors'].items()}
                else:
                    br['tensors']['layout']={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in br['tensors']['layout'].items()}
            with torch.amp.autocast('cuda',dtype=torch.bfloat16) if (bf16 and str(device).startswith('cuda')) else torch.enable_grad():
                out=evaluate_prepared(model,b)
                loss,info=repo.objective(out,subrows,adv_d[sub],ret_d[sub],cfg,refs_d[sub],n,nstrat)
            w=len(subrows)/n
            (loss*w).backward()
            lps.append(out['log_prob'].detach().float().cpu())
            losses.append(float(loss.detach())*w)
        grads=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])
        return torch.cat(lps),sum(losses),grads

    def test_microbatch_and_vectorized_embeddings_fp32_strict_parity(self):
        lp0,loss0,g0=self._collect_minibatch_grads(microbatch=2,vectorized=False,bf16=False,device='cpu')
        lp1,loss1,g1=self._collect_minibatch_grads(microbatch=4,vectorized=True,bf16=False,device='cpu')
        rel_l2=float((g1-g0).norm()/g0.norm().clamp_min(1e-8))
        self.assertLess(rel_l2,1e-5)
        self.assertLess(float((lp1-lp0).abs().max()),1e-5)
        self.assertLess(abs(loss1-loss0),1e-5)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_microbatch_and_vectorized_embeddings_bf16_stability_parity(self):
        import json
        from layout_rl.runtime import ROOT
        from layout_rl.experiment import validate_config
        cfg=json.loads((ROOT/'config/ppo-60workers-perf.json').read_text(encoding='utf-8'))
        validate_config(cfg)
        self.assertEqual(cfg['microbatch'],512)
        lp0,loss0,g0=self._collect_minibatch_grads(microbatch=2,vectorized=False,bf16=True,device='cuda')
        lp1,loss1,g1=self._collect_minibatch_grads(microbatch=4,vectorized=True,bf16=True,device='cuda')
        cos=float(torch.nn.functional.cosine_similarity(g0.unsqueeze(0),g1.unsqueeze(0)))
        kl=float(0.5*(lp1-lp0).square().mean())
        self.assertGreater(cos,0.995)
        self.assertLess(kl,1e-3)
        self.assertLess(abs(loss1-loss0),5e-3)


    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_compiled_encoder_preserves_state_dict_and_matches_eager(self):
        from layout_rl.performance import configure_performance
        f,_,_=repository.RepositoryLearningChecks().fixture()
        model=f.model.cuda()
        keys_before=list(model.state_dict().keys())
        self.assertFalse(any('_orig_mod.' in k for k in keys_before))
        c4=torch.randint(0,5,(4,605,12),dtype=torch.int16,device='cuda')
        f4=torch.randn(4,605,36,device='cuda')
        v4=torch.ones(4,605,dtype=torch.bool,device='cuda');v4[:,450:]=False

        model.train()
        configure_performance(model,{'performance':{'vectorized_embeddings':True,'compile_encoder':False}})
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            he=model.encode_tokens(c4,f4,v4,compute_value=True)
            ve=model.predict_values(he[:,1]).clone()
        (he.sum()+ve.sum()).backward()
        ge=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])

        configure_performance(model,{'performance':{'vectorized_embeddings':True,'compile_encoder':True}})
        self.assertEqual(list(model.state_dict().keys()),keys_before)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            hc=model.encode_tokens(c4,f4,v4,compute_value=True)
            vc=model.predict_values(hc[:,1]).clone()
        (hc.sum()+vc.sum()).backward()
        gc=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])
        cos=float(torch.nn.functional.cosine_similarity(ge.unsqueeze(0),gc.unsqueeze(0)))
        self.assertGreater(cos,0.995)
        self.assertLess(float((vc.float()-ve.float()).abs().max()),2e-2)

        self.assertGreaterEqual(torch._dynamo.config.cache_size_limit,32)
        # Verify dynamic batch size B=8, compute_value=False, and eager fallbacks (B=1, n=122)
        c8=torch.randint(0,5,(8,605,12),dtype=torch.int16,device='cuda')
        f8=torch.randn(8,605,36,device='cuda')
        v8=torch.ones(8,605,dtype=torch.bool,device='cuda')
        model.eval()
        with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):
            h_nv=model.encode_tokens(c8,f8,v8,compute_value=False)
            self.assertIsNone(model._team_value)
            self.assertEqual(h_nv.shape,(8,121,model.cfg.d_model))
            h1=model.encode_tokens(c8[:1],f8[:1],v8[:1],compute_value=True)
            v1_pred=model.predict_values(h1[:,1])
            self.assertEqual(h1.shape,(1,121,model.cfg.d_model))
            self.assertEqual(v1_pred.shape,(1,))
            c122=torch.randint(0,5,(4,5*122,12),dtype=torch.int16,device='cuda')
            f122=torch.randn(4,5*122,36,device='cuda')
            v122=torch.ones(4,5*122,dtype=torch.bool,device='cuda')
            h122=model.encode_tokens(c122,f122,v122,compute_value=True)
            v122_pred=model.predict_values(h122[:,1])
            self.assertEqual(h122.shape,(4,122,model.cfg.d_model))
            self.assertEqual(v122_pred.shape,(4,))


    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_compiled_encoder_rebuilds_when_trainable_stage_changes(self):
        from layout_rl.performance import configure_performance
        f,_,_=repository.RepositoryLearningChecks().fixture()
        model=f.model.cuda()
        c4=torch.randint(0,5,(4,605,12),dtype=torch.int16,device='cuda')
        f4=torch.randn(4,605,36,device='cuda')
        v4=torch.ones(4,605,dtype=torch.bool,device='cuda');v4[:,450:]=False
        configure_performance(model,{'performance':{'vectorized_embeddings':True,'compile_encoder':True}})
        model.train()
        model.configure_trainable('critic')
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            hc=model.encode_tokens(c4,f4,v4,compute_value=True)
            vc=model.predict_values(hc[:,1])
        (hc.sum()+vc.sum()).backward()
        params=dict(model.named_parameters())
        self.assertIsNone(params['encoder.layers.0.self_attn.in_proj_weight'].grad)
        self.assertIsNone(params['seg_emb.weight'].grad)
        self.assertIsNone(params['team_encoder.cont.0.weight'].grad)
        self.assertIsNotNone(params['critic_head.2.weight'].grad)
        self.assertGreater(float(params['critic_head.2.weight'].grad.abs().max()),0.)
        before_enc=model._compiled_encoder
        model.configure_trainable('full')
        rebuilt_enc=model._compiled_encoder
        self.assertIsNot(rebuilt_enc,before_enc)
        model.configure_trainable('full')
        self.assertIs(model._compiled_encoder,rebuilt_enc)
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            hf=model.encode_tokens(c4,f4,v4,compute_value=True)
            vf=model.predict_values(hf[:,1])
        (hf.sum()+vf.sum()).backward()
        for k in ('encoder.layers.0.self_attn.in_proj_weight','seg_emb.weight','team_encoder.cont.0.weight','team_out.weight','critic_head.2.weight'):
            self.assertIsNotNone(params[k].grad,k)
            self.assertGreater(float(params[k].grad.abs().max()),0.,k)
        gc=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])
        configure_performance(model,{'performance':{'vectorized_embeddings':True,'compile_encoder':False}})
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            he=model.encode_tokens(c4,f4,v4,compute_value=True)
            ve=model.predict_values(he[:,1])
        (he.sum()+ve.sum()).backward()
        ge=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])
        self.assertGreater(float(torch.nn.functional.cosine_similarity(ge.unsqueeze(0),gc.unsqueeze(0))),0.995)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_compiled_bucket_padding_matches_eager_for_overflow_inventory(self):
        from layout_rl.performance import configure_performance
        f,_,_=repository.RepositoryLearningChecks().fixture()
        model=f.model.cuda().train()
        c122=torch.randint(0,5,(4,5*122,12),dtype=torch.int16,device='cuda')
        f122=torch.randn(4,5*122,36,device='cuda')
        v122=torch.ones(4,5*122,dtype=torch.bool,device='cuda');v122[:,500:]=False

        configure_performance(model,{'performance':{'vectorized_embeddings':True,'compile_encoder':False}})
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            he=model.encode_tokens(c122,f122,v122,compute_value=True)
            ve=model.predict_values(he[:,1]).clone()
        (he.sum()+ve.sum()).backward()
        ge=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])

        configure_performance(model,{'performance':{'vectorized_embeddings':True,'compile_encoder':True}})
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda',dtype=torch.bfloat16):
            hc=model.encode_tokens(c122,f122,v122,compute_value=True)
            vc=model.predict_values(hc[:,1]).clone()
        (hc.sum()+vc.sum()).backward()
        gc=torch.cat([p.grad.detach().float().cpu().reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None])
        cos=float(torch.nn.functional.cosine_similarity(ge.unsqueeze(0),gc.unsqueeze(0)))
        self.assertGreater(cos,0.995)
        self.assertLess(float((vc.float()-ve.float()).abs().max()),2e-2)
        self.assertEqual(hc.shape,(4,122,model.cfg.d_model))

        # Overflow beyond 133 falls back cleanly to eager
        c135=torch.randint(0,5,(4,5*135,12),dtype=torch.int16,device='cuda')
        f135=torch.randn(4,5*135,36,device='cuda')
        v135=torch.ones(4,5*135,dtype=torch.bool,device='cuda')
        model.eval()
        with torch.inference_mode(),torch.amp.autocast('cuda',dtype=torch.bfloat16):
            h135=model.encode_tokens(c135,f135,v135,compute_value=True)
            self.assertEqual(h135.shape,(4,135,model.cfg.d_model))


    def test_pack_observations_uniform_fast_path_matches_mixed_path(self):
        import numpy as np
        from layout_rl.observation import pack_observations
        arena=RolloutArena(chunk_bytes=100000)
        np_obs=[(np.random.randint(0,100,(605,12),dtype=np.int32),np.random.randn(605,36).astype(np.float32),np.random.rand(605)>.5) for _ in range(4)]
        arena_obs=[arena.append(*o) for o in np_obs]
        for obs_list in (np_obs,arena_obs):
            fast=pack_observations(obs_list)
            # Force mixed-length path by appending a padded longer dummy then slicing
            longer=tuple(np.pad(np.asarray(x).reshape(5,121,*np.asarray(x).shape[1:]),[(0,0),(0,1)]+[(0,0)]*(np.asarray(x).ndim-1)).reshape(-1,*np.asarray(x).shape[1:]) for x in obs_list[0])
            slow=pack_observations(obs_list+[longer])
            for a,b in zip(fast,slow):
                torch.testing.assert_close(a,b[:-1].reshape(4,5,122,*b.shape[2:])[:,:,:121].reshape(4,605,*b.shape[2:]),rtol=0,atol=0)


    def test_evaluate_prepared_vectorized_layout_and_no_preds_matches_reference(self):
        f,rows,_=repository.RepositoryLearningChecks().fixture()
        model=f.model.cpu().eval()
        for r in rows:r['returns']=0.
        batch=prepare_batch(rows)
        with torch.no_grad():
            actual=evaluate_prepared(model,batch)
            # Compare layout branch directly against model.evaluate_layout
            lay_rows=[r for r in rows if r['kind']=='layout']
            lay_idx=[i for i,r in enumerate(rows) if r['kind']=='layout']
            cat,cont,valid=batch['observations'][0][lay_idx],batch['observations'][1][lay_idx],batch['observations'][2][lay_idx]
            ev_lay=model.evaluate_layout(cat.long(),cont,valid,[r['layout'] for r in lay_rows])
            for k in ('log_prob','entropy','value'):
                torch.testing.assert_close(actual[k][lay_idx],ev_lay[k],rtol=1e-5,atol=1e-5)
            # Compare economy branch with compute_preds=True vs False
            econ_br=[b for b in batch['branches'] if b['kind']=='economy'][0]
            econ_idx=econ_br['indices']
            h=model.encode_tokens(batch['observations'][0].long(),batch['observations'][1],batch['observations'][2])
            val=model.predict_values(h[:,1])
            enc=(h.index_select(0,econ_idx),val.index_select(0,econ_idx))
            out_preds=model.evaluate_batch(econ_br['tensors'],encoded=enc,compute_preds=True)
            out_nopreds=model.evaluate_batch(econ_br['tensors'],encoded=enc,compute_preds=False)
            self.assertIn('pred_type',out_preds);self.assertNotIn('pred_type',out_nopreds)
            for k in ('log_prob','value','type_ent','src_ent','band_ent','tgt_ent','opt_ent'):
                torch.testing.assert_close(out_nopreds[k],out_preds[k],rtol=0,atol=0)


    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_act_batch_tensors_cpu_step1_matches_evaluate_batch(self):
        from layout_rl.observation import encode_observation,pack_observations
        f=legacy.LearningChecks();f.setUp();model=f.model.cuda().eval()
        raw,dec=encode_observation(f.fixture['economy'],f.catalog,[0]*4,False)
        pk=pack_observations([raw])
        cat=pk[0].repeat(4,1,1);cont=pk[1].repeat(4,1,1);valid=pk[2].repeat(4,1)
        specs=[dec.mask_spec]*4
        u=torch.tensor([[0.1,0.2,0.3,0.4],[0.7,0.8,0.5,0.2],[0.3,0.6,0.9,0.1],[0.9,0.1,0.2,0.8]],dtype=torch.float32)
        out_det=model.act_batch_tensors(cat,cont,valid,specs,deterministic=True,device='cuda',amp_bf16=False)
        out_sto=model.act_batch_tensors(cat,cont,valid,specs,deterministic=False,temperature=1.0,device='cuda',amp_bf16=False,sample_uniforms=u)
        self.assertEqual(len(set(out_det['a_type'])),1)
        eval_batch=dict(
            cat_ids=cat.long().cuda(),cont_feats=cont.cuda(),valid_mask=valid.cuda(),
            type_mask=out_sto['type_mask'].cuda(),src_mask=out_sto['src_mask'].cuda(),has_src=out_sto['has_src'].cuda(),
            band_mask=out_sto['band_mask'].cuda(),has_band=out_sto['has_band'].cuda(),
            tgt_mask=out_sto['tgt_mask'].cuda(),has_tgt=out_sto['has_tgt'].cuda(),
            opt_mask=out_sto['opt_mask'].cuda(),has_opt=out_sto['has_opt'].cuda(),
            a_type=torch.tensor(out_sto['a_type'],device='cuda'),a_src=torch.tensor(out_sto['a_src'],device='cuda'),
            a_tgt=torch.tensor(out_sto['a_tgt'],device='cuda'),a_opt=torch.tensor(out_sto['a_opt'],device='cuda'),
        )
        with torch.no_grad():ev=model.evaluate_batch(eval_batch)
        for i in range(4):
            self.assertAlmostEqual(out_sto['log_prob'][i],float(ev['log_prob'][i]),places=5)
            self.assertAlmostEqual(out_sto['value'][i],float(ev['value'][i]),places=5)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_async_layout_executor_matches_sync_predict(self):
        from concurrent.futures import ThreadPoolExecutor
        import numpy as np
        from layout_rl.gpu_pool import AsyncGPUPool
        from layout_rl.observation import encode_observation
        f=legacy.LearningChecks();f.setUp();model=f.model.cuda().eval()
        observations=[]
        for kind in ('economy','layout'):
            frame=f.fixture[kind];raw,dec=encode_observation(frame,f.catalog,[0]*4,kind=='layout')
            spec=frame['layout_spec'] if kind=='layout' else dec.mask_spec
            observations.extend([({'kind':kind},spec,raw)]*2)
        pool=AsyncGPUPool.__new__(AsyncGPUPool);pool.copy_stream=torch.cuda.Stream();pool.inference_stream=torch.cuda.Stream()
        slots=[0,1,2,3]
        b_sync=pool._prepare(slots,observations,{i:np.random.default_rng(100+i) for i in slots},'cuda')
        pred_sync,_=pool._predict(model,b_sync,5,1.,True,'cuda')
        b_async=pool._prepare(slots,observations,{i:np.random.default_rng(100+i) for i in slots},'cuda')
        with ThreadPoolExecutor(max_workers=1) as lex:
            pred_econ,layout_task,_=pool._predict(model,b_async,5,1.,True,'cuda',lex)
            self.assertIsNotNone(layout_task)
            fut,indices=layout_task;out_lay=fut.result()
        for j,i in enumerate(indices):
            pred_econ[i]=(('layout',5,out_lay['plans'][j]),dict(layout=out_lay['records'][j],a_type=-1),float(out_lay['log_prob'][j]),float(out_lay['value'][j]))
        for i in slots:
            self.assertEqual(pred_econ[i][0],pred_sync[i][0])
            self.assertAlmostEqual(pred_econ[i][2],pred_sync[i][2],places=6)


    def test_perf_config_validates_with_large_batch_params(self):
        import json
        from pathlib import Path
        from layout_rl.experiment import validate_config
        cfg=json.loads((Path(__file__).resolve().parents[1]/'config'/'ppo-60workers-perf.json').read_text())
        validate_config(cfg)
        self.assertEqual(cfg['min_batch'],32)
        self.assertEqual(cfg['batch_ms'],4)
        self.assertEqual(cfg['microbatch'],512)

    def test_async_gpu_pool_prequeues_second_batch_for_double_buffering(self):
        from multiprocessing import Pipe
        import threading
        from types import SimpleNamespace
        import numpy as np
        from layout_rl.gpu_pool import AsyncGPUPool

        pool=AsyncGPUPool.__new__(AsyncGPUPool)
        pool.workers=5;pool.min_batch=2;pool.batch_ms=4
        pool.copy_stream=None;pool.inference_stream=None
        pool.conns=[];threads=[]
        batch0_started=threading.Event()
        batch1_queued=threading.Event()
        prepare_calls=0
        raw=(np.zeros((5,12),np.int32),np.zeros((5,36),np.float32),np.ones(5,bool))

        def actor(conn,slot):
            try:
                while True:
                    msg=conn.recv()
                    if msg[0]=='close':return
                    _,case,version,_=msg
                    if slot in (2,3):
                        batch0_started.wait(timeout=2.0)
                    elif slot==4:
                        batch1_queued.wait(timeout=2.0)
                    meta=dict(kind='economy',phase='PREP',progress=0,timeouts=0,round=1,case_seed=case['seed'])
                    conn.send(('obs_shared',slot,meta,None,raw))
                    reply=conn.recv()
                    if reply[0]=='close':return
                    conn.send(('done',slot,dict(case,victory=True,rounds_passed=14,timeouts=0,hidden_cleared=False,forced=[0]*4,rejected=0)))
            finally:
                conn.close()

        for slot in range(5):
            parent,child=Pipe();pool.conns.append(parent)
            t=threading.Thread(target=actor,args=(child,slot));t.start();threads.append(t)

        pool._read=lambda slot,descriptor:descriptor
        orig_prepare=pool._prepare
        def tracking_prepare(slots,observations,samplers,device):
            nonlocal prepare_calls
            prepare_calls+=1
            batch=orig_prepare(slots,observations,samplers,device)
            if prepare_calls>=2:
                batch1_queued.set()
            return batch
        pool._prepare=tracking_prepare

        def fake_predict(model,batch,version,*args):
            if not batch0_started.is_set():
                batch0_started.set()
                batch1_queued.wait(timeout=2.0)
            return {i:(('act',version,0,0,0,0),dict(a_type=0),0.,0.) for i in range(len(batch['slots']))},None,0.001
        pool._predict=fake_predict

        try:
            cases=[dict(seed=100+i,mode='normal') for i in range(5)]
            episodes,results,stats=pool.collect(SimpleNamespace(eval=lambda:None),cases,version=1,temperature=0,training=False,device='cpu')
            self.assertEqual(len(results),5)
            self.assertEqual(stats['peak_pending_batches'],2)
            self.assertTrue(batch1_queued.is_set())
        finally:
            batch0_started.set();batch1_queued.set()
            for conn in pool.conns:
                try:conn.send(('close',))
                except (OSError,EOFError):pass
            for t in threads:t.join(3);self.assertFalse(t.is_alive())
            for conn in pool.conns:conn.close()


    def test_async_gpu_pool_does_not_busy_spin_when_pending_full_and_ready_nonempty(self):
        from multiprocessing import Pipe
        import threading
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        import layout_rl.gpu_pool as gpu_pool_mod
        from layout_rl.gpu_pool import AsyncGPUPool

        pool=AsyncGPUPool.__new__(AsyncGPUPool)
        pool.workers=6;pool.min_batch=2;pool.batch_ms=2
        pool.copy_stream=None;pool.inference_stream=None
        pool.conns=[];threads=[]
        batch0_started=threading.Event()
        batch1_queued=threading.Event()
        slots45_sent=threading.Event()
        prepare_calls=0
        sleep_calls=0
        sent_tail=0
        sent_lock=threading.Lock()
        raw=(np.zeros((5,12),np.int32),np.zeros((5,36),np.float32),np.ones(5,bool))

        def actor(conn,slot):
            nonlocal sent_tail
            try:
                while True:
                    msg=conn.recv()
                    if msg[0]=='close':return
                    _,case,version,_=msg
                    if slot in (2,3):
                        batch0_started.wait(timeout=2.0)
                    elif slot in (4,5):
                        batch1_queued.wait(timeout=2.0)
                    meta=dict(kind='economy',phase='PREP',progress=0,timeouts=0,round=1,case_seed=case['seed'])
                    conn.send(('obs_shared',slot,meta,None,raw))
                    if slot in (4,5):
                        with sent_lock:
                            sent_tail+=1
                            if sent_tail==2:slots45_sent.set()
                    reply=conn.recv()
                    if reply[0]=='close':return
                    conn.send(('done',slot,dict(case,victory=True,rounds_passed=14,timeouts=0,hidden_cleared=False,forced=[0]*4,rejected=0)))
            finally:
                conn.close()

        for slot in range(6):
            parent,child=Pipe();pool.conns.append(parent)
            t=threading.Thread(target=actor,args=(child,slot));t.start();threads.append(t)

        pool._read=lambda slot,descriptor:descriptor
        orig_prepare=pool._prepare
        def tracking_prepare(slots,observations,samplers,device):
            nonlocal prepare_calls
            prepare_calls+=1
            batch=orig_prepare(slots,observations,samplers,device)
            if prepare_calls>=2:
                batch1_queued.set()
            return batch
        pool._prepare=tracking_prepare

        def fake_predict(model,batch,version,*args):
            if not batch0_started.is_set():
                batch0_started.set()
                slots45_sent.wait(timeout=2.0)
                # Hold gpu-policy thread long enough while inflight is empty, pending==2, ready==2
                # to ensure the main collect loop yields via sleep(.001) instead of busy-spinning.
                time.sleep(0.025)
            return {i:(('act',version,0,0,0,0),dict(a_type=0),0.,0.) for i in range(len(batch['slots']))},None,0.001
        pool._predict=fake_predict

        real_sleep=time.sleep
        def counted_sleep(sec):
            nonlocal sleep_calls
            sleep_calls+=1
            real_sleep(sec)

        try:
            cases=[dict(seed=200+i,mode='normal') for i in range(6)]
            with patch.object(gpu_pool_mod.time,'sleep',side_effect=counted_sleep):
                episodes,results,stats=pool.collect(SimpleNamespace(eval=lambda:None),cases,version=1,temperature=0,training=False,device='cpu')
            self.assertEqual(len(results),6)
            self.assertEqual(stats['peak_pending_batches'],2)
            self.assertGreaterEqual(sleep_calls,5)
        finally:
            batch0_started.set();batch1_queued.set();slots45_sent.set()
            for conn in pool.conns:
                try:conn.send(('close',))
                except (OSError,EOFError):pass
            for t in threads:t.join(3);self.assertFalse(t.is_alive())
            for conn in pool.conns:conn.close()

    def test_bitmask_choice_mask_matches_reference_dfs(self):
        import numpy as np
        from layout_rl.model import choice_mask,max_deployable,STASH
        def ref_max(rows,used,limit):
            if limit<=0 or not rows:return 0
            owners={}
            def visit(i,seen):
                for tile,legal in enumerate(rows[i]):
                    if not legal or tile in used or tile in seen:continue
                    seen.add(tile)
                    if tile not in owners or visit(owners[tile],seen):owners[tile]=i;return True
                return False
            matched=0
            for i in range(len(rows)):
                if visit(i,set()):
                    matched+=1
                    if matched>=limit:return matched
            return matched
        def ref_choice(op_i,spec,used,op_choices):
            mask=np.zeros(145,bool)
            total=len(spec['operators']);remaining=[o['tiles'] for o in spec['operators'][op_i+1:]]
            max_deploy=min(spec.get('deployCap',total),total);max_stash=spec.get('maxStash',total)
            min_deploy=max(0,total-max_stash);deployed=sum(1 for c in op_choices if c!=STASH);stashed=len(op_choices)-deployed
            cur_cap=ref_max([spec['operators'][op_i]['tiles']]+remaining,used,max(0,max_deploy-deployed))
            target=max(min_deploy-deployed,cur_cap)
            if deployed<max_deploy:
                for tile,legal in enumerate(spec['operators'][op_i]['tiles']):
                    if legal and tile not in used and ref_max(remaining,used|{tile},max(0,target-1))>=max(0,target-1):
                        mask[tile*4:tile*4+4]=True
            if stashed<max_stash and ref_max(remaining,used,max(0,target))>=max(0,target):mask[STASH]=True
            return mask
        rng=np.random.default_rng(20261208)
        for trial in range(100):
            n_ops=int(rng.integers(1,11))
            p=float(rng.choice([0.12,0.25,0.5]))
            ops=[{'uid':k+1,'id':'a','source':12+k,'tiles':(rng.random(36)<p).astype(int).tolist()} for k in range(n_ops)]
            # Ensure at least one tile per operator in half the trials, tight overlap in others
            for o in ops:
                if sum(o['tiles'])==0:o['tiles'][int(rng.integers(0,36))]=1
            spec={'deployCap':int(rng.integers(1,9)),'maxStash':int(rng.integers(0,11)),'operators':ops,'summons':[]}
            # Test max_deployable directly
            used=set(int(x) for x in rng.choice(36,size=int(rng.integers(0,6)),replace=False))
            rows=[o['tiles'] for o in ops]
            for lim in (1,3,8):self.assertEqual(max_deployable(rows,used,lim),ref_max(rows,used,lim))
            # Walk one valid assignment and verify choice_mask at every step
            used=set();op_choices=[]
            for op_i in range(n_ops):
                try:expected=ref_choice(op_i,spec,used,op_choices)
                except RuntimeError:expected=None
                if expected is None or not expected.any():break
                actual=choice_mask({'kind':0,'op':op_i},spec,used,op_choices)
                np.testing.assert_array_equal(actual,expected)
                legal=np.flatnonzero(actual);c=int(rng.choice(legal))
                op_choices.append(c)
                if c!=STASH:used.add(c//4)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
    def test_async_gpu_pool_predict_skips_critic_when_compute_value_false(self):
        import numpy as np
        from layout_rl.gpu_pool import AsyncGPUPool
        from layout_rl.observation import encode_observation
        f=legacy.LearningChecks();f.setUp();model=f.model.cuda().eval()
        frame=f.fixture['economy'];raw,dec=encode_observation(frame,f.catalog,[0]*4,False)
        observations=[({'kind':'economy'},dec.mask_spec,raw)]*2
        pool=AsyncGPUPool.__new__(AsyncGPUPool);pool.copy_stream=torch.cuda.Stream();pool.inference_stream=torch.cuda.Stream()
        slots=[0,1]
        b0=pool._prepare(slots,observations,{i:np.random.default_rng(77+i) for i in slots},'cuda')
        pred_val,_=pool._predict(model,b0,1,0.0,True,'cuda',None,True)
        calls=[]
        handle=model.critic_encoder.register_forward_hook(lambda *a:calls.append(1))
        try:
            b1=pool._prepare(slots,observations,{i:np.random.default_rng(77+i) for i in slots},'cuda')
            pred_noval,_=pool._predict(model,b1,1,0.0,True,'cuda',None,False)
        finally:
            handle.remove()
        self.assertEqual(len(calls),0)
        for i in slots:
            self.assertEqual(pred_noval[i][0],pred_val[i][0])
            self.assertAlmostEqual(pred_noval[i][2],pred_val[i][2],places=6)
            self.assertEqual(pred_noval[i][3],0.0)

    def test_data_parallel_ppo_matches_single_device_update(self):
        f0,rows0,cfg=repository.RepositoryLearningChecks().fixture()
        cfg=dict(cfg,minibatch=4,microbatch=2,epochs=1,bf16=False,target_kl=100.)
        f1=deepcopy(f0)
        ref0=deepcopy(f0.model).requires_grad_(False)
        ref1=deepcopy(f1.model).requires_grad_(False)
        opt0,grp0=make_optimizer(f0.model,cfg)
        opt1,grp1=make_optimizer(f1.model,cfg)
        c0=repo.configure_update(f0.model,opt0,cfg,6)
        c1=repo.configure_update(f1.model,opt1,cfg,6)
        eps0=[deepcopy(rows0) for _ in range(2)]
        eps1=[deepcopy(rows0) for _ in range(2)]
        torch.manual_seed(999)
        s0=repo.update(f0.model,opt0,grp0,eps0,c0,'cpu',ref0,devices=['cpu'])
        torch.manual_seed(999)
        s1=repo.update(f1.model,opt1,grp1,eps1,c1,'cpu',ref1,devices=['cpu','cpu'])
        self.assertAlmostEqual(s0['loss'],s1['loss'],places=6)
        self.assertAlmostEqual(s0['kl'],s1['kl'],places=6)
        for k,p0 in f0.model.state_dict().items():
            torch.testing.assert_close(p0,f1.model.state_dict()[k],rtol=1e-5,atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count()>=2,'2 CUDA GPUs required')
    def test_dual_cuda_ppo_and_async_pool_parity(self):
        import numpy as np
        from layout_rl.gpu_pool import AsyncGPUPool
        from layout_rl.observation import encode_observation
        f0,rows0,cfg=repository.RepositoryLearningChecks().fixture()
        cfg=dict(cfg,minibatch=4,microbatch=2,epochs=1,bf16=True,target_kl=100.)
        f0.model.cuda()
        f1=deepcopy(f0.model).to('cuda:0')
        ref=deepcopy(f0.model).to('cuda:0').requires_grad_(False)
        opt0,grp0=make_optimizer(f0.model,cfg);opt1,grp1=make_optimizer(f1,cfg)
        c0=repo.configure_update(f0.model,opt0,cfg,6);c1=repo.configure_update(f1,opt1,cfg,6)
        eps0=[deepcopy(rows0) for _ in range(2)];eps1=[deepcopy(rows0) for _ in range(2)]
        torch.manual_seed(2026)
        s0=repo.update(f0.model,opt0,grp0,eps0,c0,'cuda:0',ref,devices=['cuda:0'])
        torch.manual_seed(2026)
        s1=repo.update(f1,opt1,grp1,eps1,c1,'cuda:0',ref,devices=['cuda:0','cuda:1'])
        self.assertLess(abs(s0['loss']-s1['loss']),1e-3)
        for k,p0 in f0.model.state_dict().items():
            torch.testing.assert_close(p0.float().cpu(),f1.state_dict()[k].float().cpu(),rtol=2e-3,atol=2e-3)
        # Verify multi-GPU replica sync in AsyncGPUPool
        pool=AsyncGPUPool.__new__(AsyncGPUPool);pool._gpu_slots={}
        slots=pool._ensure_gpu_slots(f1,['cuda:0','cuda:1'])
        self.assertEqual(len(slots),2)
        for k,v in f1.state_dict().items():
            torch.testing.assert_close(v.cpu(),slots[1]['model'].state_dict()[k].cpu(),rtol=0,atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count()>=2,'2 CUDA GPUs required')
    def test_dual_cuda_ppo_uses_epoch_level_prefetch(self):
        f,rows,cfg=repository.RepositoryLearningChecks().fixture()
        cfg=dict(cfg,minibatch=4,microbatch=2,epochs=2,bf16=True,target_kl=100.)
        f.model.to('cuda:0');reference=deepcopy(f.model).requires_grad_(False)
        opt,groups=make_optimizer(f.model,cfg);cfg=repo.configure_update(f.model,opt,cfg,6)
        opens=[];closes=[]
        class Counted(CudaBatchPrefetch):
            def __init__(self,*a,**k):super().__init__(*a,**k);opens.append(1)
            def close(self):super().close();closes.append(1)
        with patch('layout_rl.bc_batches.CudaBatchPrefetch',Counted):
            result=repo.update(f.model,opt,groups,[deepcopy(rows) for _ in range(5)],cfg,'cuda:0',reference,devices=['cuda:0','cuda:1'])
        self.assertEqual(result['optimizer_steps'],6)
        # 2 devices for reference pass + 2 devices * 2 epochs = 6 total (not per-minibatch!)
        self.assertEqual(len(opens),6);self.assertEqual(len(closes),6)

if __name__=='__main__':unittest.main()








