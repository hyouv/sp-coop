import json
from multiprocessing import Pipe
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np
import torch

import test_learning as legacy
from layout_rl.experiment import build_inference_model, validate_config, warmup_compiled_models
from layout_rl.gpu_pool import AsyncGPUPool
from layout_rl.ppo import make_optimizer
from layout_rl.rollout_storage import BYTES_PER_TOKEN, RolloutArena


def make_stub_pool(workers=4, min_batch=2, batch_ms=2):
    pool = AsyncGPUPool.__new__(AsyncGPUPool)
    pool.workers = workers
    pool.min_batch = min_batch
    pool.batch_ms = batch_ms
    pool.shared_segments = {}
    pool.copy_stream = None
    pool.inference_stream = None
    pool._collector_thread = None
    pool._stop_event = None
    pool._pause_requested = None
    pool._paused_ack = None
    pool._state_cond = None
    pool._queue_cond = None
    pool._completed = None
    pool._collector_error = None
    pool._inference_model = None
    pool._model_lock = None
    pool._last_infer_event = None
    pool._policy_version = 0
    return pool


class OneStepLagChecks(unittest.TestCase):
    def test_rollout_arena_release_old_chunks_preserves_existing_views(self):
        arena = RolloutArena(chunk_bytes=BYTES_PER_TOKEN * 1000)
        saved = []
        for i in range(4):
            cat = torch.full((605, 12), i + 1, dtype=torch.int16)
            cont = torch.full((605, 28), float(i) + 0.25, dtype=torch.float32)
            valid = torch.ones(605, dtype=torch.bool)
            views = arena.append(cat, cont, valid)
            saved.append((views, cat.clone(), cont.clone(), valid.clone()))
        self.assertGreater(len(arena.chunks), 1)
        arena.release_old_chunks()
        self.assertEqual(len(arena.chunks), 1)
        for views, cat, cont, valid in saved:
            self.assertTrue(torch.equal(views[0], cat))
            self.assertTrue(torch.equal(views[1], cont))
            self.assertTrue(torch.equal(views[2], valid))

    def test_validate_one_step_lag_config(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / 'config' / 'ppo-60workers-one-step-lag.json').read_text())
        validate_config(cfg)
        self.assertTrue(cfg['one_step_lag'])
        self.assertEqual(cfg['min_batch'], 32)
        self.assertEqual(cfg['batch_ms'], 4)
        self.assertEqual(cfg['microbatch'], 512)
        bad = dict(cfg, policy_backend='central_gpu', skip_failed_rooms=False, ppo_recipe=None, reward=dict(prep_decision=-0.0002, round_progress=0.03, forced_prep=-0.1, victory=1.5, failure=-1.5, hidden_clear=0.25, round_discount=0.97, round_gae_lambda=0.95))
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_continuous_no_drain_slow_room_does_not_block_batch1_and_lands_in_batch2(self):
        pool = make_stub_pool(workers=4, min_batch=2, batch_ms=2)
        pool.conns = []
        threads = []
        allow_slow = threading.Event()
        raw = (np.zeros((605, 12), np.int16), np.zeros((605, 28), np.float32), np.ones(605, bool))

        def actor(conn, slot):
            room_ver = None
            try:
                while True:
                    msg = conn.recv()
                    if msg[0] == 'close':
                        return
                    _, case, room_ver, _ = msg
                    meta = dict(kind='economy', phase='PREP', progress=0, timeouts=0, round=1, case_seed=case['seed'],
                                prep_decisions=0, repeat_states=0, team_lp_loss_fraction=0.0, lp=4.0, forced=0, steps=0, rejected=0)
                    conn.send(('obs_shared', slot, meta, None, raw))
                    reply = conn.recv()
                    if reply[0] == 'close':
                        return
                    self.assertEqual(reply[1], room_ver)
                    if case['seed'] == 0:
                        allow_slow.wait(timeout=5.0)
                    conn.send(('done', slot, dict(case, victory=True, rounds_passed=14, timeouts=0, hidden_cleared=False,
                                                   forced=[0] * 4, rejected=0, steps=1, repeat_states=0, team_lp_loss_fraction=0.0)))
            finally:
                conn.close()

        for slot in range(4):
            parent, child = Pipe()
            pool.conns.append(parent)
            t = threading.Thread(target=actor, args=(child, slot))
            t.start()
            threads.append(t)

        pool._read = lambda slot, descriptor: descriptor

        def fake_predict(model, batch, version, temperature, bf16, device, layout_executor=None, *, slot_versions=None, model_lock=None):
            with model_lock:
                infer_ver = pool._policy_version
            pred = {i: (('act', slot_versions[i], 0, 0, 0, 0), dict(a_type=0), 0.0, 0.0) for i in range(len(batch['slots']))}
            return pred, None, 0.001, infer_ver

        pool._predict = fake_predict

        def case_gen():
            s = 0
            while True:
                yield dict(seed=s, mode='mode_multi_normal')
                s += 1

        try:
            inf_model = SimpleNamespace(eval=lambda: None)
            pool.start_continuous(inf_model, case_gen(), version=10, temperature=1.0, training=True, device='cpu')
            eps1, res1, st1 = pool.take_batch(3, target_version=10, timeout=5.0)
            self.assertEqual(len(eps1), 3)
            self.assertTrue(all(r['seed'] != 0 for r in res1))
            self.assertEqual(st1['policy_lag_max'], 0)
            self.assertTrue(st1['one_step_lag'])

            allow_slow.set()
            eps2, res2, st2 = pool.take_batch(3, target_version=10, timeout=5.0)
            self.assertEqual(len(eps2), 3)
            self.assertIn(0, {r['seed'] for r in res2})
        finally:
            allow_slow.set()
            pool.stop_continuous()
            for conn in pool.conns:
                try:
                    conn.send(('close',))
                except (OSError, EOFError):
                    pass
            for t in threads:
                t.join(3)
                self.assertFalse(t.is_alive())
            for conn in pool.conns:
                conn.close()

    def test_sync_weights_updates_inference_model_and_records_mixed_version_lag(self):
        legacy.LearningChecks.setUpClass()
        fix = legacy.LearningChecks()
        fix.setUp()
        src_model = fix.model.cpu().eval()
        inf_model = build_inference_model(src_model, dict(performance={}), 'cpu')
        inf_model._cpu_gru_cache = ('stale', ())

        pool = make_stub_pool(workers=2, min_batch=1, batch_ms=1)
        pool.conns = []
        threads = []
        step2_ready = threading.Event()
        sync_done = threading.Event()
        raw = (np.zeros((605, 12), np.int16), np.zeros((605, 28), np.float32), np.ones(605, bool))

        def actor(conn, slot):
            try:
                while True:
                    msg = conn.recv()
                    if msg[0] == 'close':
                        return
                    _, case, room_ver, _ = msg
                    meta = dict(kind='economy', phase='PREP', progress=0, timeouts=0, round=1, case_seed=case['seed'],
                                prep_decisions=0, repeat_states=0, team_lp_loss_fraction=0.0, lp=4.0, forced=0, steps=0, rejected=0)
                    conn.send(('obs_shared', slot, meta, None, raw))
                    r1 = conn.recv()
                    if r1[0] == 'close':
                        return
                    self.assertEqual(r1[1], room_ver)
                    if slot == 0 and case['seed'] == 0:
                        step2_ready.set()
                        sync_done.wait(timeout=5.0)
                    conn.send(('obs_shared', slot, dict(meta, steps=1), None, raw))
                    r2 = conn.recv()
                    if r2[0] == 'close':
                        return
                    self.assertEqual(r2[1], room_ver)
                    conn.send(('done', slot, dict(case, victory=True, rounds_passed=14, timeouts=0, hidden_cleared=False,
                                                   forced=[0] * 4, rejected=0, steps=2, repeat_states=0, team_lp_loss_fraction=0.0)))
            finally:
                conn.close()

        for slot in range(2):
            parent, child = Pipe()
            pool.conns.append(parent)
            t = threading.Thread(target=actor, args=(child, slot))
            t.start()
            threads.append(t)

        pool._read = lambda slot, descriptor: descriptor

        def fake_predict(model, batch, version, temperature, bf16, device, layout_executor=None, *, slot_versions=None, model_lock=None):
            with model_lock:
                infer_ver = pool._policy_version
                w_val = float(next(model.parameters()).view(-1)[0])
            pred = {i: (('act', slot_versions[i], 0, 0, 0, 0), dict(a_type=0), w_val, 0.0) for i in range(len(batch['slots']))}
            return pred, None, 0.001, infer_ver

        pool._predict = fake_predict

        def case_gen():
            s = 0
            while True:
                yield dict(seed=s, mode='mode_multi_normal')
                s += 1

        try:
            pool.start_continuous(inf_model, case_gen(), version=5, temperature=1.0, training=True, device='cpu')
            self.assertTrue(step2_ready.wait(timeout=5.0))
            with torch.no_grad():
                for p in src_model.parameters():
                    p.add_(1.0)
            ms = pool.sync_weights(src_model, new_version=6, device='cpu')
            self.assertGreaterEqual(ms, 0.0)
            self.assertIsNone(inf_model._cpu_gru_cache)
            for p_inf, p_src in zip(inf_model.parameters(), src_model.parameters()):
                torch.testing.assert_close(p_inf, p_src, rtol=0, atol=0)
            sync_done.set()
            eps, res, st = pool.take_batch(2, target_version=6, timeout=5.0)
            self.assertGreaterEqual(st['mixed_version_rooms'], 1)
            self.assertIn(5, st['policy_version_counts'])
            self.assertIn(6, st['policy_version_counts'])
            self.assertGreater(st['policy_lag_max'], 0)
        finally:
            step2_ready.set()
            sync_done.set()
            pool.stop_continuous()
            for conn in pool.conns:
                try:
                    conn.send(('close',))
                except (OSError, EOFError):
                    pass
            for t in threads:
                t.join(3)
                self.assertFalse(t.is_alive())
            for conn in pool.conns:
                conn.close()

    def test_pause_resume_stop_and_exception_propagation(self):
        pool = make_stub_pool(workers=2, min_batch=1, batch_ms=1)
        pool.conns = []
        threads = []
        raw = (np.zeros((605, 12), np.int16), np.zeros((605, 28), np.float32), np.ones(605, bool))

        def actor(conn, slot):
            try:
                while True:
                    msg = conn.recv()
                    if msg[0] == 'close':
                        return
                    _, case, room_ver, _ = msg
                    meta = dict(kind='economy', phase='PREP', progress=0, timeouts=0, round=1, case_seed=case['seed'],
                                prep_decisions=0, repeat_states=0, team_lp_loss_fraction=0.0, lp=4.0, forced=0, steps=0, rejected=0)
                    conn.send(('obs_shared', slot, meta, None, raw))
                    r = conn.recv()
                    if r[0] == 'close':
                        return
                    conn.send(('done', slot, dict(case, victory=True, rounds_passed=14, timeouts=0, hidden_cleared=False,
                                                   forced=[0] * 4, rejected=0, steps=1, repeat_states=0, team_lp_loss_fraction=0.0)))
            finally:
                conn.close()

        for slot in range(2):
            parent, child = Pipe()
            pool.conns.append(parent)
            t = threading.Thread(target=actor, args=(child, slot))
            t.start()
            threads.append(t)

        pool._read = lambda slot, descriptor: descriptor
        call_n = 0

        def fake_predict(model, batch, version, temperature, bf16, device, layout_executor=None, *, slot_versions=None, model_lock=None):
            nonlocal call_n
            call_n += 1
            pred = {i: (('act', slot_versions[i], 0, 0, 0, 0), dict(a_type=0), 0.0, 0.0) for i in range(len(batch['slots']))}
            return pred, None, 0.001, version

        pool._predict = fake_predict

        def case_gen():
            s = 0
            while True:
                yield dict(seed=s, mode='mode_multi_normal')
                s += 1

        try:
            pool.start_continuous(SimpleNamespace(eval=lambda: None), case_gen(), version=1, temperature=1.0, training=True, device='cpu')
            eps1, _, _ = pool.take_batch(2, timeout=5.0)
            self.assertEqual(len(eps1), 2)
            pool.pause_continuous(timeout=5.0)
            paused_calls = call_n
            time.sleep(0.05)
            self.assertEqual(call_n, paused_calls)
            pool.resume_continuous()
            eps2, _, _ = pool.take_batch(2, timeout=5.0)
            self.assertEqual(len(eps2), 2)
            self.assertGreater(call_n, paused_calls)
        finally:
            pool.stop_continuous()
            for conn in pool.conns:
                try:
                    conn.send(('close',))
                except (OSError, EOFError):
                    pass
            for t in threads:
                t.join(3)
                self.assertFalse(t.is_alive())
            for conn in pool.conns:
                conn.close()

        # Exception propagation test
        err_pool = make_stub_pool(workers=1, min_batch=1, batch_ms=1)
        p_parent, p_child = Pipe()
        err_pool.conns = [p_parent]
        t_err = threading.Thread(target=actor, args=(p_child, 0))
        t_err.start()
        err_pool._read = lambda slot, descriptor: descriptor

        def failing_predict(*args, **kwargs):
            raise RuntimeError('injected collector boom')

        err_pool._predict = failing_predict
        try:
            err_pool.start_continuous(SimpleNamespace(eval=lambda: None), case_gen(), version=1, temperature=1.0, training=True, device='cpu')
            with self.assertRaisesRegex(RuntimeError, 'injected collector boom'):
                err_pool.take_batch(1, timeout=5.0)
        finally:
            err_pool.stop_continuous()
            try:
                p_parent.send(('close',))
            except (OSError, EOFError):
                pass
            t_err.join(3)
            p_parent.close()

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_cuda_concurrent_inference_stream_and_training_update(self):
        legacy.LearningChecks.setUpClass()
        fix = legacy.LearningChecks()
        fix.setUp()
        cfg = json.loads((Path(__file__).resolve().parents[1] / 'config' / 'ppo-60workers-one-step-lag.json').read_text())
        model = fix.model.cuda()
        from layout_rl.performance import configure_performance
        configure_performance(model, cfg)
        inf_model = build_inference_model(model, cfg, 'cuda')
        warmup_compiled_models(model, inf_model, None, cfg, 'cuda')

        pool = make_stub_pool(workers=4, min_batch=4, batch_ms=4)
        pool.copy_stream = torch.cuda.Stream(device='cuda')
        pool.inference_stream = torch.cuda.Stream(device='cuda')
        pool._inference_model = inf_model
        pool._model_lock = threading.Lock()
        pool._policy_version = 1

        from layout_rl.observation import encode_observation
        frame = fix.fixture['economy']
        raw, dec = encode_observation(frame, fix.catalog, [0] * 4, False)
        obs = [({'kind': 'economy'}, dec.mask_spec, raw)] * 4
        rngs = {i: np.random.default_rng(50 + i) for i in range(4)}

        stop_bg = threading.Event()
        bg_errors = []
        bg_iters = 0

        def bg_infer():
            nonlocal bg_iters
            try:
                while not stop_bg.is_set():
                    batch = pool._prepare([0, 1, 2, 3], obs, rngs, 'cuda')
                    pred, _, _, _ = pool._predict(inf_model, batch, 1, 1.0, True, 'cuda', slot_versions=[1] * 4, model_lock=pool._model_lock)
                    for i in range(4):
                        self.assertTrue(np.isfinite(pred[i][2]))
                        self.assertTrue(np.isfinite(pred[i][3]))
                    bg_iters += 1
            except BaseException as exc:
                bg_errors.append(exc)

        t = threading.Thread(target=bg_infer)
        t.start()
        try:
            opt, _ = make_optimizer(model, cfg)
            model.train()
            cat = torch.zeros((4, 605, 12), dtype=torch.int16, device='cuda')
            cont = torch.zeros((4, 605, 28), dtype=torch.float32, device='cuda')
            valid = torch.ones((4, 605), dtype=torch.bool, device='cuda')
            for _ in range(4):
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    h = model.encode_tokens(cat, cont, valid)
                    v = model.predict_values(h[:, 1])
                    loss = (h.float().square().mean() + v.float().square().mean())
                loss.backward()
                opt.step()
            sync_ms = pool.sync_weights(model, new_version=2, device='cuda')
            self.assertGreaterEqual(sync_ms, 0.0)
            time.sleep(0.05)
        finally:
            stop_bg.set()
            t.join(5)
            self.assertFalse(t.is_alive())

        self.assertEqual(bg_errors, [])
        self.assertGreater(bg_iters, 0)
        with pool._model_lock:
            torch.cuda.synchronize()
            for p_inf, p_src in zip(inf_model.parameters(), model.parameters()):
                torch.testing.assert_close(p_inf, p_src, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
