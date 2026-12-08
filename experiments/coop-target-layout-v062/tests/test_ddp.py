import os
import socket
import unittest
from copy import deepcopy
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from layout_rl.dist_utils import merge_rollout_stats
from layout_rl.ppo import make_optimizer
from layout_rl import repository_ppo as repo
import test_learning as legacy
import test_repository_ppo as repository


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def _ddp_worker(rank, world_size, port, use_cuda, out_dir):
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = str(port)
    os.environ['RANK'] = str(rank)
    os.environ['LOCAL_RANK'] = str(rank)
    os.environ['WORLD_SIZE'] = str(world_size)
    device = f'cuda:{rank}' if use_cuda else 'cpu'
    if use_cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group(backend='nccl' if use_cuda else 'gloo', rank=rank, world_size=world_size)
    try:
        legacy.LearningChecks.setUpClass()
        f, rows, cfg = repository.RepositoryLearningChecks().fixture()
        cfg = dict(cfg, minibatch=4, microbatch=2, epochs=2, bf16=use_cuda, target_kl=100.)
        model = f.model.to(device)
        reference = deepcopy(model).requires_grad_(False)
        opt, groups = make_optimizer(model, cfg)
        cfg = repo.configure_update(model, opt, cfg, 6)
        torch.manual_seed(1234 + rank)
        eps = [deepcopy(rows) for _ in range(2)]
        summary = repo.update(model, opt, groups, eps, cfg, device, reference=reference)
        state = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
        torch.save((summary, state), os.path.join(out_dir, f'rank{rank}.pt'))
    finally:
        dist.destroy_process_group()


class DDPTests(unittest.TestCase):
    def test_merge_rollout_stats(self):
        s0 = dict(episodes=120, requested_episodes=120, wins=40, avg_rounds=11.0, forced=1, rejected=5,
                  actions=48000, elapsed_sec=100.0, avg_batch=30.0, inference_sec=60.0, sim_errors=0,
                  replacement_rooms=0, selection_eligible=True, peak_pending_batches=2,
                  peak_ready_observations=35, engine_patch_hits=0, observation_raw_gib=4.5,
                  observation_stored_gib=4.5, layout=dict(attempts=100, complete=100, blocked=0, fallbacks=0, engine_moves=500, empty_ready=1))
        s1 = dict(s0, wins=50, avg_rounds=12.0, actions=50000, elapsed_sec=110.0, avg_batch=25.0,
                  layout=dict(attempts=110, complete=110, blocked=0, fallbacks=0, engine_moves=550, empty_ready=2))
        m = merge_rollout_stats([s0, s1])
        self.assertEqual(m['episodes'], 240)
        self.assertEqual(m['wins'], 90)
        self.assertAlmostEqual(m['avg_rounds'], 11.5)
        self.assertEqual(m['actions'], 98000)
        self.assertAlmostEqual(m['elapsed_sec'], 110.0)
        self.assertAlmostEqual(m['actions_per_sec'], 98000 / 110.0)
        self.assertEqual(m['layout']['attempts'], 210)
        self.assertEqual(m['world_size'], 2)

    def _run_2proc(self, use_cuda):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            port = _free_port()
            mp.spawn(_ddp_worker, args=(2, port, use_cuda, tmp), nprocs=2, join=True)
            s0, st0 = torch.load(os.path.join(tmp, 'rank0.pt'), map_location='cpu', weights_only=False)
            s1, st1 = torch.load(os.path.join(tmp, 'rank1.pt'), map_location='cpu', weights_only=False)
            return s0, st0, s1, st1

    def test_2proc_gloo_ppo_weights_stay_identical(self):
        s0, st0, s1, st1 = self._run_2proc(use_cuda=False)
        self.assertAlmostEqual(s0['loss'], s1['loss'], places=6)
        self.assertAlmostEqual(s0['kl'], s1['kl'], places=6)
        self.assertEqual(s0['transitions'], s1['transitions'])
        for k in st0:
            torch.testing.assert_close(st0[k], st1[k], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2, '2 CUDA GPUs required')
    def test_2proc_nccl_ppo_weights_stay_identical(self):
        s0, st0, s1, st1 = self._run_2proc(use_cuda=True)
        self.assertAlmostEqual(s0['loss'], s1['loss'], places=5)
        self.assertAlmostEqual(s0['kl'], s1['kl'], places=5)
        self.assertEqual(s0['transitions'], s1['transitions'])
        for k in st0:
            torch.testing.assert_close(st0[k], st1[k], rtol=1e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
