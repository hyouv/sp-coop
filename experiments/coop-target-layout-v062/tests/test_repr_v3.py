"""Unit tests for v3 representation upgrades (geometry, growth/detail obs, cross-seat, distributional critic & aux heads)."""
import unittest
import numpy as np
import torch

from layout_rl.runtime import DATA
from layout_rl.geometry import get_range_geometry, rotate_offset
from layout_rl.distributional import VALUE_BINS, VALUE_MIN, VALUE_MAX, two_hot_targets, two_hot_loss, expected_value, auxiliary_loss
from layout_rl.inventory_codec import CONT_DIM, BOARD_OFFSET
from layout_rl.model import TargetPolicy, PolicyConfig
from layout_rl.bc_batches import prepare_batch, evaluate_prepared, prepared_objective
from stronghold_rl.catalog import get_catalog


class ReprV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = get_catalog(DATA)

    def test_rotate_offset_matches_engine(self):
        # RIGHT(0), UP(1), LEFT(2), DOWN(3)
        self.assertEqual(rotate_offset(1, 2, 0), (1, 2))
        self.assertEqual(rotate_offset(1, 2, 1), (2, -1))
        self.assertEqual(rotate_offset(1, 2, 2), (-1, -2))
        self.assertEqual(rotate_offset(1, 2, 3), (-2, 1))

    def test_range_geometry_table_is_compact_and_nonzero(self):
        geom = get_range_geometry(self.catalog)
        self.assertEqual(geom.table.shape[0], self.catalog.num_stages)
        self.assertEqual(geom.table.shape[1], 2)
        self.assertEqual(geom.table.shape[3:], (144, 6))
        self.assertGreater(geom.num_unique_ranges, 5)
        self.assertGreater(float(geom.table.max()), 0.0)
        self.assertTrue(np.isfinite(geom.table).all())

    def test_two_hot_distributional_value_exact_expectation(self):
        bins = torch.linspace(VALUE_MIN, VALUE_MAX, VALUE_BINS)
        vals = torch.tensor([-3.25, -1.0, 0.0, 1.37, 3.9])
        probs = two_hot_targets(vals, bins)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones_like(vals), atol=1e-6))
        recon = (probs * bins).sum(dim=-1)
        self.assertTrue(torch.allclose(recon, vals, atol=1e-5))
        logits = torch.zeros(len(vals), VALUE_BINS)
        self.assertTrue(torch.allclose(expected_value(logits, bins), torch.zeros_like(vals), atol=1e-6))
        loss = two_hot_loss(logits, vals, bins)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss), 0.0)

    def test_auxiliary_loss_finite_and_differentiable(self):
        aux_raw = torch.randn(8, 4, requires_grad=True)
        targets = {
            'aux_victory': torch.tensor([1., 0., 1., 0., 1., 0., 1., 0.]),
            'aux_rounds': torch.linspace(0.1, 1.0, 8),
            'aux_boss_dmg': torch.linspace(0.0, 1.0, 8),
            'aux_next_lp_loss': torch.linspace(0.0, 0.5, 8),
        }
        loss, parts = auxiliary_loss(aux_raw, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(aux_raw.grad)
        self.assertGreater(float(aux_raw.grad.abs().max()), 0.0)
        self.assertIn('aux_victory_acc', parts)

    def test_target_policy_shared_backbone_gradients_and_layout_cpu_gpu_parity(self):
        cfg = PolicyConfig(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.0)
        model = TargetPolicy(self.catalog, cfg)
        model.randomize_all()
        b, n = 2, 121
        cat = torch.zeros((b, 5 * n, 12), dtype=torch.long)
        cont = torch.randn((b, 5 * n, CONT_DIM), dtype=torch.float32) * 0.1
        valid = torch.ones((b, 5 * n), dtype=torch.bool)
        cat[:, 2, 10] = 1  # stage_id

        # Full stage: distributional value + aux gradients reach backbone & cross_seat & mid_layer
        model.configure_trainable('full')
        model.zero_grad(set_to_none=True)
        h = model.encode_tokens(cat, cont, valid, compute_value=True)
        v_logits = model.predict_value_logits()
        aux_raw = model.predict_aux(h[:, 1])
        loss = two_hot_loss(v_logits, torch.tensor([1.0, -0.5]), model.value_bins) + 0.25 * auxiliary_loss(
            aux_raw,
            {'aux_victory': torch.tensor([1., 0.]), 'aux_rounds': torch.tensor([1., 0.5]),
             'aux_boss_dmg': torch.tensor([1., 0.2]), 'aux_next_lp_loss': torch.tensor([0., 0.1])},
        )[0]
        loss.backward()
        params = dict(model.named_parameters())
        for key in (
            'encoder.layers.0.self_attn.in_proj_weight',
            'team_encoder.cross_seat.layers.0.self_attn.in_proj_weight',
            'team_mid_out.weight',
            'critic_encoder.cross_seat.layers.0.self_attn.in_proj_weight',
            'critic_own_proj.0.weight',
            'critic_head.2.weight',
            'aux_head.2.weight',
        ):
            self.assertIsNotNone(params[key].grad, key)
            self.assertGreater(float(params[key].grad.abs().max()), 0.0, key)

        # Layout CPU decode vs direct evaluate_layout parity
        model.eval()
        chess_id = next(iter(self.catalog.chess_meta.keys()))
        spec = {
            'deployCap': 2, 'maxStash': 2,
            'operators': [
                {'uid': 1, 'id': chess_id, 'source': BOARD_OFFSET, 'tiles': [1] * 36},
                {'uid': 2, 'id': chess_id, 'source': BOARD_OFFSET + 1, 'tiles': [1] * 36},
            ],
            'summons': [],
        }
        with torch.no_grad():
            h_eval = model.encode_tokens(cat[:1], cont[:1], valid[:1], compute_value=True)
            v_eval = model.predict_values(h_eval[:, 1]).clone()
            prep = model.prepare_layout_cpu([spec], encoded=(h_eval, v_eval), cat=cat[:1], cont=cont[:1], device='cpu', bf16=False)
            out_cpu = model.decode_layout_cpu([spec], [np.random.default_rng(7)], prep, temperature=1.0)
            ev = model.evaluate_layout(cat[:1], cont[:1], valid[:1], out_cpu['records'])
        self.assertAlmostEqual(float(out_cpu['log_prob'][0]), float(ev['log_prob'][0]), places=4)


if __name__ == '__main__':
    unittest.main()
