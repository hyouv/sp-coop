"""Unit tests for early LP penalty gating, boss damage scaling, Hard-win BC filtering, and win replay."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from layout_rl.bc_select import filter_shards
from layout_rl.experiment import validate_config
from layout_rl.geometry import get_range_geometry
from layout_rl.model import PolicyConfig, TargetPolicy
from layout_rl.repository_ppo import reweight_rooms
from layout_rl.runtime import DATA
from layout_rl.win_replay import WinReplayBuffer
from stronghold_rl.catalog import get_catalog


def _base_cfg(**overrides):
    cfg = dict(
        schema='target-layout-training/1',
        ppo_recipe='repository-normal-v1',
        initialization='bot600_bc_from_random',
        seed=123,
        model=dict(d_model=64, n_heads=4, n_layers=2, dim_ff=128, dropout=0.0),
        workers=4, min_batch=4, batch_ms=10, episodes_per_update=4,
        updates=10, schedule_total_updates=10, run_until_plateau=False,
        epochs=1, minibatch=8, microbatch=4, prepared_ppo=True,
        learning_rates=dict(actor=1e-4, adapter=1e-4, layout=1e-4, critic=2e-4),
        actor_lr_end=1e-5, critic_warmup_updates=1, critic_warmup_lr=2e-4,
        critic_lr_mult=2.0, critic_lr_min=1e-5, clip_epsilon=0.2, target_kl=0.04,
        kl_stop_mode='epoch', kl_estimator='squared_log_ratio',
        reference_coefficient=0.0, reference_anneal_updates=10,
        value_coefficient=0.5, entropy_coefficient=0.001, entropy_coefficient_end=0.0005,
        strategic_entropy_multiplier=2.0, strategic_entropy_coefficient=0.0002,
        strategic_entropy_coefficient_end=0.0001, max_grad_norm=0.5,
        gradient_clip_mode='global', weight_decay=0.0, optimizer_eps=1e-8,
        gae_lambda_intra=0.95,
        train_modes=['mode_multi_normal', 'mode_multi_hard'],
        train_probabilities=[0.5, 0.5],
        train_seed_base=1, eval_modes=['mode_multi_hard'], eval_episodes_per_mode=1,
        eval_seed=1, eval_every=10, eval_initial=False, prep_cap=20, bf16=False,
        training_temperature=1.0, evaluation_temperature=0.0, break_cycles=False,
        cuda_graphs=False, policy_backend='gpu_async',
        credit_assignment='seat_local_plus_team_reward_v2',
        local_penalty_divisor=1, own_lp_weight=0.5, minimum_available_ram_gib=1,
        reward=dict(
            prep_decision=-0.0005, round_progress=0.04, late_round_progress=0.10,
            late_round_start=7, forced_prep=-0.25, repeat_state=-0.015,
            lp_loss_fraction=-0.15, lp_loss_start_round=9, boss_damage=2.5,
            victory=1.5, failure=-1.5, hidden_clear=0.5,
            round_discount=0.97, round_gae_lambda=0.95,
        ),
        win_replay=dict(
            enabled=True, capacity=16, modes=['mode_multi_hard'],
            steps_per_update=2, batch_size=8, coefficient=0.25, min_episodes=1,
        ),
    )
    cfg.update(overrides)
    return cfg


def _make_episode(mode='mode_multi_hard', victory=False, boss_dmg=0.6):
    # Two transitions: early round 4 (loses LP) and late round 10 (loses LP, final)
    ep = [
        dict(
            kind='economy', seat=0, round=4, phase='PREP', progress=3, done=False,
            team_lp_loss_fraction=0.0, seat_lp_loss_fractions=[0.0, 0.0, 0.0, 0.0],
            timeouts=0, repeat_states=0, timeouts_by_seat=[0, 0, 0, 0], repeat_states_by_seat=[0, 0, 0, 0],
            a_type=0, old_log_prob=-0.5, value=0.0,
        ),
        dict(
            kind='economy', seat=0, round=10, phase='PREP', progress=9, done=True,
            team_lp_loss_fraction=0.25, seat_lp_loss_fractions=[0.4, 0.2, 0.2, 0.2],
            timeouts=0, repeat_states=0, timeouts_by_seat=[0, 0, 0, 0], repeat_states_by_seat=[0, 0, 0, 0],
            a_type=0, old_log_prob=-0.5, value=0.0,
        ),
    ]
    res = dict(
        mode=mode, victory=victory, rounds_passed=14 if victory else 13, hidden_cleared=0,
        boss_damage_ratio=boss_dmg,
        team_lp_loss_fraction=0.50, seat_lp_loss_fractions=[0.8, 0.4, 0.4, 0.4],
        timeouts=0, repeat_states=0, timeouts_by_seat=[0, 0, 0, 0], repeat_states_by_seat=[0, 0, 0, 0],
    )
    return ep, res


class TestHardImprovements(unittest.TestCase):
    def test_validate_config_accepts_lp_start_and_win_replay(self):
        cfg = _base_cfg()
        validate_config(cfg)
        bad = _base_cfg()
        bad['reward']['lp_loss_start_round'] = 0
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_early_lp_penalty_cancelled_and_boss_damage_scaled(self):
        cfg = _base_cfg()
        ep, res = _make_episode(victory=False, boss_dmg=0.6)
        reweight_rooms([ep], [res], cfg)
        # Transition 0: round=4, next progress=9 -> wait: progress=9 >= 9! Test pure early transition (round 4 -> progress 5)
        ep2 = [
            dict(ep[0], round=4, progress=3),
            dict(ep[1], round=5, progress=4, done=False, team_lp_loss_fraction=0.25, seat_lp_loss_fractions=[0.4, 0.2, 0.2, 0.2]),
            dict(ep[1], round=10, progress=9, done=True, team_lp_loss_fraction=0.25, seat_lp_loss_fractions=[0.4, 0.2, 0.2, 0.2]),
        ]
        reweight_rooms([ep2], [res], cfg)
        # Round 4 -> 5 is < lp_loss_start_round (9): LP penalty must be 0
        self.assertAlmostEqual(ep2[0]['reward_components']['lp'], 0.0, places=6)
        self.assertAlmostEqual(ep2[0]['reward_components']['team_lp'], 0.0, places=6)
        self.assertAlmostEqual(ep2[0]['reward_components']['own_lp'], 0.0, places=6)
        # Round 10 -> terminal (13) is >= 9: LP penalty applies
        self.assertLess(ep2[2]['reward_components']['lp'], 0.0)
        # Boss damage reward = 2.5 * 0.6 = 1.5
        self.assertAlmostEqual(ep2[2]['reward_components']['boss_damage'], 1.5, places=6)

    def test_filter_shards_hard_wins_only_and_exclude_modes(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            completed = [
                dict(modeId='mode_multi_normal', seed=1, victory=True),
                dict(modeId='mode_multi_normal', seed=2, victory=False),
                dict(modeId='mode_multi_hard', seed=3, victory=True),
                dict(modeId='mode_multi_hard', seed=4, victory=False),
                dict(modeId='mode_multi_abyss', seed=5, victory=False),
            ]
            (d / 'completed_rooms.json').write_text(json.dumps(completed), encoding='utf-8')
            shards = [dict(mode=c['modeId'], seed=c['seed'], path=f"{c['seed']}.pkl.gz", sha256='x') for c in completed]
            kept = filter_shards(d, shards, hard_wins_only=True, exclude_modes=('mode_multi_abyss',))
            self.assertEqual([(s['mode'], s['seed']) for s in kept], [
                ('mode_multi_normal', 1),
                ('mode_multi_normal', 2),
                ('mode_multi_hard', 3),
            ])

    def test_win_replay_buffer_filtering_and_persistence(self):
        buf = WinReplayBuffer(capacity=2, modes=('mode_multi_hard',), min_boss_damage=None, seed=7)
        ep_loss, res_loss = _make_episode(mode='mode_multi_hard', victory=False, boss_dmg=0.8)
        ep_norm, res_norm = _make_episode(mode='mode_multi_normal', victory=True, boss_dmg=1.0)
        ep_win1, res_win1 = _make_episode(mode='mode_multi_hard', victory=True, boss_dmg=1.0)
        ep_win2, res_win2 = _make_episode(mode='mode_multi_hard', victory=True, boss_dmg=1.0)
        ep_win3, res_win3 = _make_episode(mode='mode_multi_hard', victory=True, boss_dmg=1.0)

        rets = torch.linspace(0.0, 1.0, 10)
        extracted = buf.extract_qualified(
            [ep_loss, ep_norm, ep_win1, ep_win2, ep_win3],
            [res_loss, res_norm, res_win1, res_win2, res_win3],
            rets,
        )
        # Only the 3 Hard wins qualify
        self.assertEqual(len(extracted), 3)
        self.assertFalse(buf.dirty)
        buf.add_extracted(extracted)
        self.assertTrue(buf.dirty)
        # Bounded by capacity=2
        self.assertEqual(len(buf), 2)
        self.assertEqual(buf.total_added, 3)
        self.assertEqual(buf.num_transitions, 4)
        sampled = buf.sample(6)
        self.assertEqual(len(sampled), 6)
        self.assertTrue(all('returns' in r and 'old_log_prob' not in r for r in sampled))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'win_replay.pt'
            buf.save(p)
            self.assertFalse(buf.dirty)
            buf2 = WinReplayBuffer(capacity=2, modes=('mode_multi_hard',))
            self.assertTrue(buf2.load(p))
            self.assertFalse(buf2.dirty)
            self.assertEqual(len(buf2), 2)
            self.assertEqual(buf2.total_added, 3)

    def test_tile_occ_coverage_table_parity_and_gradient(self):
        from layout_rl.inventory_codec import BOARD_OFFSET, CONT_DIM
        catalog = get_catalog(DATA)
        geom = get_range_geometry(catalog)
        self.assertEqual(geom.coverage_table.shape, (geom.num_unique_ranges, 144, 36))
        # Self tile must always be 0.0; 3x3 neighbors at least 0.5; values in {0.0, 0.5, 1.0}
        for cell in (0, 13, 35):
            r, c = divmod(cell, 9)
            row_cov = geom.coverage_table[0, cell * 4]
            self.assertEqual(float(row_cov[cell]), 0.0)
            for nr in range(max(0, r - 1), min(4, r + 2)):
                for nc in range(max(0, c - 1), min(9, c + 2)):
                    if nr == r and nc == c:
                        continue
                    self.assertGreaterEqual(float(row_cov[nr * 9 + nc]), 0.5)
        self.assertTrue(set(np.unique(geom.coverage_table).tolist()).issubset({0.0, 0.5, 1.0}))
        # At least one entity range has attack/heal tiles set to 1.0
        self.assertEqual(float(geom.coverage_table.max()), 1.0)

        torch.manual_seed(42)
        model = TargetPolicy(catalog, PolicyConfig(d_model=32, n_heads=2, n_layers=1, dim_ff=64, dropout=0.0))
        self.assertNotIn('range_cov_table', model.state_dict())

        cat = torch.zeros((1, 5 * 121, 12), dtype=torch.long)
        cont = torch.randn((1, 5 * 121, CONT_DIM), dtype=torch.float32) * 0.1
        valid = torch.ones((1, 5 * 121), dtype=torch.bool)
        cat[:, 2, 10] = 1  # stage_id
        chess_id = next(iter(catalog.chess_meta.keys()))
        spec = {
            'deployCap': 2, 'maxStash': 0,
            'operators': [
                {'uid': 1, 'id': chess_id, 'source': BOARD_OFFSET, 'tiles': [1] * 36},
                {'uid': 2, 'id': chess_id, 'source': BOARD_OFFSET + 1, 'tiles': [1] * 36},
            ],
            'summons': [],
        }

        # 1. Even from zero-initialized layout_occ_proj (existing checkpoint state),
        #    evaluate_layout must propagate non-zero gradient to layout_occ_proj.weight.
        model.train()
        with torch.no_grad():
            out0 = model.act_layout(cat, cont, valid, [spec], [np.random.default_rng(1)], temperature=0.0, device='cpu', decode_on_cpu=False)
        ev0 = model.evaluate_layout(cat, cont, valid, out0['records'])
        model.zero_grad()
        ev0['log_prob'].sum().backward()
        self.assertIsNotNone(model.layout_occ_proj.weight.grad)
        self.assertGreater(float(model.layout_occ_proj.weight.grad.abs().max()), 0.0)

        # 2. With non-zero layout_occ_proj weights, CPU decode, tensor decode, and evaluate_layout must match.
        with torch.no_grad():
            torch.nn.init.normal_(model.layout_occ_proj.weight, std=0.2)
            torch.nn.init.normal_(model.layout_occ_proj.bias, std=0.1)
        model.eval()
        with torch.no_grad():
            out_cpu = model.act_layout(cat, cont, valid, [spec], [np.random.default_rng(7)], temperature=0.0, device='cpu', decode_on_cpu=True)
            out_tns = model.act_layout(cat, cont, valid, [spec], [np.random.default_rng(7)], temperature=0.0, device='cpu', decode_on_cpu=False)
            ev1 = model.evaluate_layout(cat, cont, valid, out_cpu['records'])
        self.assertEqual(out_cpu['records'][0]['choices'].tolist(), out_tns['records'][0]['choices'].tolist())
        self.assertAlmostEqual(float(out_cpu['log_prob'][0]), float(out_tns['log_prob'][0]), places=5)
        self.assertAlmostEqual(float(out_cpu['log_prob'][0]), float(ev1['log_prob'][0]), places=5)
        self.assertAlmostEqual(float(out_cpu['entropy'][0]), float(out_tns['entropy'][0]), places=5)

    def test_coop_20_tier_curriculum_modes(self):
        from layout_rl.runtime import WORKER
        from layout_rl.timed_client import TimedRoomClient as RoomClient
        catalog = get_catalog(DATA)
        # Verify monotonic HP scaling across tiers 1..20 and exact endpoint matches at 5/10/15/20
        prev_hp = 0.0
        for tier in range(1, 21):
            mid = f'mode_multi_{tier}'
            atk, hp, spd = catalog.enemy_scale(mid, 10)
            self.assertGreater(hp, 0.0)
            self.assertGreaterEqual(hp, prev_hp)
            prev_hp = hp
        for tier, ref in ((5, 'mode_multi_funny'), (10, 'mode_multi_normal'), (15, 'mode_multi_hard'), (20, 'mode_multi_abyss')):
            self.assertEqual(catalog.enemy_scale(f'mode_multi_{tier}', 10), catalog.enemy_scale(ref, 10))
        # Verify Hard curriculum tiers 11..14 sit strictly between normal and hard
        n_hp = catalog.enemy_scale('mode_multi_normal', 10)[1]
        h_hp = catalog.enemy_scale('mode_multi_hard', 10)[1]
        for tier in (11, 12, 13, 14):
            hp = catalog.enemy_scale(f'mode_multi_{tier}', 10)[1]
            self.assertGreater(hp, n_hp)
            self.assertLess(hp, h_hp)
        # Verify live Node engine accepts mode_multi_11 and mode_multi_13
        room = RoomClient(worker_script=WORKER)
        try:
            for mid in ('mode_multi_11', 'mode_multi_13'):
                frame = room.reset(12345, mid, 0, compact=True)
                self.assertEqual(frame['pub']['modeId'], mid)
                self.assertEqual(frame['pub']['difficulty'], 'HARD')
        finally:
            room.close()


if __name__ == '__main__':
    unittest.main()
