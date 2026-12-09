"""Bounded winning-episode replay buffer and self-imitation update for sparse-win modes."""
from collections import deque
import math
from pathlib import Path
import random
import numpy as np
import torch
from .bc_batches import AUX_KEYS, prepare_batch, evaluate_prepared, prepared_objective
from .ppo import ACTION_KEYS, MASK_KEYS

_KEEP_KEYS = (
    'kind', 'raw_observation', 'packed_observation', 'cat_ids', 'cont_feats', 'valid_mask',
    'layout', 'returns', 'bc_weight', 'mode', 'round', 'phase', 'seat',
    *ACTION_KEYS, *MASK_KEYS, *AUX_KEYS,
)


def _detach_clone(v):
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone()
    if isinstance(v, np.ndarray):
        return v.copy()
    if isinstance(v, dict):
        return {k: _detach_clone(val) for k, val in v.items()}
    if isinstance(v, tuple):
        return tuple(_detach_clone(val) for val in v)
    if isinstance(v, list):
        return [_detach_clone(val) for val in v]
    return v


def _compact_row(row, ret_val):
    out = {}
    for k in _KEEP_KEYS:
        if k not in row:
            continue
        if k == 'layout' and isinstance(row[k], dict):
            out[k] = {lk: _detach_clone(lv) for lk, lv in row[k].items() if lk != 'old_step_log_probs'}
        else:
            out[k] = _detach_clone(row[k])
    out['returns'] = float(ret_val)
    return out


class WinReplayBuffer:
    """FIFO ring buffer of winning (or optionally high-boss-damage) episodes."""

    def __init__(self, capacity=64, modes=('mode_multi_hard',), min_boss_damage=None, seed=20261209):
        self.capacity = int(capacity)
        self.modes = tuple(modes)
        self.min_boss_damage = None if min_boss_damage is None else float(min_boss_damage)
        self.episodes = deque(maxlen=self.capacity)
        self.rng = random.Random(int(seed))
        self.total_added = 0
        self._dirty = False

    @classmethod
    def from_config(cls, replay_cfg, seed=20261209):
        return cls(
            capacity=int(replay_cfg.get('capacity', 64)),
            modes=tuple(replay_cfg.get('modes', ('mode_multi_hard',))),
            min_boss_damage=replay_cfg.get('min_boss_damage'),
            seed=seed,
        )

    def __len__(self):
        return len(self.episodes)

    @property
    def num_transitions(self):
        return sum(len(ep) for ep in self.episodes)

    def qualifies(self, result):
        if result.get('mode') not in self.modes:
            return False
        if result.get('victory'):
            return True
        if self.min_boss_damage is not None:
            dmg = float(result.get('boss_damage_ratio') or 0.0)
            if dmg >= self.min_boss_damage:
                return True
        return False

    def extract_qualified(self, episodes, results, returns):
        if len(episodes) != len(results):
            raise ValueError('WinReplayBuffer episode/result length mismatch')
        extracted = []
        cursor = 0
        for ep, res in zip(episodes, results):
            n = len(ep)
            ep_rets = returns[cursor:cursor + n]
            cursor += n
            if self.qualifies(res) and n > 0:
                extracted.append([_compact_row(row, float(ep_rets[i])) for i, row in enumerate(ep)])
        return extracted

    def add_extracted(self, extracted_episodes):
        added = 0
        for ep in extracted_episodes:
            if ep:
                self.episodes.append(ep)
                added += 1
        self.total_added += added
        if added > 0:
            self._dirty = True
        return added

    @property
    def dirty(self):
        return self._dirty

    def sample(self, batch_size):
        all_rows = [row for ep in self.episodes for row in ep]
        if not all_rows:
            return []
        n = int(batch_size)
        if len(all_rows) >= n:
            return self.rng.sample(all_rows, n)
        return [self.rng.choice(all_rows) for _ in range(n)]

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix('.tmp')
        torch.save(dict(
            capacity=self.capacity,
            modes=self.modes,
            min_boss_damage=self.min_boss_damage,
            total_added=self.total_added,
            episodes=list(self.episodes),
        ), tmp)
        tmp.replace(path)
        self._dirty = False

    def load(self, path):
        path = Path(path)
        if not path.is_file():
            return False
        payload = torch.load(path, map_location='cpu', weights_only=False)
        raw_eps = payload.get('episodes', [])
        self.episodes = deque(([_detach_clone(r) for r in ep] for ep in raw_eps), maxlen=self.capacity)
        self.total_added = int(payload.get('total_added', len(self.episodes)))
        self._dirty = False
        return True


def replay_update(model, optimizer, groups, replay_buffer, cfg, device='cuda'):
    """Run bounded self-imitation (BC/NLL) steps on winning trajectories."""
    from .dist_utils import is_dist, get_world_size, all_reduce_grads
    from stronghold_rl.model import amp_autocast
    import torch.distributed as dist

    rcfg = cfg.get('win_replay') or {}
    min_eps = int(rcfg.get('min_episodes', 1))
    coef = float(rcfg.get('coefficient', 0.25))
    steps = int(rcfg.get('steps_per_update', 2))
    batch_size = int(rcfg.get('batch_size', 1024))
    aux_coef = float(rcfg.get('aux_coefficient', cfg.get('aux_coefficient', 0.25)))
    ddp = is_dist()
    world_size = get_world_size()

    base_info = dict(
        replay_buffer_episodes=len(replay_buffer),
        replay_buffer_transitions=replay_buffer.num_transitions,
        replay_total_added=replay_buffer.total_added,
        replay_steps=0,
    )
    if coef <= 0.0 or steps <= 0 or len(replay_buffer) < min_eps or replay_buffer.num_transitions == 0:
        return base_info

    local_batch = max(1, batch_size // world_size) if ddp else batch_size
    micro = max(1, min(int(cfg['microbatch']), local_batch))
    value_bins = getattr(model, 'value_bins', None)
    model.train()

    step_losses = []
    econ_nlls = []
    layout_nlls = []

    for _ in range(steps):
        rows = replay_buffer.sample(local_batch)
        n = len(rows)
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros(3, dtype=torch.float64, device=device)  # total, econ_nll, layout_nll
        finite = torch.ones((), dtype=torch.bool, device=device)
        try:
            for offset in range(0, n, micro):
                subrows = rows[offset:offset + micro]
                batch = prepare_batch(subrows)
                if str(device).startswith('cuda'):
                    from .bc_batches import map_tensors
                    batch = map_tensors(batch, lambda t: t.to(device, non_blocking=True))
                with amp_autocast(device, cfg['bf16']):
                    out = evaluate_prepared(model, batch)
                    loss, parts = prepared_objective(out, batch, value_bins=value_bins, aux_coefficient=aux_coef)
                    scaled = coef * loss
                finite = finite & torch.isfinite(scaled.detach())
                weight = len(subrows) / n
                (scaled * weight).backward()
                e_nll = parts['economy_nll'].detach() if 'economy_nll' in parts else loss.detach() * 0.0
                l_nll = parts['layout_nll'].detach() if 'layout_nll' in parts else loss.detach() * 0.0
                loss_sum += torch.stack([loss.detach(), e_nll, l_nll]).double() * weight
                del loss, scaled, out, parts, batch
            if ddp:
                all_reduce_grads(model, device)
                dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
                loss_sum.div_(world_size)
                f_int = finite.to(torch.int32)
                dist.all_reduce(f_int, op=dist.ReduceOp.MIN)
                finite = f_int.bool()
            total_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                cfg['max_grad_norm'],
                error_if_nonfinite=False,
            )
            vals = torch.cat((loss_sum, total_norm.double()[None], finite.double()[None])).cpu().tolist()
            if vals[-1] != 1.0 or not all(math.isfinite(v) for v in vals):
                raise FloatingPointError('Nonfinite win-replay loss or gradient')
            optimizer.step()
        except BaseException:
            optimizer.zero_grad(set_to_none=True)
            raise
        step_losses.append(vals[0])
        econ_nlls.append(vals[1])
        layout_nlls.append(vals[2])

    optimizer.zero_grad(set_to_none=True)
    base_info.update(
        replay_steps=len(step_losses),
        replay_loss=float(np.mean(step_losses)),
        replay_economy_nll=float(np.mean(econ_nlls)),
        replay_layout_nll=float(np.mean(layout_nlls)),
    )
    return base_info
