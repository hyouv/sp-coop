"""Lightweight torch.distributed (torchrun) helpers for multi-process Rollout + DDP PPO.

When launched normally (WORLD_SIZE=1 or unset), all helpers are zero-overhead no-ops.
"""
from __future__ import annotations

from datetime import timedelta
import os
import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def init_distributed(device: str = 'cuda') -> tuple[int, int, int, str]:
    """Initialize torch.distributed if launched under torchrun (WORLD_SIZE > 1).

    Returns (rank, local_rank, world_size, resolved_device).
    """
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if world_size <= 1:
        return 0, 0, 1, device
    use_cuda = str(device).startswith('cuda') and torch.cuda.is_available()
    backend = 'nccl' if use_cuda else 'gloo'
    if use_cuda:
        torch.cuda.set_device(local_rank)
        resolved = f'cuda:{local_rank}'
    else:
        resolved = 'cpu'
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    return rank, local_rank, world_size, resolved


def destroy_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if is_dist():
        dist.barrier()


def broadcast_model(model: torch.nn.Module, src: int = 0) -> None:
    if not is_dist():
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=src)
        for b in model.buffers():
            dist.broadcast(b.data, src=src)


def all_reduce_scalar(value: float | int, op: str = 'sum', device: str | torch.device = 'cpu') -> float:
    if not is_dist():
        return float(value)
    t = torch.tensor([float(value)], dtype=torch.float64, device=device)
    reduce_op = {
        'sum': dist.ReduceOp.SUM,
        'min': dist.ReduceOp.MIN,
        'max': dist.ReduceOp.MAX,
    }[op]
    dist.all_reduce(t, op=reduce_op)
    return float(t.item())


def broadcast_bool(flag: bool, src: int = 0, device: str | torch.device = 'cpu') -> bool:
    if not is_dist():
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.broadcast(t, src=src)
    return bool(t.item())


def all_gather_object(obj):
    if not is_dist():
        return [obj]
    gathered = [None for _ in range(get_world_size())]
    dist.all_gather_object(gathered, obj)
    return gathered


def all_reduce_grads(model: torch.nn.Module, device: str | torch.device) -> None:
    """Fused single-call AllReduce over all trainable parameter gradients."""
    if not is_dist():
        return
    world_size = get_world_size()
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return
    # Track which parameters received gradients on at least one rank so unused
    # parameters stay grad=None (preserving exact AdamW weight-decay semantics).
    has_grad = torch.tensor([1 if p.grad is not None else 0 for p in params], dtype=torch.int32, device=device)
    dist.all_reduce(has_grad, op=dist.ReduceOp.MAX)
    active_params = [p for p, flag in zip(params, has_grad.tolist()) if flag]
    if not active_params:
        return
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in active_params]
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat.div_(world_size)
    for p, g in zip(active_params, torch._utils._unflatten_dense_tensors(flat, grads)):
        if p.grad is None:
            p.grad = g.clone()
        else:
            p.grad.copy_(g)


def merge_rollout_stats(stats_list: list[dict]) -> dict:
    """Merge per-rank rollout stats dicts into one global stats dict."""
    if len(stats_list) == 1:
        return stats_list[0]
    first = stats_list[0]
    episodes = sum(s['episodes'] for s in stats_list)
    requested = sum(s.get('requested_episodes', s['episodes']) for s in stats_list)
    wins = sum(s['wins'] for s in stats_list)
    actions = sum(s['actions'] for s in stats_list)
    elapsed = max(s['elapsed_sec'] for s in stats_list)
    total_batches = sum(s['actions'] / max(1e-9, s['avg_batch']) for s in stats_list if s['actions'] > 0)
    merged = dict(first)
    merged.update(
        episodes=episodes,
        requested_episodes=requested,
        wins=wins,
        win_rate=wins / max(1, requested),
        avg_rounds=sum(s['avg_rounds'] * s['episodes'] for s in stats_list) / max(1, episodes),
        forced=sum(s['forced'] for s in stats_list),
        rejected=sum(s['rejected'] for s in stats_list),
        actions=actions,
        elapsed_sec=elapsed,
        avg_batch=actions / max(1.0, total_batches),
        inference_sec=sum(s['inference_sec'] for s in stats_list),
        sim_errors=sum(s['sim_errors'] for s in stats_list),
        replacement_rooms=sum(s['replacement_rooms'] for s in stats_list),
        selection_eligible=all(s.get('selection_eligible', True) for s in stats_list),
        peak_pending_batches=max(s.get('peak_pending_batches', 0) for s in stats_list),
        peak_ready_observations=max(s.get('peak_ready_observations', 0) for s in stats_list),
        engine_patch_hits=sum(s.get('engine_patch_hits', 0) for s in stats_list),
        actions_per_sec=actions / max(1e-9, elapsed),
        observation_raw_gib=sum(s.get('observation_raw_gib', 0.0) for s in stats_list),
        observation_stored_gib=sum(s.get('observation_stored_gib', 0.0) for s in stats_list),
        world_size=len(stats_list),
    )
    if 'layout' in first and isinstance(first['layout'], dict):
        merged['layout'] = {k: sum(s.get('layout', {}).get(k, 0) for s in stats_list) for k in first['layout']}
    return merged
