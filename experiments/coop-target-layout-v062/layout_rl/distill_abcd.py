"""Dual-GPU streaming multi-teacher distillation (GPU 0 teachers -> GPU 1 student).

For each paired seed wave on GPU 0:
  - All 4 frozen solo teachers (A, B, C, D) play the exact same seeds (unbanned).
  - BAND_DRAFT supervision: only the highest-PPO-score WINNING teacher's BAND_DRAFT step
    enters `buf_draft`.
  - In-game supervision (phase != BAND_DRAFT): every WINNING teacher's full trajectory
    (economy + layout) enters its own per-teacher ring buffer (`buf_A`, `buf_B`, `buf_C`, `buf_D`).

On GPU 1:
  - Draws strictly balanced minibatches (25% A + 25% B + 25% C + 25% D) from the 4 in-game
    buffers plus a dedicated `buf_draft` batch for opening strategy selection.
  - Computes full masked Soft-KL over economy sub-heads, layout per-operator steps,
    51-bin distributional value logits, and MSE on auxiliary predictions against frozen
    bf16 teacher copies on GPU 1.
  - Periodically evaluates the student on GPU 0 and saves standard `checkpoint.save`
    checkpoints (`last.pt`, `best.pt`) directly compatible with PPO warm-restart.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import random
import threading
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .runtime import ROOT, DATA
from .checkpoint import load, save
from .gpu_pool import AsyncGPUPool
from .inventory_codec import NO_ARG, NUM_SUB_OPTS, POLICY_CLS_IDX, TYPE_EQUIP, VALUE_CLS_IDX
from .model import STASH, _fp32_layout_ctx
from .observation import pack_observations, pad_pointer_mask
from .ppo import ACTION_KEYS, MASK_KEYS, make_optimizer
from .repository_ppo import progress_reward
from .rollout_storage import pack_rollout_observation, row_observation
from stronghold_rl.catalog import get_catalog
from stronghold_rl.model import amp_autocast


def ppo_episode_score(result: dict[str, Any], rw: dict[str, Any]) -> float:
    """Exact closed-form undiscounted PPO episode reward matching repository_ppo.py."""
    prog = progress_reward(0, min(14, int(result["rounds_passed"])), rw)
    prep = float(rw["prep_decision"]) * int(result.get("prep_decisions", 0))
    forced = float(rw["forced_prep"]) * int(result.get("timeouts", 0))
    rep = float(rw["repeat_state"]) * int(result.get("repeat_states", 0))
    lp = float(rw["lp_loss_fraction"]) * float(result.get("team_lp_loss_fraction", 0.0))
    bd = max(0.0, min(1.0, float(result.get("boss_damage_ratio") or 0.0)))
    boss = float(rw.get("boss_damage", 0.0)) * bd
    term = float(rw["victory"]) if result.get("victory") else float(rw["failure"])
    hid = float(rw["hidden_clear"]) * int(result.get("hidden_cleared", 0))
    return prog + prep + forced + rep + lp + boss + term + hid


def compact_distill_row(row: dict[str, Any], teacher_id: int) -> dict[str, Any]:
    """Store compact uncompressed CPU tensors for zero-decompress O(1) ring-buffer sampling."""
    cat, cont, valid = row_observation(row)
    item: dict[str, Any] = {
        "kind": row["kind"],
        "phase": row.get("phase", "PREP"),
        "teacher_id": teacher_id,
        "obs": (
            torch.as_tensor(cat, dtype=torch.int16).cpu().contiguous(),
            torch.as_tensor(cont, dtype=torch.float16).cpu().contiguous(),
            torch.as_tensor(valid, dtype=torch.bool).cpu().contiguous(),
        ),
    }
    if row["kind"] == "layout":
        rec = row["layout"]
        item["layout"] = {
            "choices": list(rec["choices"]),
            "source": list(rec["source"]),
            "entity": list(rec["entity"]),
            "kind": list(rec["kind"]),
            "masks": [m.to(torch.bool).cpu() for m in rec["masks"]],
        }
    else:
        for k in ACTION_KEYS:
            item[k] = int(row[k])
        for k in MASK_KEYS:
            v = row[k]
            item[k] = v.to(torch.bool).cpu() if torch.is_tensor(v) else bool(v)
    return item


class RingBuffer:
    """Thread-safe O(1) fixed-capacity circular buffer with O(k) uniform random sampling."""

    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self._buf: list[dict[str, Any]] = []
        self._pos = 0
        self._lock = threading.Lock()
        self.total_added = 0

    def extend(self, items: list[dict[str, Any]]) -> None:
        if not items:
            return
        with self._lock:
            cap = self.capacity
            buf = self._buf
            for item in items:
                if len(buf) < cap:
                    buf.append(item)
                else:
                    buf[self._pos] = item
                    self._pos = (self._pos + 1) % cap
            self.total_added += len(items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def sample(self, k: int, rng: random.Random) -> list[dict[str, Any]]:
        with self._lock:
            n = len(self._buf)
            if n == 0:
                return []
            if n >= k:
                return [self._buf[i] for i in rng.sample(range(n), k)]
            return [self._buf[rng.randrange(n)] for _ in range(k)]


def _masked_kl(
    t_logits: torch.Tensor,
    s_logits: torch.Tensor,
    mask: torch.Tensor,
    active: torch.Tensor | None = None,
    temp: float = 1.0,
) -> torch.Tensor:
    """Per-sample masked KL(p_teacher || p_student) * temp^2, shape `[B]`."""
    t32 = (t_logits.float() / temp).masked_fill(~mask, -1e9)
    s32 = (s_logits.float() / temp).masked_fill(~mask, -1e9)
    t_logp = F.log_softmax(t32, dim=-1)
    s_logp = F.log_softmax(s32, dim=-1)
    t_prob = t_logp.exp().masked_fill(~mask, 0.0)
    kl = (t_prob * (t_logp - s_logp)).masked_fill(~mask, 0.0).sum(dim=-1) * (temp * temp)
    if active is not None:
        kl = kl * active.to(kl.dtype)
    return kl


def _row_obs(r: dict[str, Any]):
    return r["obs"] if "obs" in r else row_observation(r)


def _group_by_teacher(rows: list[dict[str, Any]], n_teachers: int) -> tuple[list[dict[str, Any]], list[tuple[int, int, int]]]:
    grouped: list[dict[str, Any]] = []
    slices: list[tuple[int, int, int]] = []
    for tid in range(n_teachers):
        s = len(grouped)
        for r in rows:
            if r["teacher_id"] == tid:
                grouped.append(r)
        if len(grouped) > s:
            slices.append((tid, s, len(grouped)))
    return grouped, slices


def _collate_economy_cpu(rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    obs = [_row_obs(r) for r in rows]
    cat, cont, valid = pack_observations(obs)
    n = cat.shape[1] // 5
    tensors: dict[str, torch.Tensor] = {
        "cat_ids": cat.to(dtype=torch.long),
        "cont_feats": cont,
        "valid_mask": valid,
    }
    for k in MASK_KEYS:
        if k in ("src_mask", "tgt_mask"):
            val = torch.stack([pad_pointer_mask(r[k], n) for r in rows])
        elif k in ("type_mask", "band_mask", "opt_mask"):
            val = torch.stack([r[k] for r in rows])
        else:
            val = torch.tensor([bool(r[k]) for r in rows], dtype=torch.bool)
        tensors[k] = val
    for k in ACTION_KEYS:
        tensors[k] = torch.tensor([int(r[k]) for r in rows], dtype=torch.long)
    return tensors


def _prepare_batch_cpu(
    ingame_rows: list[dict[str, Any]],
    draft_rows: list[dict[str, Any]],
    n_teachers: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    econ_raw = [r for r in ingame_rows if r["kind"] == "economy"]
    if econ_raw:
        econ_rows, econ_slices = _group_by_teacher(econ_raw, n_teachers)
        out["econ"] = (_collate_economy_cpu(econ_rows), econ_slices, len(econ_rows))
    lay_raw = [r for r in ingame_rows if r["kind"] == "layout" and len(r["layout"]["choices"]) > 0]
    if lay_raw:
        lay_rows, lay_slices = _group_by_teacher(lay_raw, n_teachers)
        cat, cont, valid = pack_observations([_row_obs(r) for r in lay_rows])
        recs = [r["layout"] for r in lay_rows]
        lengths = torch.tensor([len(r["choices"]) for r in recs], dtype=torch.float32).clamp_min(1.0)
        out["lay"] = (cat.to(dtype=torch.long), cont, valid, recs, lengths, lay_slices, len(lay_rows))
    if draft_rows:
        d_rows, d_slices = _group_by_teacher(draft_rows, n_teachers)
        out["draft"] = (_collate_economy_cpu(d_rows), d_slices, len(d_rows))
    return out


def _forward_economy_logits(model, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Compute masked-ready logits for all economy sub-heads plus value_logits and aux."""
    h = model.encode_tokens(tensors["cat_ids"], tensors["cont_feats"], tensors["valid_mask"])
    val_logits = model.predict_value_logits()
    aux_raw = model.predict_aux(h[:, VALUE_CLS_IDX])
    B, N = h.shape[:2]
    ar = torch.arange(B, device=h.device)
    g_pol = h[:, POLICY_CLS_IDX]
    a_type = tensors["a_type"]
    a_src = tensors["a_src"]
    a_tgt = tensors["a_tgt"]

    type_logits = model.type_head(g_pol)
    ctx1 = model.src_ctx_proj(torch.cat([g_pol, model.type_emb(a_type)], dim=-1))
    src_keys = model.src_key_proj(h)
    src_logits = torch.einsum("bd,bnd->bn", ctx1, src_keys) * model._scale
    band_logits = model.band_head(ctx1)

    safe_src = a_src.clamp(min=0, max=N - 1)
    src_h = h[ar, safe_src]
    ctx2 = model.tgt_ctx_proj(torch.cat([ctx1, src_h], dim=-1))
    tgt_keys = model.tgt_key_proj(h)
    tgt_logits = torch.einsum("bd,bnd->bn", ctx2, tgt_keys) * model._scale

    safe_tgt = a_tgt.clamp(min=0, max=N - 1)
    tgt_h = h[ar, safe_tgt]
    ctx3 = model.opt_ctx_proj(torch.cat([ctx2, tgt_h], dim=-1))
    is_equip = (a_type == TYPE_EQUIP).unsqueeze(-1)
    opt_logits = torch.where(is_equip, model.replace_head(ctx3), model.dir_head(ctx3))

    return {
        "type_logits": type_logits,
        "src_logits": src_logits,
        "band_logits": band_logits,
        "tgt_logits": tgt_logits,
        "opt_logits": opt_logits,
        "val_logits": val_logits,
        "aux_raw": aux_raw,
    }


def _forward_layout_logits(
    model,
    cat: torch.Tensor,
    cont: torch.Tensor,
    valid: torch.Tensor,
    records: list[dict[str, Any]],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Compute per-step `[B, 145]` layout logits + masks + active flags, plus value_logits and aux."""
    h = model.encode_tokens(cat, cont, valid)
    val_logits = model.predict_value_logits()
    aux_raw = model.predict_aux(h[:, VALUE_CLS_IDX])
    steps_out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with _fp32_layout_ctx(h):
        h32 = h.float()
        keys, hidden = model._layout_context(h32)
        device = h.device
        b = len(records)
        stage_idx, is_boss = model._layout_stage_boss(cat, cont)
        tile_occ = torch.zeros((b, 36, model.layout_width), dtype=keys.dtype, device=device)
        lengths = [len(r["choices"]) for r in records]
        ar = torch.arange(b, device=device)
        for step in range(max(lengths, default=0)):
            active = torch.tensor([step < n for n in lengths], dtype=torch.bool, device=device)
            fields = {
                k: torch.tensor(
                    [int(r[k][step]) if step < lengths[i] else (STASH if k == "choices" else 0) for i, r in enumerate(records)],
                    dtype=torch.long,
                    device=device,
                )
                for k in ("source", "entity", "kind", "choices")
            }
            mask = torch.zeros((b, 145), dtype=torch.bool, device=device)
            mask[:, STASH] = True
            for i, r in enumerate(records):
                if step < lengths[i]:
                    mask[i] = r["masks"][step].to(device=device, non_blocking=True)
            unit = model.layout_unit(
                h32[ar, fields["source"]] + model.entity_emb(fields["entity"]) + model.layout_kind(fields["kind"])
            )
            r_idx = model.entity_range_idx[fields["entity"]]
            geom_step = model.range_geom_table[stage_idx, is_boss, r_idx]
            logits = model._layout_step_logits(torch.tanh(unit + hidden), keys, tile_occ, geom_step)
            steps_out.append((logits, mask, active))
            hidden, tile_occ = model._layout_step_update(
                unit, fields["choices"], active, keys, hidden, tile_occ, geom_step, r_idx
            )
    return steps_out, val_logits, aux_raw


def compute_distill_loss_prepared(
    student,
    teachers: list[Any],
    prepared: dict[str, Any],
    *,
    device: str,
    bf16: bool,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Soft-KL distillation loss with 1 batched student forward per head group."""
    kl_temp = float(cfg.get("kl_temperature", 1.0))
    draft_w = float(cfg.get("draft_loss_weight", 1.0))
    layout_w = float(cfg.get("layout_loss_weight", 1.0))
    val_w = float(cfg.get("value_loss_weight", 0.5))
    aux_w = float(cfg.get("aux_loss_weight", 0.25))
    draft_ce_mix = float(cfg.get("draft_ce_mix", 0.1))

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    metrics: dict[str, float] = {}

    # 1. In-game economy rows (1 batched student forward + per-teacher frozen forwards on slices)
    if "econ" in prepared:
        cpu_t, econ_slices, n_econ = prepared["econ"]
        tensors = {k: v.to(device=device, non_blocking=True) for k, v in cpu_t.items()}
        with amp_autocast(device, bf16):
            s_out = _forward_economy_logits(student, tensors)
        econ_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        val_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        aux_mse_sum = torch.zeros((), device=device, dtype=torch.float32)
        for tid, s, e in econ_slices:
            sub_t = {k: v[s:e] for k, v in tensors.items()}
            with torch.no_grad(), amp_autocast(device, bf16):
                t_out = _forward_economy_logits(teachers[tid], sub_t)
            kl_sample = (
                _masked_kl(t_out["type_logits"], s_out["type_logits"][s:e], sub_t["type_mask"], temp=kl_temp)
                + _masked_kl(t_out["src_logits"], s_out["src_logits"][s:e], sub_t["src_mask"], sub_t["has_src"], temp=kl_temp)
                + _masked_kl(t_out["band_logits"], s_out["band_logits"][s:e], sub_t["band_mask"], sub_t["has_band"], temp=kl_temp)
                + _masked_kl(t_out["tgt_logits"], s_out["tgt_logits"][s:e], sub_t["tgt_mask"], sub_t["has_tgt"], temp=kl_temp)
                + _masked_kl(t_out["opt_logits"], s_out["opt_logits"][s:e], sub_t["opt_mask"], sub_t["has_opt"], temp=kl_temp)
            )
            econ_kl_sum = econ_kl_sum + kl_sample.sum()
            t_v = F.log_softmax(t_out["val_logits"].float(), dim=-1)
            s_v = F.log_softmax(s_out["val_logits"][s:e].float(), dim=-1)
            val_kl_sum = val_kl_sum + (t_v.exp() * (t_v - s_v)).sum(dim=-1).sum()
            aux_mse_sum = aux_mse_sum + F.mse_loss(s_out["aux_raw"][s:e].float(), t_out["aux_raw"].float(), reduction="sum") / 4.0
        econ_kl = econ_kl_sum / n_econ
        val_kl = val_kl_sum / n_econ
        aux_mse = aux_mse_sum / n_econ
        total_loss = total_loss + econ_kl + val_w * val_kl + aux_w * aux_mse
        metrics["econ_kl"] = econ_kl.detach()
        metrics["val_kl"] = val_kl.detach()
        metrics["aux_mse"] = aux_mse.detach()

    # 2. In-game layout rows (1 batched student forward + per-teacher frozen forwards on slices)
    if "lay" in prepared:
        cat_c, cont_c, valid_c, recs, lengths_c, lay_slices, n_lay = prepared["lay"]
        cat = cat_c.to(device=device, non_blocking=True)
        cont = cont_c.to(device=device, non_blocking=True)
        valid = valid_c.to(device=device, non_blocking=True)
        lengths = lengths_c.to(device=device, non_blocking=True)
        with amp_autocast(device, bf16):
            s_steps, s_val_logits, _ = _forward_layout_logits(student, cat, cont, valid, recs)
        lay_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        lay_val_sum = torch.zeros((), device=device, dtype=torch.float32)
        for tid, s, e in lay_slices:
            with torch.no_grad(), amp_autocast(device, bf16):
                t_steps, t_val_logits, _ = _forward_layout_logits(teachers[tid], cat[s:e], cont[s:e], valid[s:e], recs[s:e])
            per_ep_kl = torch.zeros(e - s, device=device, dtype=torch.float32)
            for (t_log, mask, active), (s_log, _, _) in zip(t_steps, s_steps):
                per_ep_kl = per_ep_kl + _masked_kl(t_log, s_log[s:e], mask, active, temp=kl_temp)
            lay_kl_sum = lay_kl_sum + (per_ep_kl / lengths[s:e]).sum()
            t_v = F.log_softmax(t_val_logits.float(), dim=-1)
            s_v = F.log_softmax(s_val_logits[s:e].float(), dim=-1)
            lay_val_sum = lay_val_sum + (t_v.exp() * (t_v - s_v)).sum(dim=-1).sum()
        lay_kl = lay_kl_sum / n_lay
        lay_val_kl = lay_val_sum / n_lay
        total_loss = total_loss + layout_w * lay_kl + 0.5 * val_w * lay_val_kl
        metrics["lay_kl"] = lay_kl.detach()

    # 3. BAND_DRAFT rows (1 batched student forward + per-teacher frozen forwards on slices)
    if "draft" in prepared:
        cpu_d, d_slices, n_draft = prepared["draft"]
        tensors = {k: v.to(device=device, non_blocking=True) for k, v in cpu_d.items()}
        with amp_autocast(device, bf16):
            s_out = _forward_economy_logits(student, tensors)
        draft_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        draft_ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        for tid, s, e in d_slices:
            sub_t = {k: v[s:e] for k, v in tensors.items()}
            with torch.no_grad(), amp_autocast(device, bf16):
                t_out = _forward_economy_logits(teachers[tid], sub_t)
            draft_kl_sum = draft_kl_sum + _masked_kl(
                t_out["band_logits"], s_out["band_logits"][s:e], sub_t["band_mask"], sub_t["has_band"], temp=kl_temp
            ).sum()
            if draft_ce_mix > 0.0:
                s_logp = F.log_softmax(s_out["band_logits"][s:e].float().masked_fill(~sub_t["band_mask"], -1e9), dim=-1)
                ar = torch.arange(e - s, device=device)
                safe_band = sub_t["a_src"].clamp(min=0, max=s_logp.shape[1] - 1)
                draft_ce_sum = draft_ce_sum + (-s_logp[ar, safe_band] * sub_t["has_band"].float()).sum()
        draft_kl = draft_kl_sum / n_draft
        draft_ce = draft_ce_sum / n_draft
        total_loss = total_loss + draft_w * ((1.0 - draft_ce_mix) * draft_kl + draft_ce_mix * draft_ce)
        metrics["draft_kl"] = draft_kl.detach()
        if draft_ce_mix > 0.0:
            metrics["draft_ce"] = draft_ce.detach()

    metrics["loss"] = total_loss.detach()
    return total_loss, metrics

def run_validation(
    pool: AsyncGPUPool,
    student_eval,
    student_state: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    device: str,
    band_names: dict[str, str],
) -> dict[str, Any]:
    """Run unbanned solo validation on GPU 0 using the latest student weights."""
    student_eval.load_state_dict({k: v.to(device) for k, v in student_state.items()}, strict=True)
    student_eval.eval()
    eval_modes = cfg["eval_modes"]
    ep_per_mode = int(cfg["eval_episodes_per_mode"])
    eval_seed = int(cfg["eval_seed"])
    cases = [{"mode": m, "seed": eval_seed + i, "split": "validation"} for i in range(ep_per_mode) for m in eval_modes]
    _, results, stats = pool.collect(
        student_eval,
        cases,
        version=0,
        temperature=0.0,
        cap=int(cfg.get("prep_cap", 80)),
        training=False,
        bf16=True,
        device=device,
        skip_failed_rooms=True,
    )
    wins = sum(int(bool(r["victory"])) for r in results)
    n = max(1, len(results))
    wr = wins / n
    rnd = float(np.mean([r["rounds_passed"] for r in results])) if results else 0.0
    by_mode = {}
    for m in eval_modes:
        sub = [r for r in results if r["mode"] == m]
        by_mode[m] = f"{sum(int(bool(r['victory'])) for r in sub)}/{len(sub)}"
    bands = Counter((r.get("bands_by_seat") or [None])[0] for r in results)
    top_bands = [(b, band_names.get(b, b), c) for b, c in bands.most_common(5)]
    return {
        "wr": wr,
        "wins": wins,
        "episodes": len(results),
        "rnd": rnd,
        "by_mode": by_mode,
        "top_bands": top_bands,
        "lay_blk": stats["layout"]["blocked"],
        "err": stats["sim_errors"],
    }



def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _run_producer_process(cfg: dict[str, Any], out_dir: Path, shm_dir: Path, start_step: int, resumed: bool) -> None:
    """Dedicated GPU 0 OS process: runs 4-teacher paired rollouts and writes waves to /dev/shm."""
    os.environ["ARK_ENGINE_PEGASUS_FIX"] = "1"
    os.environ.pop("ARK_BAN_BANDS", None)
    os.environ.pop("ARK_BAN_BONDS", None)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)

    teacher_dev = cfg.get("teacher_device", "cuda:0")
    bf16 = bool(cfg.get("bf16", True))
    catalog = get_catalog(DATA)
    band_names = {
        bid: rec.get("name", bid)
        for bid, rec in json.loads((DATA / "bands.json").read_text(encoding="utf-8")).items()
        if isinstance(rec, dict)
    }

    teacher_specs = cfg["teachers"]
    n_teachers = len(teacher_specs)
    teachers_gpu0 = []
    for spec in teacher_specs:
        m0, _, _, pay0 = load(spec["checkpoint"], catalog, teacher_dev, restore_rng=False, load_optimizer=False, variant="solo")
        m0.eval()
        for p in m0.parameters():
            p.requires_grad_(False)
        teachers_gpu0.append(m0)
        print(f"[producer] Loaded teacher {spec['name']} (u{pay0['extra']['update']}) on {teacher_dev}", flush=True)

    ckpt_init = out_dir / "last.pt" if resumed and (out_dir / "last.pt").exists() else Path(cfg["init_checkpoint"])
    student_eval, _, _, _ = load(ckpt_init, catalog, teacher_dev, restore_rng=False, load_optimizer=False, variant="solo")
    student_eval.eval()

    stop_file = shm_dir / "STOP"
    val_req_file = shm_dir / "val_req.pt"
    val_res_file = shm_dir / "val_res.json"
    summary_path = out_dir / "summary.log"

    def log_line(msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with summary_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    rng_p = random.Random(int(cfg.get("seed", 20261212)) + (start_step if resumed else 0))
    modes = cfg["train_modes"]
    probs = cfg["train_probabilities"]
    seeds_per_wave = int(cfg.get("seeds_per_wave", 24))
    seed_cursor = int(cfg.get("train_seed_base", 880000000)) + (start_step * 10 if resumed else 0)
    rw = cfg["reward"]
    workers = int(cfg.get("workers", 64))
    min_batch = int(cfg.get("min_batch", 48))
    batch_ms = int(cfg.get("batch_ms", 12))
    prep_cap = int(cfg.get("prep_cap", 80))
    wave_idx = 0

    with AsyncGPUPool(workers, team=True, min_batch=min_batch, batch_ms=batch_ms) as pool:
        while not stop_file.exists():
            if val_req_file.exists():
                req = torch.load(val_req_file, map_location="cpu", weights_only=False)
                res = run_validation(pool, student_eval, req["state"], cfg, teacher_dev, band_names)
                _atomic_json_save(res, val_res_file)
                try:
                    val_req_file.unlink()
                except FileNotFoundError:
                    pass
                continue

            # Backpressure if learner hasn't consumed >16 queued wave files yet
            pending_waves = list(shm_dir.glob("wave_*.pt"))
            if len(pending_waves) >= 16:
                time.sleep(1.0)
                continue

            chosen_modes = rng_p.choices(modes, weights=probs, k=seeds_per_wave)
            cases = [
                {"mode": m, "seed": seed_cursor + i, "split": "distill"}
                for i, m in enumerate(chosen_modes)
            ]
            seed_cursor += seeds_per_wave

            t0 = time.perf_counter()
            by_teacher: list[dict[tuple[str, int], tuple[list[dict[str, Any]], dict[str, Any]]]] = []
            for tid in range(n_teachers):
                if stop_file.exists():
                    return
                eps, ress, _ = pool.collect(
                    teachers_gpu0[tid],
                    cases,
                    version=0,
                    temperature=1.0,
                    cap=prep_cap,
                    training=True,
                    bf16=bf16,
                    device=teacher_dev,
                    skip_failed_rooms=True,
                )
                by_teacher.append({(r["mode"], r["seed"]): (ep, r) for ep, r in zip(eps, ress)})

            draft_added: list[dict[str, Any]] = []
            ingame_added: list[list[dict[str, Any]]] = [[] for _ in range(n_teachers)]
            for c in cases:
                key = (c["mode"], c["seed"])
                best_tid = None
                best_score = -1e9
                for tid in range(n_teachers):
                    pair = by_teacher[tid].get(key)
                    if pair is None:
                        continue
                    ep, res = pair
                    if not res.get("victory"):
                        continue
                    sc = ppo_episode_score(res, rw)
                    if sc > best_score:
                        best_score = sc
                        best_tid = tid
                    for r in ep:
                        if r.get("phase") != "BAND_DRAFT":
                            ingame_added[tid].append(compact_distill_row(r, tid))
                if best_tid is not None:
                    ep_best, _ = by_teacher[best_tid][key]
                    for r in ep_best:
                        if r.get("phase") == "BAND_DRAFT":
                            draft_added.append(compact_distill_row(r, best_tid))
                            break

            wave_idx += 1
            wave_path = shm_dir / f"wave_{wave_idx:06d}.pt"
            _atomic_torch_save({"wave": wave_idx, "ingame": ingame_added, "draft": draft_added}, wave_path)
            dt = time.perf_counter() - t0
            win_str = "/".join(f"{teacher_specs[i]['name']}:{len(ingame_added[i])}" for i in range(n_teachers))
            log_line(
                f"WAVE {wave_idx:04d} ({seeds_per_wave} seeds, {dt:.1f}s) | "
                f"added_steps=[{win_str}] draft=+{len(draft_added)}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-GPU two-process streaming multi-teacher distillation (A/B/C/D -> M0)")
    parser.add_argument("--config", required=True, help="Path to distillation JSON config")
    parser.add_argument("--output", required=True, help="Output directory for logs and checkpoints")
    parser.add_argument("--resume", action="store_true", help="Resume student from output/last.pt")
    parser.add_argument("--role", choices=("both", "producer"), default="both", help="Internal role selector")
    parser.add_argument("--shm-dir", default="", help="Internal /dev/shm IPC directory")
    parser.add_argument("--start-step", type=int, default=0, help="Internal start step for producer seed offset")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.output).resolve()

    if args.role == "producer":
        _run_producer_process(cfg, out_dir, Path(args.shm_dir), args.start_step, args.resume)
        return

    if not args.resume:
        out_dir.mkdir(parents=True, exist_ok=False)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    os.environ["ARK_ENGINE_PEGASUS_FIX"] = "1"
    os.environ.pop("ARK_BAN_BANDS", None)
    os.environ.pop("ARK_BAN_BONDS", None)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)

    student_dev = cfg.get("student_device", "cuda:1")
    bf16 = bool(cfg.get("bf16", True))
    catalog = get_catalog(DATA)

    teacher_specs = cfg["teachers"]
    n_teachers = len(teacher_specs)
    teachers_gpu1 = []
    for spec in teacher_specs:
        m1, _, _, pay1 = load(spec["checkpoint"], catalog, student_dev, restore_rng=False, load_optimizer=False, variant="solo")
        m1.eval()
        for p in m1.parameters():
            p.requires_grad_(False)
        teachers_gpu1.append(m1)
        print(f"[learner] Loaded teacher {spec['name']} (u{pay1['extra']['update']}) on {student_dev}", flush=True)

    ckpt_init = out_dir / "last.pt" if args.resume else Path(cfg["init_checkpoint"])
    student, optimizer, groups, pay_s = load(
        ckpt_init,
        catalog,
        student_dev,
        restore_rng=args.resume,
        load_optimizer=args.resume,
        optimizer_cfg=cfg,
        variant="solo",
    )
    student.configure_trainable("full")
    student.train()

    start_step = int(pay_s["extra"].get("update", 0)) if args.resume else 0
    best_wr = float(pay_s["extra"].get("best_score", -1.0) or -1.0) if args.resume else -1.0
    total_steps = int(cfg["total_steps"])

    # Create dedicated /dev/shm IPC folder for this run and spawn independent GPU 0 producer process
    shm_dir = Path(f"/dev/shm/distill_abcd_{out_dir.name}_{os.getpid()}")
    if shm_dir.exists():
        shutil.rmtree(shm_dir)
    shm_dir.mkdir(parents=True, exist_ok=True)
    stop_file = shm_dir / "STOP"
    val_req_file = shm_dir / "val_req.pt"
    val_res_file = shm_dir / "val_res.json"

    prod_cmd = [
        sys.executable, "-u", "-m", "layout_rl.distill_abcd",
        "--config", str(Path(args.config).resolve()),
        "--output", str(out_dir),
        "--role", "producer",
        "--shm-dir", str(shm_dir),
        "--start-step", str(start_step),
    ]
    if args.resume:
        prod_cmd.append("--resume")
    prod_proc = subprocess.Popen(prod_cmd)

    buf_cap = int(cfg.get("buffer_capacity_per_teacher", 100000))
    draft_cap = int(cfg.get("draft_buffer_capacity", 20000))
    ingame_bufs = [RingBuffer(buf_cap) for _ in range(n_teachers)]
    draft_buf = RingBuffer(draft_cap)
    stop_event = threading.Event()
    waves_loaded = {"count": 0}
    summary_path = out_dir / "summary.log"

    def log_line(msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with summary_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def ingest_loop() -> None:
        while not stop_event.is_set():
            wave_files = sorted(shm_dir.glob("wave_*.pt"))
            if not wave_files:
                time.sleep(0.25)
                continue
            for wf in wave_files:
                try:
                    data = torch.load(wf, map_location="cpu", weights_only=False)
                except Exception:
                    continue
                for tid in range(n_teachers):
                    ingame_bufs[tid].extend(data["ingame"][tid])
                draft_buf.extend(data["draft"])
                waves_loaded["count"] = max(waves_loaded["count"], int(data["wave"]))
                try:
                    wf.unlink()
                except FileNotFoundError:
                    pass

    ingest_thread = threading.Thread(target=ingest_loop, name="shm-ingest", daemon=True)
    ingest_thread.start()

    try:
        min_buf = int(cfg.get("min_buffer_per_teacher", 2048))
        min_draft = int(cfg.get("min_draft_buffer", 16))
        log_line(
            f"[two-proc] Learner PID={os.getpid()} Producer PID={prod_proc.pid} | "
            f"Waiting for balanced buffers (min_per_teacher={min_buf}, min_draft={min_draft})..."
        )
        while not stop_event.is_set():
            if prod_proc.poll() is not None:
                raise RuntimeError(f"Producer process exited early with code {prod_proc.returncode}")
            if all(len(b) >= min_buf for b in ingame_bufs) and len(draft_buf) >= min_draft:
                break
            time.sleep(1.0)

        rng_s = random.Random(int(cfg.get("seed", 20261212)) + 1009 + start_step)
        batch_per_teacher = int(cfg.get("batch_per_teacher", 128))
        draft_batch_size = int(cfg.get("draft_batch_size", 64))
        log_every = int(cfg.get("log_every_steps", 100))
        val_every = int(cfg.get("val_every_steps", 500))
        save_every = int(cfg.get("save_every_steps", 500))
        lr_end_scale = float(cfg.get("lr_end_scale", 0.1))
        cfg_lrs = cfg.get("learning_rates", {})
        base_lrs = {g["name"]: float(cfg_lrs.get(g["name"], g["lr"])) for g in optimizer.param_groups}

        def run_val_now(step: int) -> None:
            nonlocal best_wr
            if val_res_file.exists():
                val_res_file.unlink()
            state_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
            _atomic_torch_save({"step": step, "state": state_cpu}, val_req_file)
            while not val_res_file.exists():
                if prod_proc.poll() is not None:
                    raise RuntimeError(f"Producer exited during VAL with code {prod_proc.returncode}")
                time.sleep(0.5)
            res = json.loads(val_res_file.read_text(encoding="utf-8"))
            try:
                val_res_file.unlink()
            except FileNotFoundError:
                pass
            modes_str = " ".join(f"{m.replace('mode_single_', 'S')}:{v}" for m, v in res["by_mode"].items())
            log_line(
                f"VAL step={step:05d} | wr={res['wr']:.4f} ({res['wins']}/{res['episodes']}) rnd={res['rnd']:.2f} | "
                f"{modes_str} | lay_blk={res['lay_blk']} err={res['err']} | bands={res['top_bands']}"
            )
            if res["wr"] > best_wr:
                best_wr = res["wr"]
                save(out_dir / "best.pt", student, optimizer, cfg, step, best_wr)
                log_line(f"NEW BEST best.pt at step={step} (wr={best_wr:.4f})")

        if start_step == 0 and bool(cfg.get("eval_initial", True)):
            run_val_now(0)

        prefetch_q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=4)

        def prefetch_loop() -> None:
            while not stop_event.is_set():
                ingame_rows: list[dict[str, Any]] = []
                for tid in range(n_teachers):
                    ingame_rows.extend(ingame_bufs[tid].sample(batch_per_teacher, rng_s))
                draft_rows = draft_buf.sample(draft_batch_size, rng_s)
                prepared = _prepare_batch_cpu(ingame_rows, draft_rows, n_teachers)
                while not stop_event.is_set():
                    try:
                        prefetch_q.put(prepared, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        prefetch_thread = threading.Thread(target=prefetch_loop, name="cpu-prefetch", daemon=True)
        prefetch_thread.start()

        accum: dict[str, list[torch.Tensor]] = {}
        t_log = time.perf_counter()
        for step in range(start_step + 1, total_steps + 1):
            if prod_proc.poll() is not None:
                raise RuntimeError(f"Producer exited during training with code {prod_proc.returncode}")

            prog = min(1.0, (step - 1) / max(1, total_steps - 1))
            mult = lr_end_scale + 0.5 * (1.0 - lr_end_scale) * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = base_lrs[g["name"]] * mult

            prepared = prefetch_q.get()
            optimizer.zero_grad(set_to_none=True)
            loss, m = compute_distill_loss_prepared(
                student, teachers_gpu1, prepared, device=student_dev, bf16=bf16, cfg=cfg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad], float(cfg.get("max_grad_norm", 0.5))
            )
            optimizer.step()

            for k, v in m.items():
                accum.setdefault(k, []).append(v)

            if step % log_every == 0 or step == total_steps:
                dt = time.perf_counter() - t_log
                t_log = time.perf_counter()
                mean_str = " ".join(
                    f"{k}={float(torch.stack(vs).mean().item()):.4f}" for k, vs in sorted(accum.items())
                )
                lr_actor = next(g["lr"] for g in optimizer.param_groups if g["name"] == "actor")
                buf_lens = "/".join(str(len(b)) for b in ingame_bufs)
                log_line(
                    f"STEP {step:05d}/{total_steps} ({dt:.1f}s) | {mean_str} | lr={lr_actor:.2e} | "
                    f"waves={waves_loaded['count']} bufs=[{buf_lens}]"
                )
                accum.clear()

            if step % save_every == 0 or step == total_steps:
                save(out_dir / "last.pt", student, optimizer, cfg, step, best_wr)

            if step % val_every == 0 or step == total_steps:
                run_val_now(step)

        log_line(f"Distillation completed at step={total_steps}, best_wr={best_wr:.4f}")
    finally:
        stop_event.set()
        try:
            stop_file.write_text("stop", encoding="utf-8")
        except Exception:
            pass
        try:
            prod_proc.terminate()
            prod_proc.wait(timeout=15)
        except Exception:
            try:
                prod_proc.kill()
            except Exception:
                pass
        shutil.rmtree(shm_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
