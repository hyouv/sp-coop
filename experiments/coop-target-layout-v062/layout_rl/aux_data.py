"""Frozen T=1 rollouts for cooperative supervised learning, no policy updates."""
import argparse
import json
import math
import os
import pickle
from pathlib import Path
import random
import time

import numpy as np
import torch

from .runtime import DATA, ROOT
from . import aux_log
from .bc_batches import map_tensors
from .checkpoint import load
from .experiment import configure, digest, source_check
from .gpu_pool import AsyncGPUPool
from .performance import configure_performance
from .ppo import ACTION_KEYS, MASK_KEYS
from .repository_ppo import reweight_rooms
from .rollout_storage import pack_rollout_observation
from .seat_credit import round_targets
from stronghold_rl.catalog import get_catalog


def settings(path):
    cfg = json.loads(Path(path).read_text())
    base = json.loads((ROOT / cfg['base_config']).read_text())
    assert cfg['schema'] == 'coop-aux-pretrain/1'
    sizes = dict(train=cfg['rooms_per_shard'] * cfg['train_shards'],
                 dev=cfg['dev_rooms'], eval=cfg['eval_rooms'], test=cfg['test_rooms'])
    ranges = sorted((cfg[k+'_seed'], cfg[k+'_seed'] + size) for k, size in sizes.items())
    if any(b > c for (_, b), (c, _) in zip(ranges, ranges[1:])):
        raise ValueError('Overlapping room seeds')
    if any(size <= 0 or size % 2 for size in sizes.values()) or cfg['train_shards'] % cfg['collectors']:
        raise ValueError('Expected balanced difficulty splits and full collector groups')
    if cfg['dev_rooms'] % (2 * cfg['collectors']) or cfg['rooms_per_shard'] % 2:
        raise ValueError('Expected balanced shards')
    return cfg, base


def initial_model(cfg, base, device):
    cp = ROOT / base['reference_checkpoint']
    if digest(cp) != base['reference_sha256']:
        raise ValueError('Wrong initial checkpoint')
    source_check()
    configure(cfg['seed'])
    os.environ['ARK_ENGINE_PEGASUS_FIX'] = '1'
    os.environ['ARK_ALLOWED_BANDS'] = ','.join(base['allowed_bands'])
    for k in ('ARK_BAN_BONDS', 'ARK_BAN_BANDS'):
        os.environ.pop(k, None)
    model, _, _, payload = load(cp, get_catalog(DATA), device, load_optimizer=False)
    if model.variant != 'team' or payload['extra']['update'] != 20 or not hasattr(model, 'critic_personal'):
        raise ValueError('Expected the calibrated dual-critic team model')
    configure_performance(model, base)
    return model.eval()


def cases(cfg, base, split, index=0):
    if split == 'train':
        n = cfg['rooms_per_shard']
    elif split == 'dev':
        n = cfg['dev_rooms'] // cfg['collectors']
    else:
        n = cfg[split+'_rooms']
    return [dict(mode=base['eval_modes'][i % 2], seed=cfg[split+'_seed']+index*n+i,
                 update=0, split=split) for i in range(n)]


def labels(result):
    """Use combat before joint defense for leaks, after settlement for costs.
    Never treat dead players as clean defenders, nor hidden outcomes as R14.
    """
    audit = result['battle_audit_summary']
    if any(audit[k] for k in ('errors','droppedRounds','droppedFields','pendingRounds')):
        raise ValueError(f'Incomplete battle audit: {audit}')
    players = next((r['players'] for r in result['round_starts'] if r['round'] == 10), [])
    r10 = [p for p in players if p['alive']]
    boss_dmg = 0.
    rounds = {}
    for b in result['battle_audit']:
        rnd = b['round']
        if not b['completed'] or any(f['result'].get('synthetic') or f['result'].get('errors') for f in b['fields']):
            raise ValueError('Invalid battle')
        if rnd == 14:
            pool = b['boss']['before']['pool']
            boss_dmg = 1 - pool['hp'] / pool['maxHp']
        if rnd >= 14:
            continue
        settlement = b['settlement']
        before = settlement['before']
        after = {p['seat']:p for p in settlement['after']}
        leaks = {p['playerId']:p['countedLeaks'] for p in before['own']}
        # The audit caps unit and enemy details. Labels use settlement and
        # boss scalars only. Cross-check leaks against the uncapped counts
        # taken before joint defense whenever a detail list hit its cap.
        if audit['truncatedLists']:
            counts_by_id = {pid:stats['countedLeakCount']
                            for f in b['fields'] if f['kind'] == 'normal'
                            for pid,stats in f['result']['perPlayer'].items()}
            for p in before['players']:
                pid = p['playerId']
                if p['alive'] and counts_by_id.get(pid) != leaks[pid]:
                    raise ValueError(f'Unverified leak count in round {rnd} for {pid}')
        active, clean, counts, death = [[0.]*4 for _ in range(4)]
        cost = 0.
        for p in before['players']:
            if not p['alive']:
                continue
            i = p['seat']
            active[i] = 1.
            n = leaks[p['playerId']]
            clean[i] = float(n == 0)
            counts[i] = math.log1p(n)
            death[i] = float(not after[i]['alive'])
            cost += min(p['lp'], after[i]['billedLpLost'] - p['billedLpLost'])
        rounds[rnd] = dict(active=active, clean=clean, leaks=counts, death=death,
                           defenders=int(sum(clean)), loss=cost/40.,
                           unite=float(bool(settlement['unite'])), saved=float(cost == 0))
    future = dict(hp10=sum(p['lp'] for p in r10)/101., alive10=len(r10),
                  win=float(result['victory']), boss_dmg=boss_dmg)
    return rounds, future


def relative_target(rounds, future, rnd, seat):
    # Same seat order as encode_team_into. R10 must still be in the future.
    t = dict(future, pre10=float(rnd < 10), normal=float(1 <= rnd <= 13))
    if t['normal']:
        row = rounds[rnd]
        if not row['active'][seat]:
            raise ValueError('Decision from eliminated seat')
        t.update({k:v[seat:]+v[:seat] if isinstance(v, list) else v for k,v in row.items()})
    else:
        t.update({k:[0.]*4 for k in ('active','clean','leaks','death')})
        t.update(defenders=0, loss=0., unite=0., saved=0.)
    return t


def samples(ep, result, base):
    if set(result['bands_by_seat']) != set(base['allowed_bands']):
        raise ValueError('Unexpected draft')
    rounds, future = labels(result)
    # Full Monte Carlo returns for the two existing value heads. No GAE
    # bootstrap, policy gradients, entropy bonuses or advantage weighting.
    mc = dict(base, gae_lambda_intra=1., reward=dict(base['reward'], round_gae_lambda=1.))
    reweight_rooms([ep], [result], mc)
    round_targets(ep, mc)
    rng = random.Random(result['seed'])
    seen = set()
    for row in ep:
        r, s = row['round'], row['seat']
        if r > 14:
            continue
        # Choose by decision index independently of the action drawn at it.
        key = (r, s, row['phase'], row['kind'])
        if key in seen and rng.random() >= .10:
            continue
        seen.add(key)
        keys = ('layout',) if row['kind'] == 'layout' else MASK_KEYS + ACTION_KEYS
        item = {k:row[k] for k in keys}
        item.update(kind=row['kind'], round=r, seat=s, seed=result['seed'], mode=result['mode'],
                    old_log_prob=row['old_log_prob'], returns=row['team_return']+row['personal_return'],
                    team_return=row['team_return'], personal_return=row['personal_return'],
                    target=relative_target(rounds, future, r, s),
                    packed_observation=pack_rollout_observation(*row['raw_observation']))
        yield map_tensors(item, lambda a:a.detach().cpu().numpy())


def shard_path(root, split, index):
    return root / f'{split}_{index:03d}.pkl'


def read_shard(path, cfg, base):
    with path.open('rb') as f:
        header = pickle.load(f)
        if header['cfg'] != cfg or header['base'] != base:
            raise ValueError(f'Shard configuration mismatch: {path}')
        rows = []
        for case in cases(cfg, base, header['split'], header['index']):
            actual, group = pickle.load(f)
            if case != actual or not group or path.name != shard_path(path.parent, header['split'], header['index']).name:
                raise ValueError(f'Unexpected shard: {path}')
            rows.extend(group)
    for row in rows:
        if row['kind'] == 'layout':
            row['layout'] = {k:torch.as_tensor(v) for k,v in row['layout'].items()}
        else:
            for k in MASK_KEYS:
                row[k] = torch.as_tensor(row[k])
    return rows


def collect(args):
    cfg, base = settings(args.config)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    rank = args.rank
    if not 0 <= rank < cfg['collectors']:
        raise ValueError('Invalid collector rank')
    device = 'cuda:0'
    model = initial_model(cfg, base, device).requires_grad_(False)
    def progress(x):
        print(time.strftime('%T'), 'progress', x['finished'], x['planned'], x['actions_per_sec'], flush=True)
        report_progress(x)
    jobs = [('dev', rank)] + [('train', i) for i in range(rank, cfg['train_shards'], cfg['collectors'])]
    with AsyncGPUPool(cfg['workers'], team=True, min_batch=cfg['workers']*3//5,
                      batch_ms=base['batch_ms'], battle_audit=True) as pool:
        for split, i in jobs:
            path = shard_path(root, split, i)
            if (root/'stop.request').exists():
                return
            if path.exists():
                continue
            rooms = cases(cfg, base, split, i)
            report_progress = aux_log.progress_reporter(root, f'采集卡 {rank} | {path.name}')
            eps, results, stats = pool.collect(model, rooms, temperature=1., training=True,
                cap=base['prep_cap'], bf16=True, device=device, progress_callback=progress)
            by_seed = {r['seed']:(ep,r) for ep,r in zip(eps,results)}
            if stats['sim_errors'] or len(by_seed) != len(rooms):
                raise ValueError('Missing rollouts')
            n = 0
            tmp = path.with_suffix('.part')
            with tmp.open('wb') as f:
                pickle.dump(dict(cfg=cfg, base=base, split=split, index=i, stats=stats), f)
                for case in rooms:
                    ep, result = by_seed[case['seed']]
                    assert all(result[k] == v for k,v in case.items())
                    group = list(samples(ep, result, base))
                    if result['battle_audit_summary']['truncatedLists']:
                        aux_log.append(root, f'采集卡 {rank} | {path.name} 种子 {case["seed"]} | '
                                       '战斗明细截断，已核对每回合个人漏怪数，保留该局')
                    pickle.dump((case,group), f, protocol=5)
                    n += len(group)
            tmp.replace(path)
            aux_log.append(root, f'采集卡 {rank} | {path.name} 已写入 | {len(rooms)} 局，{n:,} 条决策记录')
            print(time.strftime('%T'), path.name, 'rows', n, 'rooms', len(rooms),
                  'wins', stats['wins'], 'errors', stats['sim_errors'], flush=True)
            del eps, results, by_seed, ep, result, group
    print('collection complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', type=int, required=True)
    args = parser.parse_args()
    try:
        collect(args)
    except Exception as exc:
        aux_log.append(args.output, f'采集卡 {args.rank} 异常 | {exc!r}')
        raise
