"""Greedy initial, periodic and held-out gameplay for auxiliary training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time

import torch

from .aux_data import cases, initial_model, settings
from . import aux_log
from .experiment import atomic_json
from .gpu_pool import AsyncGPUPool
from .runtime import ROOT


def evaluate(model, pool, root, cfg, base, step, split):
    path = root/f'{split}_{step:04d}.json'
    if path.exists():
        data = json.loads(path.read_text())
        if data['config'] != cfg:
            raise ValueError('Evaluation configuration changed')
        return data
    cp = root/f'policy_{step:04d}.pt' if step else ROOT/base['reference_checkpoint']
    payload = torch.load(cp, map_location='cpu', weights_only=False)
    model.load_state_dict(payload['state_dict'], strict=True)
    del payload
    label = aux_log.SPLITS[split]
    name = f'第 {step} 批' if step else '初始模型'
    report_progress = aux_log.progress_reporter(root, f'实战进度 | {label} · {name}')
    def report(x):
        print(time.strftime('%T'), split, step, x['finished'], '/', x['planned'], flush=True)
        report_progress(x)
    rooms = cases(cfg, base, split)
    aux_log.append(root, f'开始实战 | {label} · {name} | 共 {len(rooms)} 局')
    _, results, stats = pool.collect(model, rooms, version=step, temperature=0.,
        cap=base['prep_cap'], bf16=True, device='cuda:0', progress_callback=report)
    if stats['sim_errors'] or len(results) != len(rooms):
        raise ValueError('Incomplete gameplay evaluation')
    if any(set(r['bands_by_seat']) != set(base['allowed_bands']) for r in results):
        raise ValueError('Unexpected draft')
    metrics = {}
    for mode in base['eval_modes']:
        group = [r for r in results if r['mode']==mode]
        metrics[mode] = dict(games=len(group), wins=sum(r['victory'] for r in group),
            reached_boss=sum(any(s['round']==14 for s in r['round_starts']) for r in group))
    data = dict(config=cfg, step=step, split=split, by_mode=metrics, wins=stats['wins'],
                games=len(results), results=sorted(results,key=lambda r:r['seed']))
    atomic_json(path, data)
    aux_log.append(root, aux_log.gameplay(data))
    print(time.strftime('%T'), split, step, metrics, 'total', stats['win_rate'], flush=True)
    return data


def main(args):
    root = args.output
    cfg, base = settings(args.config)
    model = initial_model(cfg, base, 'cuda:0').requires_grad_(False)
    steps = cfg['train_shards']*cfg['epochs']
    with AsyncGPUPool(cfg['workers'], team=True, min_batch=cfg['workers']*3//5,
                      batch_ms=base['batch_ms']) as pool:
        best = None
        # One early check, then each configured interval and the last epoch.
        for step in [0,1]+[s for s in range(2,steps+1) if s%cfg['eval_interval']==0 or s==steps]:
            if step:
                while not (root/f'policy_{step:04d}.pt').exists():
                    if (root/'stop.request').exists() or (root/'failed').exists():
                        return
                    time.sleep(10)
                if (root/'stop.request').exists():
                    return
            data = evaluate(model,pool,root,cfg,base,step,'eval')
            if best is None or data['wins'] > best['wins']:
                src = root/f'policy_{step:04d}.pt' if step else ROOT/base['reference_checkpoint']
                shutil.copyfile(src,root/'best.tmp')
                os.replace(root/'best.tmp', root/'best.pt')
                best = dict(step=step,wins=data['wins'],games=data['games'],by_mode=data['by_mode'])
                atomic_json(root/'best.json', best)
        a = evaluate(model,pool,root,cfg,base,0,'test')
        b = evaluate(model,pool,root,cfg,base,best['step'],'test')
        flips = []
        for x,y in zip(a['results'],b['results']):
            assert (x['mode'],x['seed']) == (y['mode'],y['seed'])
            flips.append(int(y['victory'])-int(x['victory']))
        verdict = dict(selected=best, test_base=a['by_mode'], test_best=b['by_mode'],
                       gains=flips.count(1), losses=flips.count(-1))
        atomic_json(root/'comparison.json', verdict)
        aux_log.append(root, f'独立测试完成 | 固定验证最佳批次 {best["step"]}（0 为初始模型）'
                             f' | 相对初始模型，负转胜 {flips.count(1)} 局，胜转负 {flips.count(-1)} 局')
        print('held-out comparison', verdict, flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as exc:
        aux_log.append(args.output, f'实战评估异常 | {exc!r}')
        raise
