"""Append-only Chinese run log, shared by the auxiliary jobs."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time


BEIJING = timezone(timedelta(hours=8))
SPLITS = {'eval': '固定验证', 'test': '独立测试'}


def timestamp(when):
    return datetime.fromtimestamp(when, BEIJING).strftime('%m-%d %H:%M:%S')


def entry(text, when):
    return f'[{timestamp(when)}] {text}\n'


def append(root, text, when=None):
    # Each event is small and written in one append, including multi-line events.
    line = entry(text, time.time() if when is None else when)
    with (root/'summary.log').open('a', encoding='utf-8') as f:
        f.write(line)
    return line.rstrip()


def progress_reporter(root, label):
    """Throttle progress callbacks from a single rollout to once per minute."""
    last = 0
    def report(x):
        nonlocal last
        minute = int(x['seconds']) // 60
        if minute > last:
            last = minute
            append(root, f'{label} | {x["finished"]}/{x["planned"]} 局 | '
                         f'{x["actions_per_sec"]:.0f} 次决策/秒')
    return report


def training(event, cfg):
    phase = event['phase']
    if phase == 'error':
        return f'训练异常 | {event["message"]}'
    total = cfg['epochs'] * cfg['train_shards']
    step = event.get('step', 0)
    if phase == 'start':
        done = event['resume']
        start = f'续训 | 已恢复第 {done}/{total} 批，包含预测头和优化器' if done else '开始辅助预训练'
        return (f'{start} | 共 {cfg["epochs"]} 遍，每遍 {cfg["train_shards"]} 批，'
                f'每批 {cfg["rooms_per_shard"]} 局 | 北京时间')
    if phase == 'waiting':
        return f'等待数据 | {event["file"]}'
    if phase == 'rollback':
        return (f'回滚 | 第 {step} 批 | KL {event["kl"]:.6f} 超过 {cfg["kl_limit"]:.4f}，'
                '恢复本批前的多人模块，学习率减半')
    if phase in ('finished','stopped'):
        label = '训练完成' if phase == 'finished' else '已暂停'
        return f'{label} | 已完成 {step}/{total} 批'
    if phase not in ('dev','trained'):
        return phase

    if phase == 'dev':
        first = '初始模型'
        scope, n, m = '全量', event['rows'], event['metrics']
    else:
        scope = '全量' if step in (1,total) or step % cfg['eval_interval'] == 0 else '抽样'
        n, m = event['dev_rows'], event['dev']
        first = (f'训练 {step:03d}/{total} | 第 {event["epoch"]}/{cfg["epochs"]} 遍 | '
                 f'已用 {event["rooms_seen"]:,} 局 | 本批 {event["rows"]:,} 条 | '
                 f'训练损失 {event["train"]["total"]:.4f} | 耗时 {event["seconds"]:.1f} 秒 | '
                 f'多人学习率 {event["team_lr"]:.2g}')
    return (f'{first}\n'
            f'    预测验证（{scope} {n:,} 条）| Actor 损失 {m["public"]:.4f} | '
            f'Critic 损失 {m["central"]:.4f} | 价值 MSE {m["value_mse"]:.4f}\n'
            f'    全员漏怪概率误差（Brier）| Actor {m["actor_all_leak_brier"]:.4f} | '
            f'Critic {m["critic_all_leak_brier"]:.4f} | '
            f'经济 KL {m["kl_economy"]:.6f} | 布局 KL {m["kl_layout"]:.6f}')


def score(group):
    return f'{group["wins"]/group["games"]:.2%}（{group["wins"]}/{group["games"]}）'


def gameplay(data):
    mode = data['by_mode']
    hard, abyss = mode['mode_multi_hard'], mode['mode_multi_abyss']
    name = f'第 {data["step"]} 批' if data['step'] else '初始模型'
    return (f'实战 · {SPLITS[data["split"]]} | {name} | 综合 {score(data)} | '
            f'困难 {score(hard)} | 深渊 {score(abyss)}\n'
            f'    进入 Boss | 困难 {hard["reached_boss"]}/{hard["games"]} | '
            f'深渊 {abyss["reached_boss"]}/{abyss["games"]}')


def backfill(root):
    """One-time import for an existing run while all writers are stopped."""
    rows = []
    cfg = None
    for line in (root/'events.jsonl').read_text(encoding='utf-8').splitlines():
        event = json.loads(line)
        if event['phase'] == 'start':
            cfg = event['config']
        rows.append((event['time'], training(event,cfg)))
    for split in SPLITS:
        for p in root.glob(f'{split}_????.json'):
            rows.append((p.stat().st_mtime, gameplay(json.loads(p.read_text(encoding='utf-8')))))
    text = ''.join(entry(msg, when) for when,msg in sorted(rows, key=lambda row:row[0]))
    with (root/'summary.log').open('x', encoding='utf-8') as f:
        f.write(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=backfill.__doc__)
    parser.add_argument('root', type=Path)
    backfill(parser.parse_args().root)
