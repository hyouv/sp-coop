"""Online supervision for the pretrained cooperative heads during single-GPU PPO."""
import random
import torch

from .aux_data import labels, relative_target
from .aux_objective import task_loss


def attach_targets(episodes, results):
    if not episodes or len(episodes) != len(results):
        raise ValueError('Expected one audit per complete rollout')
    for ep, result in zip(episodes, results):
        rounds, future = labels(result)
        # Match pretraining's decision sampling without dropping any PPO rows.
        rng = random.Random(result['seed'])
        seen = set()
        for row in ep:
            rnd = row['round']
            key = (rnd, row['seat'], row['phase'], row['kind'])
            sample = rnd <= 14 and (key not in seen or rng.random() < .10)
            seen.add(key)
            row['coop_target'] = relative_target(rounds, future, rnd, row['seat']) if sample else None
        del result['battle_audit']


def pack_targets(rows):
    chosen = [(i,r['coop_target']) for i,r in enumerate(rows) if r['coop_target'] is not None]
    if not chosen:
        return None
    indices, targets = zip(*chosen)
    return (torch.tensor(indices), {k: torch.tensor([t[k] for t in targets], dtype=torch.float32)
                                    for k in targets[0]})


def cooperative_loss(model, heads, batch, out, *, train_critic=True):
    if batch['coop'] is None:
        zero = out['log_prob'].new_zeros(())
        return zero, zero
    ix, target = batch['coop']
    public = out['public_features'].index_select(0, ix)
    actor, _ = task_loss(heads['public'](public), target, 1)
    if not train_critic:
        return actor, actor.new_zeros(())
    # As in auxiliary pretraining, keep privileged loss gradients out of the actor.
    cat, cont, valid = (t.index_select(0, ix) for t in batch['observations'])
    n = cat.size(1)//5
    private = model.critic_features(public.detach(), cat[:,n:].long().reshape(len(ix),4,n,-1),
                                   cont[:,n:].reshape(len(ix),4,n,-1), valid[:,n:].reshape(len(ix),4,n))
    critic, _ = task_loss(heads['central'](private), target, 4)
    return actor, critic


def expert_kl(current, old, ref):
    # Sampled under old PPO policy. E_old[p/old log(p/q) - p/old + q/old]
    # estimates KL(p || q) for the current policy p and frozen reference q.
    # Bound extreme importance ratios, including entire layout sequences.
    p = (current.float()-old.float()).clamp(-12,12)
    q = (ref.float()-old.float()).clamp(-12,12)
    return (p.exp()*(p-q-1.) + q.exp()).mean()


def log_progress(root, event, cfg):
    from .aux_log import entry
    phase = event.get('phase')
    step = event.get('update', 0)
    name = f'第 {step}/{cfg["updates"]} 轮'
    if phase == 'starting':
        text = (f'多人困难 · PPO 和辅助预测 | 从第 {event["first_update"]} 轮开始 | '
                f'每轮 {cfg["episodes_per_update"]} 局 | 初始权重为辅助预训练第 {cfg["coop_aux"]["source_step"]} 批')
    elif event.get('event') == 'rollout_progress':
        stage = '固定验证' if phase == 'validation' else '训练采集'
        text = f'{stage} | {name} | {event["finished"]}/{event["planned"]} 局'
    elif event.get('event') == 'validation':
        text = f'固定验证 | {name} | 胜率 {event["win_rate"]:.2%}（{event["wins"]}/{event["requested_episodes"]}）'
    elif phase == 'updated':
        ev = event['explained_variance']
        ev = '无' if ev is None else f'{ev:.3f}'
        text = (f'训练完成 | {name} | 采样胜率 {event["rollout"]["win_rate"]:.2%} | EV {ev} | '
                f'辅助损失 Actor {event["coop_public"]:.4f}，Critic {event["coop_central"]:.4f} | '
                f'PPO KL {event["kl"]:.5f} | 专家 KL {event["reference_penalty"]:.5f}')
    elif phase == 'optimizing':
        text = f'开始联合更新 | {name}'
    elif phase == 'failed_paused':
        text = f'训练异常 | {event["error"]}'
    elif phase in ('completed_paused','stopped_at_update_boundary'):
        text = f'训练结束 | {name}'
    else:
        return
    # The PPO trainer already writes one compact summary per update and evaluation.
    with (root/'progress.log').open('a', encoding='utf-8') as stream:
        stream.write(entry(text, event['time']))
