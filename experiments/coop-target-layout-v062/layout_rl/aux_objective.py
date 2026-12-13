"""Multitask supervision for the public team adapter and private critic."""
import torch
from torch import nn
from torch.nn import functional as F

from .bc_batches import prepare_batch, evaluate_prepared, map_tensors
from .distributional import two_hot_loss, expected_value


def build_heads(model, device):
    # Keep the additional heads separate from deployable TargetPolicy weights.
    def head(width, n):
        return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(),
                             nn.Linear(256, 3*n + 16))
    return nn.ModuleDict(dict(public=head(model.cfg.d_model, 1), central=head(512, 4))).to(device)


def heads_and_optimizer(model, cfg, device):
    heads = build_heads(model, device)
    groups = {'team':[], 'critic':[], 'heads':list(heads.parameters())}
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(('team_', 'critic_')))
        if p.requires_grad:
            groups['team' if name.startswith('team_') else 'critic'].append(p)
    assert all(groups.values())
    optimizer = torch.optim.AdamW([dict(params=params, lr=cfg['lr_'+name], name=name)
                                   for name, params in groups.items()], weight_decay=0.)
    return heads, optimizer


def masked(x, mask):
    return (x*mask).sum()/mask.sum().clamp_min(1.)


def task_loss(raw, target, n):
    # Seat 0 is always the observing player. Only central features predict peers.
    clean, leaks, death, defenders, loss, unite, saved, hp, alive, win, dmg = raw.float().split(
        [n, n, n, 5, 1, 1, 1, 1, 5, 1, 1], dim=1)
    normal = target['normal']
    active = target['active'][:, :n]
    bce = lambda a,b: F.binary_cross_entropy_with_logits(a, b, reduction='none')
    ce = lambda a,b: F.cross_entropy(a, b.long(), reduction='none')
    mse = lambda a,b: (a.sigmoid().flatten()-b).square()
    loss_terms = {
        'clean': masked(bce(clean, target['clean'][:, :n]), active),
        'leaks': masked(F.smooth_l1_loss(leaks, target['leaks'][:, :n], reduction='none'), active),
        'death': masked(bce(death, target['death'][:, :n]), active),
        'defenders': masked(ce(defenders, target['defenders']), normal),
        'lp': masked(mse(loss, target['loss']), normal),
        'unite': masked(bce(unite.flatten(), target['unite']), normal),
        'save': masked(bce(saved.flatten(), target['saved']), normal*target['unite']),
        'hp10': masked(mse(hp, target['hp10']), target['pre10']),
        'alive10': masked(ce(alive, target['alive10']), target['pre10']),
        'win': bce(win.flatten(), target['win']).mean(),
        'boss': mse(dmg, target['boss_dmg']).mean(),
    }
    total = sum(loss_terms.values()) + 3*(loss_terms['hp10']+loss_terms['lp'])
    # Held-out probability errors, including the collective failure event.
    metrics = dict(loss_terms)
    metrics['all_leak_brier'] = masked(
        (defenders.softmax(-1)[:,0] - (target['defenders']==0).float()).square(), normal)
    metrics['win_brier'] = mse(win, target['win']).mean()
    return total/len(loss_terms), metrics


def sampled_kl(out, batch):
    # k3 estimate of KL(frozen || student) under frozen T=1 samples. Layout
    # regularization is per active roster decision, never a padded choice.
    def divergence(delta):
        return torch.expm1(delta)-delta
    zero = out['log_prob'].new_zeros(())
    eco = layout = zero
    if 'economy' in batch['reductions']:
        ix = batch['reductions']['economy']['indices']
        eco = divergence(out['log_prob'][ix].float()-batch['ref'][ix]).mean()
    if 'layout_steps' in out:
        s = out['layout_steps']
        if not s['has_old']:
            raise ValueError('Missing frozen layout probabilities')
        delta = s['step_log_probs'].float() - s['old_step_log_probs']
        layout = masked(divergence(delta.masked_fill(~s['active'], 0.)), s['active'])
    return eco, layout


def batch_for(rows, device):
    batch = prepare_batch(rows)
    batch['targets'] = {k:torch.tensor([r['target'][k] for r in rows],dtype=torch.float32)
                        for k in rows[0]['target']}
    batch['ref'] = torch.tensor([r['old_log_prob'] for r in rows],dtype=torch.float32)
    return map_tensors(batch, lambda t:t.to(device))


def objective(model, heads, batch, cfg):
    cat, cont, valid = batch['observations']
    size, length = cat.shape[:2]
    n = length//5
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cat.is_cuda):
        out = evaluate_prepared(model, batch, compute_value=False, return_features=True)
        public = out['public_features']
        # No gradients into actor features from critic or privileged team data.
        private = model.critic_features(public.detach(),
            cat[:,n:].long().reshape(size,4,n,-1), cont[:,n:].reshape(size,4,n,-1),
            valid[:,n:].reshape(size,4,n))
        actor_aux = heads['public'](public)
        critic_aux = heads['central'](private)
        logits = model.critic_head(private).float()
        personal = model.critic_personal(private).flatten().float()

    pa, pm = task_loss(actor_aux, batch['targets'], 1)
    ca, cm = task_loss(critic_aux, batch['targets'], 4)
    team = two_hot_loss(logits, batch['team_return'], model.value_bins)
    own = F.smooth_l1_loss(personal, batch['personal_return'])
    eco, layout = sampled_kl(out, batch)
    total = pa + ca + .25*team + own + cfg['kl_coefficient']*(eco+layout)
    pred = expected_value(logits.detach(), model.value_bins) + personal.detach()
    metrics = dict(total=total, public=pa, central=ca, value_ce=team, personal=own,
                   kl_economy=eco, kl_layout=layout, value_mse=(pred-batch['returns']).square().mean())
    for prefix, parts in [('actor',pm), ('critic',cm)]:
        metrics.update({prefix+'_'+k:v for k,v in parts.items()})
    return total, {k:v.detach() for k,v in metrics.items()}
