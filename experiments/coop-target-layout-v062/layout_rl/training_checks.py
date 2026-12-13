"""Bounded preflight/early-update diagnostics; never chooses game actions."""
from collections import Counter
from itertools import combinations
import hashlib
import json
import psutil
import socket
import torch
from .runtime import ROOT


class CooperationTracker:
    def __init__(self):
        self.bands=[None]*4;self.buys=[Counter() for _ in range(4)];self.prep_decisions=0

    def observe(self,frame):
        for player in frame['pub']['players']:
            if player.get('bandId'):self.bands[int(player['seat'])]=player['bandId']

    def purchase(self,frame,action):
        if not isinstance(action,int):return None
        cactions=frame.get('cactions')
        if isinstance(cactions,list) and 0<=action<len(cactions):
            selected=cactions[action]
            if not selected or selected[0]!=1:return None
            slot=selected[1] if len(selected)>1 else None
        else:
            actions=frame.get('actions') or []
            if not 0<=action<len(actions):return None
            selected=actions[action]
            if selected.get('t')!='g.buy':return None
            slot=selected.get('slot')
        slots=(frame['own'].get('shop') or {}).get('slots') or []
        if not isinstance(slot,int) or not 0<=slot<len(slots) or not slots[slot]:return None
        return slots[slot].get('id')

    def fields(self):
        overlap=[]
        for a,b in combinations(range(4),2):
            left,right=set(self.buys[a]),set(self.buys[b]);union=left|right
            overlap.append(dict(seats=[a,b],shared_ids=sorted(left&right),jaccard=len(left&right)/len(union) if union else None))
        return dict(bands_by_seat=self.bands,purchased_ids_by_seat=[dict(c) for c in self.buys],purchase_overlap=overlap,
            prep_decisions=self.prep_decisions)


def result_diagnostics(results,cfg):
    from .inventory_codec import ACTION_TYPES
    rw=cfg['reward'];divisor=cfg.get('local_penalty_divisor',1)
    from .seat_credit import MODE_V2, MODE_V3
    dual=cfg.get('credit_assignment') == MODE_V3
    penalty_divisor=divisor*4 if cfg.get('credit_assignment') in (MODE_V2,MODE_V3) else divisor
    components=Counter();bands=Counter();combos=Counter();actions=Counter();overlaps=[];lp_gaps=[]
    from .repository_ppo import elimination_penalties, progress_reward
    for result in results:
        boss_r=float(rw.get('boss_damage',0.))*max(0.,min(1.,float(result.get('boss_damage_ratio') or 0.)))
        components.update(dict(prep=rw['prep_decision']*result.get('prep_decisions',0)/penalty_divisor,
            forced=rw['forced_prep']*result.get('timeouts',0)/penalty_divisor,
            repeat=rw['repeat_state']*result.get('repeat_states',0)/penalty_divisor,
            progress=progress_reward(0,min(14,result.get('rounds_passed',0)),rw),
            lp=rw['lp_loss_fraction']*result.get('team_lp_loss_fraction',0),
            boss_damage=boss_r,
            terminal=rw['victory'] if result['victory'] else rw['failure'],hidden=rw['hidden_clear']*result['hidden_cleared']))
        if dual:
            components['personal_lp']+=rw['personal_lp_loss_fraction']*sum(result['personal_loss_fractions'])/4
            if 'death_base' in rw:
                components['death'] += sum(elimination_penalties(result, rw).values()) / 4
        if result.get('seat_lp_loss_fractions'):
            fr=[float(x) for x in result['seat_lp_loss_fractions']]
            lp_gaps.append(max(fr)-min(fr))
        chosen=result.get('bands_by_seat') or []
        bands.update(x for x in chosen if x);combos['|'.join(str(x) for x in chosen)]+=1
        for counts in result.get('model_action_types_by_seat',[]):
            actions.update({ACTION_TYPES[i]:n for i,n in enumerate(counts)})
        overlaps.extend(p['jaccard'] for p in result.get('purchase_overlap',[]) if p['jaccard'] is not None)
    total_actions=sum(actions.values());negative=sum(-v for v in components.values() if v<0)
    return dict(room_count=len(results),reward_totals=dict(components),reward_mean_per_room={k:v/max(1,len(results)) for k,v in components.items()},
        negative_reward_fraction={k:-v/negative for k,v in components.items() if v<0} if negative else {},
        band_counts=dict(bands),band_combinations=dict(combos),
        duplicate_band_rooms=sum(len([b for b in r.get('bands_by_seat',[]) if b])>len(set(b for b in r.get('bands_by_seat',[]) if b)) for r in results),
        action_counts=dict(actions),action_fraction={k:v/max(1,total_actions) for k,v in actions.items()},
        mean_pair_purchase_jaccard=sum(overlaps)/len(overlaps) if overlaps else None,
        mean_seat_lp_loss_gap=sum(lp_gaps)/len(lp_gaps) if lp_gaps else None,
        overlap_interpretation='Shared purchases are a diagnostic, not proof of harmful competition; no diversity reward is applied.')


def parameter_sample(model):
    return {name:p.detach().flatten()[:64].float().cpu().clone() for name,p in model.named_parameters() if not name.startswith('value_head.')}


def parameter_changes(model,before):
    changes={k:0. for k in ('actor','adapter','critic','layout')}
    for name,p in model.named_parameters():
        if name not in before:continue
        group='layout' if name.startswith('layout_') else 'critic' if name.startswith(('critic_head.','critic_personal.','critic_encoder.','critic_own_proj.','critic_team_proj.')) else 'adapter' if name.startswith('team_') else 'actor'
        changes[group]=max(changes[group],float((p.detach().flatten()[:64].float().cpu()-before[name]).abs().max()))
    return changes


def memory_check(cfg):
    available=psutil.virtual_memory().available/2**30
    if available<cfg.get('minimum_available_ram_gib',0):raise MemoryError(f'Available RAM {available:.2f} GiB below configured floor; stop this collection without updating')
    return dict(available_ram_gib=available,learner_rss_gib=psutil.Process().memory_info().rss/2**30)


@torch.no_grad()
def critic_check(model,episodes,cfg,device):
    from .repository_ppo import advantages
    from .bc_batches import prepare_batch,evaluate_prepared,map_tensors
    from stronghold_rl.model import amp_autocast
    flat,_,returns=advantages(episodes,cfg,distributed=False)
    indices=torch.linspace(0,len(flat)-1,min(cfg['microbatch'],len(flat))).long()
    batch=map_tensors(prepare_batch([dict(flat[int(i)],returns=float(returns[i])) for i in indices]),lambda t:t.to(device))
    was_training=model.training;model.eval()
    try:
        with amp_autocast(device,cfg['bf16']):pred=evaluate_prepared(model,batch)['value'].float().cpu()
    finally:model.train(was_training)
    target=returns[indices];variance=target.var(unbiased=False)
    if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite critic audit')
    return dict(samples=len(indices),prediction_mean=float(pred.mean()),target_mean=float(target.mean()),
        mse=float((pred-target).square().mean()),explained_variance=float(1-(pred-target).var(unbiased=False)/variance) if variance>1e-8 else None)


def evaluation_signature(cfg,checkpoint):
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    # Include all inference/encoding/rule wrapper code; exclude optimizer and monitoring-only changes.
    files=['source-lock.json','layout_rl/model.py','layout_rl/inventory_policy.py','layout_rl/inventory_team.py',
        'layout_rl/inventory_codec.py','layout_rl/geometry.py','layout_rl/distributional.py','layout_rl/observation.py',
        'layout_rl/pool.py','layout_rl/gpu_pool.py','layout_rl/reward_tracking.py']
    files.extend(str(p.relative_to(ROOT)).replace('\\','/') for p in (ROOT/'src').glob('*.mjs'))
    keys=('workers','min_batch','batch_ms','eval_modes','eval_episodes_per_mode','eval_seed','evaluation_temperature','evaluation_bf16','prep_cap','engine_patch','policy_backend','allowed_bands')
    return dict(checkpoint_sha256=digest(checkpoint),settings={k:cfg.get(k) for k in keys},sources={f:digest(ROOT/f) for f in files},
        host=socket.gethostname(),torch=torch.__version__,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)


def reusable_baseline(cfg,checkpoint):
    path=ROOT/cfg['baseline_file']
    if not path.is_file():return None
    baseline=json.loads(path.read_text(encoding='utf-8'))
    if baseline.get('status')!='completed' or baseline['signature']!=evaluation_signature(cfg,checkpoint):return None
    return baseline


def _shop_level_rates(results):
    total=l5=l6=0
    for r in results or ():
        lvs=r.get('max_shop_levels_by_seat')
        if not lvs:continue
        n_seats=len(r.get('actions_by_seat') or ()) or len(lvs)
        for lv in lvs[:n_seats]:
            total+=1
            if lv>=5:l5+=1
            if lv>=6:l6+=1
    if not total:return 0.,0.
    return l5/total,l6/total


def format_update_summary(metrics,room_results=None):
    import time
    ts=time.strftime('%Y-%m-%d %H:%M:%S')
    u=int(metrics.get('update',0))
    stage=metrics.get('stage','full')
    ro=metrics.get('rollout') or {}
    bm=ro.get('by_mode') or {}
    short={'mode_multi_funny':'F','mode_multi_normal':'N','mode_multi_hard':'H','mode_multi_abyss':'A'}
    for _i in range(1,21):
        short[f'mode_multi_{_i}']=f'M{_i}'
    for _i in range(1,31):
        short[f'mode_single_{_i}']=f'N{_i}'
    modes=' '.join(f"{short.get(m,m)}={d.get('wins',0)/max(1,d.get('games',0)):.3f}({d.get('wins',0)}/{d.get('games',0)})" for m,d in bm.items())
    if 'learning_seat' in metrics:
        modes+=f" | seat={metrics['learning_seat']} frozen=u{metrics['frozen_at']:03d} learn={metrics['transitions']} sync={int(metrics['synchronized'])}"
    if 'paired' in ro:
        pair=ro['paired']
        modes+=f" | pairs={pair['pairs']} +{pair['gains']}/-{pair['losses']} missing={pair['missing']}"
    l5,l6=_shop_level_rates(room_results)
    ep=(metrics.get('epoch_statistics') or [{}])[-1]
    bkl=ep.get('branch_kl') or {}
    ev=metrics.get('explained_variance')
    ev_s=f'{ev:.3f}' if isinstance(ev,(int,float)) else 'nan'
    lrs=metrics.get('effective_learning_rates') or {}
    lr=lrs.get('actor',0.)
    lay=ro.get('layout') or {}
    ro_s=float(ro.get('elapsed_sec',0.))
    opt_s=float(metrics.get('optimizer_seconds',0.))
    aux_s=f" aux={float(metrics['aux_loss']):.3f}(v:{float(metrics.get('aux_victory_acc',0.)):.2f})" if 'aux_loss' in metrics else ''
    if 'coop_public' in metrics:
        aux_s=f" coop_actor={metrics['coop_public']:.4f} coop_critic={metrics['coop_central']:.4f}"
    rep_s=''
    if 'replay_buffer_episodes' in metrics:
        rep_eps=int(metrics['replay_buffer_episodes'])
        rep_loss=metrics.get('replay_loss')
        rep_s=f" | rep={rep_eps}({float(rep_loss):.3f})" if isinstance(rep_loss,(int,float)) else f" | rep={rep_eps}"
    return (f"[{ts}] u{u:03d} ({stage}) | {modes} rnd={float(ro.get('avg_rounds',0.)):.2f} | "
        f"L5={l5*100:.1f}% L6={l6*100:.1f}% | "
        f"kl={float(metrics.get('kl',0.)):.4f}(e:{float(bkl.get('economy',0.)):.4f},l:{float(bkl.get('layout',0.)):.4f}) "
        f"cf={float(metrics.get('clip_fraction',0.)):.3f} ev={ev_s}{aux_s}{rep_s} | "
        f"ent={float(metrics.get('entropy',0.)):.3f} sent={float(metrics.get('strategic_entropy',0.)):.3f} | "
        f"lr={lr:.1e} | lay_blk={int(lay.get('blocked',0))} err={int(ro.get('sim_errors',0))} | {ro_s:.0f}s+{opt_s:.0f}s")


def format_validation_summary(stats,results=None):
    import time
    ts=time.strftime('%Y-%m-%d %H:%M:%S')
    u=int(stats.get('update',0))
    bm=stats.get('by_mode') or {}
    modes=' '.join(f"{m.replace('mode_multi_','').replace('mode_single_','N')}:{d.get('wins',0)}/{d.get('games',0)}" for m,d in bm.items())
    l5,l6=_shop_level_rates(results)
    lay=stats.get('layout') or {}
    return (f"[{ts}] VAL u{u:03d} | wr={float(stats.get('win_rate',0.)):.4f} rnd={float(stats.get('avg_rounds',0.)):.2f} | "
        f"{modes} | L5={l5*100:.1f}% L6={l6*100:.1f}% | lay_blk={int(lay.get('blocked',0))} err={int(stats.get('sim_errors',0))}")
