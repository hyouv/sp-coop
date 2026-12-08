"""NORMAL PPO recipe ported from strong-latest 4058f8f5.

Keep the cooperative observation/action space. Logical minibatches, including
the rare strategic-entropy mean, are independent of microbatch boundaries.
"""
from concurrent.futures import ThreadPoolExecutor
import math
import os
import weakref
import numpy as np
import torch
from torch.nn import functional as F
from . import runtime
from .performance import resolve_devices
from stronghold_rl.rollout import STRATEGIC_ACTION_TYPES as _BASE_STRATEGIC_ACTION_TYPES
from .inventory_codec import TYPE_LEVEL_UP
from .distributional import two_hot_loss, auxiliary_loss

STRATEGIC_ACTION_TYPES = _BASE_STRATEGIC_ACTION_TYPES | frozenset({TYPE_LEVEL_UP})

RECIPE='repository-normal-v1'
OPENING=(14,16,17)
_COPY_STREAMS={}
_DP_REPLICAS=weakref.WeakKeyDictionary()


def _get_replica(model,target_device):
    from .model import TargetPolicy
    by_dev=_DP_REPLICAS.get(model)
    if by_dev is None:
        by_dev={}
        _DP_REPLICAS[model]=by_dev
    replica=by_dev.get(target_device)
    if replica is None or replica.cfg!=model.cfg:
        replica=TargetPolicy(model.catalog,model.cfg).to(target_device)
        by_dev[target_device]=replica
    return replica


def _sync_replica(src,dst,*,trainable_only=False):
    with torch.no_grad():
        for p_dst,p_src in zip(dst.parameters(),src.parameters()):
            if not trainable_only or p_src.requires_grad:
                p_dst.data.copy_(p_src.data,non_blocking=True)
            p_dst.requires_grad_(p_src.requires_grad)
        if not trainable_only:
            for b_dst,b_src in zip(dst.buffers(),src.buffers()):
                b_dst.data.copy_(b_src.data,non_blocking=True)
    for m_dst,m_src in zip(dst.modules(),src.modules()):
        if hasattr(m_src,'vectorized_embeddings'):
            m_dst.vectorized_embeddings=m_src.vectorized_embeddings
    dst.cpu_layout_decode=getattr(src,'cpu_layout_decode',True)
    dst.train(src.training)


def schedule(cfg,number):
    warmup=cfg['critic_warmup_updates'];step=max(0,number-warmup-1)
    span=cfg['schedule_total_updates']-warmup
    progress=min(1.,step/max(1,span-1))
    base_actor=cfg['learning_rates']['actor']
    adapter_mult=cfg['learning_rates'].get('adapter',base_actor)/base_actor
    layout_mult=cfg['learning_rates'].get('layout',base_actor)/base_actor
    actor=cfg['actor_lr_end']+.5*(base_actor-cfg['actor_lr_end'])*(1+math.cos(math.pi*progress))
    critic_only=number<=warmup
    critic=cfg['critic_warmup_lr'] if critic_only else min(cfg['critic_warmup_lr'],max(cfg['critic_lr_min'],actor*cfg['critic_lr_mult']))
    probs=[float(p) for p in cfg['train_probabilities']]
    probs_end=cfg.get('train_probabilities_end')
    if probs_end is not None:
        prob_span=cfg.get('train_probabilities_anneal_updates')
        prob_progress=min(1.,step/max(1,prob_span-1)) if prob_span is not None else progress
        probs=[p0+(float(p1)-p0)*prob_progress for p0,p1 in zip(probs,probs_end)]
        total=sum(probs)
        probs=[p/total for p in probs]
    open_ent0=float(cfg.get('opening_entropy_coefficient',0.))
    open_ent1=float(cfg.get('opening_entropy_coefficient_end',open_ent0))
    return dict(critic_only=critic_only,stage='critic' if critic_only else 'full',
        learning_rates=dict(actor=actor,adapter=actor*adapter_mult,layout=actor*layout_mult,critic=critic),
        entropy_coefficient=cfg['entropy_coefficient']+(cfg['entropy_coefficient_end']-cfg['entropy_coefficient'])*progress,
        strategic_entropy_coefficient=cfg['strategic_entropy_coefficient']+(cfg['strategic_entropy_coefficient_end']-cfg['strategic_entropy_coefficient'])*progress,
        opening_entropy_coefficient=open_ent0+(open_ent1-open_ent0)*progress,
        reference_coefficient=0. if cfg['reference_coefficient']==0 else cfg['reference_coefficient']*(1-min(1.,step/cfg['reference_anneal_updates'])),
        train_probabilities=probs,schedule_progress=progress)


def configure_update(model,optimizer,cfg,number):
    current=schedule(cfg,number)
    model.configure_trainable(current['stage'])
    # Upstream uses a separate fresh full optimizer after the value-only phase.
    # Only critic state exists before this boundary; reset it once, including on resume.
    if number==cfg['critic_warmup_updates']+1 and cfg['critic_warmup_updates']:
        optimizer.state.clear()
    for group in optimizer.param_groups:group['lr']=current['learning_rates'][group['name']]
    return dict(cfg,**current)


def strategic(row):
    return row['kind']=='economy' and (row.get('phase','PREP')!='PREP' or row['a_type'] in STRATEGIC_ACTION_TYPES)


def advantages(episodes,cfg):
    flat=[];advs=[];returns=[]
    opening_return_mode=cfg.get('opening_return_mode','mc')
    for ep in episodes:
        if not ep or not ep[-1]['done']:raise ValueError('Only complete room trajectories are accepted')
        if any(t['done'] for t in ep[:-1]):raise ValueError('Terminal transition inside a room')
        ea=[0.]*len(ep);er=[0.]*len(ep)
        if cfg.get('credit_assignment') in ('seat_shared_room_reward_v1','seat_local_plus_team_reward_v2'):
            from .seat_credit import project_episode
            groups,intervals=project_episode(ep,mode=cfg['credit_assignment']);sequences=groups.values()
        else:
            sequences=[range(len(ep))];intervals={i:dict(t,discount=cfg['reward']['round_discount'] if t['round_end'] else 1.) for i,t in enumerate(ep)}
        for indices in sequences:
            gae=mc=next_value=0.
            for i in reversed(indices):
                t=ep[i];interval=intervals[i];cont=0. if interval['done'] else 1.
                gamma=interval['discount']
                lam=cfg['reward']['round_gae_lambda'] if interval['round_end'] else cfg['gae_lambda_intra']
                delta=interval['reward']+gamma*next_value*cont-float(t['value'])
                gae=delta+gamma*lam*cont*gae;mc=interval['reward']+gamma*cont*mc
                ea[i]=(mc-float(t['value'])) if (t['a_type'] in OPENING and opening_return_mode!='gae') else gae
                er[i]=ea[i]+float(t['value']);next_value=float(t['value'])
        flat.extend(ep);advs.extend(ea);returns.extend(er)
    if not flat:raise ValueError('No complete trajectories')
    adv=torch.tensor(advs,dtype=torch.float32)
    if len(adv)>1:
        def _norm_mask(mask):
            group=adv[mask];std=group.std()
            adv[mask]=(group-group.mean())/(std+1e-8) if std>1e-6 else group-group.mean()
        if cfg.get('adv_norm_mode','global')=='per_mode':
            strata={}
            for i,r in enumerate(flat):
                strata.setdefault((r.get('mode','default'),r['a_type'] in OPENING),[]).append(i)
            leftovers={False:[],True:[]}
            for (_,is_open),idxs in strata.items():
                if len(idxs)>=2:
                    m=torch.zeros(len(flat),dtype=torch.bool);m[idxs]=True
                    _norm_mask(m)
                else:
                    leftovers[is_open].extend(idxs)
            for is_open,idxs in leftovers.items():
                if len(idxs)>=2:
                    m=torch.zeros(len(flat),dtype=torch.bool);m[idxs]=True
                    _norm_mask(m)
                elif len(idxs)==1:
                    adv[idxs[0]]=0.0
        else:
            opening=torch.tensor([r['a_type'] in OPENING for r in flat])
            masks=(opening,~opening) if opening.sum()>=2 and (~opening).sum()>=2 else (torch.ones(len(flat),dtype=torch.bool),)
            for mask in masks:_norm_mask(mask)
    return flat,adv,torch.tensor(returns,dtype=torch.float32)


def progress_reward(prev_progress,next_progress,rw):
    if next_progress<=prev_progress:return 0.
    base=float(rw['round_progress'])
    late=float(rw.get('late_round_progress',base))
    late_start=int(rw.get('late_round_start',7))
    return sum(late if r>=late_start else base for r in range(prev_progress+1,next_progress+1))


def reweight_rooms(episodes,results,cfg):
    """Apply the repository reward constants to complete four-seat trajectories.

    In seat_shared_room_reward_v1, all rewards flow through one room timeline.
    In seat_local_plus_team_reward_v2, personal prep/forced/repeat penalties and
    shop-level milestones hit only the triggering seat (1x) and LP loss is split
    between own_lp_weight and team_lp_loss_fraction while progress, boss_damage,
    terminal, and hidden remain shared.
    """
    if len(episodes)!=len(results):raise ValueError('Room/result pairing mismatch')
    rw=cfg['reward']
    credit_mode=cfg.get('credit_assignment')
    is_v2=credit_mode=='seat_local_plus_team_reward_v2'
    divisor=cfg.get('local_penalty_divisor',1)
    own_lp_weight=float(cfg.get('own_lp_weight',0.5))
    team_lp_weight=1.0-own_lp_weight
    boss_dmg_coef=float(rw.get('boss_damage',0.))
    l5_coef=float(rw.get('shop_level_5',0.))
    l6_coef=float(rw.get('shop_level_6',0.))
    use_shop_level=l5_coef>0. or l6_coef>0.
    hard_win_w=float(cfg.get('hard_win_policy_weight',1.))
    hard_boss_w=float(cfg.get('hard_boss_policy_weight',1.))
    for ep,result in zip(episodes,results):
        if not ep or not ep[-1]['done']:raise ValueError('Incomplete room')
        boss_dmg_ratio=max(0.,min(1.,float(result.get('boss_damage_ratio') or 0.)))
        is_hard_mode=result.get('mode') in ('mode_multi_hard','mode_multi_abyss')
        if is_hard_mode and result.get('victory'):ep_pol_w=hard_win_w
        elif is_hard_mode and int(result.get('rounds_passed',0))>=13 and boss_dmg_ratio>=0.5:ep_pol_w=hard_boss_w
        else:ep_pol_w=1.
        aux_victory=1.0 if result.get('victory') else 0.0
        aux_rounds=min(14.0,float(result.get('rounds_passed',0)))/14.0
        aux_boss_dmg=boss_dmg_ratio if result.get('boss_damage_ratio') is not None else (1.0 if result.get('victory') else 0.0)
        seat_round_lp_start={}
        for tr in ep:
            s_i=tr.get('seat');r_i=int(tr.get('round',0))
            if s_i in (0,1,2,3) and 'seat_lp_loss_fractions' in tr and (s_i,r_i) not in seat_round_lp_start:
                seat_round_lp_start[(s_i,r_i)]=float(tr['seat_lp_loss_fractions'][s_i])
        term_seat_lp=result.get('seat_lp_loss_fractions')
        next_lp_map={}
        for s_i in range(4):
            rnds=sorted(r_k for (s_k,r_k) in seat_round_lp_start if s_k==s_i)
            for idx_r,r_k in enumerate(rnds):
                cur_loss=seat_round_lp_start[(s_i,r_k)]
                if idx_r+1<len(rnds):nxt_loss=seat_round_lp_start[(s_i,rnds[idx_r+1])]
                elif term_seat_lp and len(term_seat_lp)==4:nxt_loss=float(term_seat_lp[s_i])
                else:nxt_loss=cur_loss
                next_lp_map[(s_i,r_k)]=max(0.0,min(1.0,nxt_loss-cur_loss))
        mode_name=result.get('mode') or 'default'
        for i,tr in enumerate(ep):
            tr['mode']=mode_name
            final=i==len(ep)-1
            nxt=result if final else ep[i+1]
            progress=min(14,result['rounds_passed']) if final else nxt['progress']
            delta=max(0,progress-tr['progress'])
            prog_r=progress_reward(tr['progress'],progress,rw)
            boss_r=(boss_dmg_coef*boss_dmg_ratio) if (final and boss_dmg_coef>0.) else 0.
            delta_team_lp=max(0.,float(nxt['team_lp_loss_fraction'])-float(tr['team_lp_loss_fraction']))
            aux_fields=dict(aux_victory=aux_victory,aux_rounds=aux_rounds,aux_boss_dmg=aux_boss_dmg,
                aux_next_lp_loss=next_lp_map.get((tr.get('seat'),int(tr.get('round',0))),0.0))
            if is_v2:
                seat=tr.get('seat')
                if seat not in (0,1,2,3):raise ValueError('seat_local_plus_team_reward_v2 requires an explicit seat in [0,3]')
                req_keys=['timeouts_by_seat','repeat_states_by_seat','seat_lp_loss_fractions']
                if use_shop_level:req_keys.append('max_shop_levels_by_seat')
                for rec in (tr,nxt):
                    for key in req_keys:
                        if key not in rec or len(rec[key])!=4:raise ValueError(f'Missing 4-seat field {key} for v2 reward')
                delta_timeouts=[max(0,int(nxt['timeouts_by_seat'][s])-int(tr['timeouts_by_seat'][s])) for s in range(4)]
                delta_repeats=[max(0,int(nxt['repeat_states_by_seat'][s])-int(tr['repeat_states_by_seat'][s])) for s in range(4)]
                delta_seat_lp=[max(0.,float(nxt['seat_lp_loss_fractions'][s])-float(tr['seat_lp_loss_fractions'][s])) for s in range(4)]
                if use_shop_level:
                    shop_rewards=[]
                    for s in range(4):
                        prev_lv=int(tr['max_shop_levels_by_seat'][s])
                        next_lv=max(prev_lv,int(nxt['max_shop_levels_by_seat'][s]))
                        shop_rewards.append((l5_coef if prev_lv<5<=next_lv else 0.)+(l6_coef if prev_lv<6<=next_lv else 0.))
                else:
                    shop_rewards=[0.,0.,0.,0.]
                shared_components=dict(
                    progress=prog_r,
                    team_lp=team_lp_weight*rw['lp_loss_fraction']*delta_team_lp,
                    boss_damage=boss_r,
                    terminal=(rw['victory'] if result['victory'] else rw['failure']) if final else 0.,
                    hidden=rw['hidden_clear']*result['hidden_cleared'] if final else 0.)
                shared_reward=sum(shared_components.values())
                seat_components=[
                    dict(
                        prep=(rw['prep_decision'] if (s==seat and tr['phase']=='PREP') else 0.)/divisor,
                        forced=rw['forced_prep']*delta_timeouts[s]/divisor,
                        repeat=rw['repeat_state']*delta_repeats[s]/divisor,
                        own_lp=own_lp_weight*rw['lp_loss_fraction']*delta_seat_lp[s],
                        shop_level=shop_rewards[s])
                    for s in range(4)]
                seat_rewards=[sum(c.values()) for c in seat_components]
                avg_private={k:sum(seat_components[s][k] for s in range(4))/4 for k in ('prep','forced','repeat','own_lp','shop_level')}
                components=dict(
                    prep=avg_private['prep'],progress=shared_components['progress'],
                    forced=avg_private['forced'],repeat=avg_private['repeat'],
                    lp=avg_private['own_lp']+shared_components['team_lp'],
                    own_lp=avg_private['own_lp'],team_lp=shared_components['team_lp'],
                    shop_level=avg_private['shop_level'],boss_damage=shared_components['boss_damage'],
                    terminal=shared_components['terminal'],hidden=shared_components['hidden'])
                tr.update(reward=shared_reward+sum(seat_rewards)/4,reward_components=components,
                    shared_reward=shared_reward,seat_rewards=seat_rewards,seat_reward_components=seat_components,
                    policy_weight=ep_pol_w,round_end=delta>0,discount=rw['round_discount']**delta,**aux_fields)
            else:
                shop_r=0.
                if use_shop_level and 'max_shop_levels_by_seat' in tr and 'max_shop_levels_by_seat' in nxt:
                    for s in range(4):
                        prev_lv=int(tr['max_shop_levels_by_seat'][s])
                        next_lv=max(prev_lv,int(nxt['max_shop_levels_by_seat'][s]))
                        shop_r+=((l5_coef if prev_lv<5<=next_lv else 0.)+(l6_coef if prev_lv<6<=next_lv else 0.))/4
                components=dict(prep=(rw['prep_decision'] if tr['phase']=='PREP' else 0.)/divisor,
                    progress=prog_r,
                    forced=rw['forced_prep']*max(0,nxt['timeouts']-tr['timeouts'])/divisor,
                    repeat=rw['repeat_state']*max(0,nxt['repeat_states']-tr['repeat_states'])/divisor,
                    lp=rw['lp_loss_fraction']*delta_team_lp,
                    shop_level=shop_r,boss_damage=boss_r,
                    terminal=(rw['victory'] if result['victory'] else rw['failure']) if final else 0.,
                    hidden=rw['hidden_clear']*result['hidden_cleared'] if final else 0.)
                tr.update(reward=sum(components.values()),reward_components=components,policy_weight=ep_pol_w,round_end=delta>0,
                    discount=rw['round_discount']**delta if credit_mode else rw['round_discount'] if delta else 1.,**aux_fields)


@torch.no_grad()
def reference_log_probs(reference,flat,cfg,device,devices=None):
    from contextlib import nullcontext
    from .bc_batches import prepare_batch,evaluate_prepared,CudaBatchPrefetch,map_tensors
    from stronghold_rl.model import amp_autocast
    if reference is None:raise ValueError('Frozen BC reference is required')
    devs=resolve_devices(device,cfg,devices)
    if len(devs)<=1 or len(flat)<cfg['microbatch']:
        reference.eval();values=[]
        prepared=[dict(r,returns=0.) for r in flat]
        prefetch=CudaBatchPrefetch(prepared,torch.arange(len(flat)),cfg['microbatch'],device) if str(device).startswith('cuda') else None
        with prefetch if prefetch else nullcontext():
            for start in range(0,len(flat),cfg['microbatch']):
                batch=next(prefetch) if prefetch else prepare_batch(prepared[start:start+cfg['microbatch']])
                with amp_autocast(device,cfg['bf16']):out=evaluate_prepared(reference,batch,compute_value=False)
                values.append(out['log_prob'].detach().float())
        values=torch.cat(values).cpu()
        if not torch.isfinite(values).all():raise FloatingPointError('Nonfinite reference probability')
        return values
    reference.eval()
    prepared=[dict(r,returns=0.) for r in flat]
    models=[reference]
    for dev in devs[1:]:
        rep=_get_replica(reference,dev)
        _sync_replica(reference,rep,trainable_only=False)
        rep.requires_grad_(False);rep.eval()
        if str(dev).startswith('cuda'):torch.cuda.synchronize(dev)
        models.append(rep)
    n=len(prepared);chunk=math.ceil(n/len(devs))
    ranges=[(i*chunk,min(n,(i+1)*chunk)) for i in range(len(devs)) if i*chunk<n]
    def run_shard(dev_idx,start,end):
        dev=devs[dev_idx];mod=models[dev_idx];is_cuda=str(dev).startswith('cuda')
        out_vals=[]
        ctx=torch.cuda.device(dev) if is_cuda else nullcontext()
        with ctx:
            prefetch=CudaBatchPrefetch(prepared,torch.arange(start,end),cfg['microbatch'],dev) if is_cuda else None
            with prefetch if prefetch else nullcontext():
                for s in range(start,end,cfg['microbatch']):
                    batch=next(prefetch) if prefetch else map_tensors(prepare_batch(prepared[s:min(end,s+cfg['microbatch'])]),lambda t:t.to(dev))
                    with amp_autocast(dev,cfg['bf16']):out=evaluate_prepared(mod,batch,compute_value=False)
                    out_vals.append(out['log_prob'].detach().float().cpu())
        return torch.cat(out_vals)
    with ThreadPoolExecutor(max_workers=len(ranges),thread_name_prefix='ref-dp') as ex:
        futs=[ex.submit(run_shard,i,s,e) for i,(s,e) in enumerate(ranges)]
        values=torch.cat([f.result() for f in futs])
    if not torch.isfinite(values).all():raise FloatingPointError('Nonfinite reference probability')
    return values


def objective(out,rows,adv,returns,cfg,ref,logical_size,strategic_count,*,value_bins=None,batch=None,check_finite=True,opening_count=None):
    device=out['log_prob'].device
    old=torch.tensor([float(r['old_log_prob']) for r in rows],device=device)
    raw=out['log_prob']-old
    if check_finite and not torch.isfinite(raw).all():raise FloatingPointError('Nonfinite PPO ratio')
    logratio=raw.clamp(-20.,20.);ratio=logratio.exp();eps=cfg['clip_epsilon']
    kl=.5*logratio.square();clipped=(ratio.sub(1).abs()>eps).float()
    if value_bins is not None and 'value_logits' in out:
        value=two_hot_loss(out['value_logits'],returns,value_bins)
    else:
        value=F.mse_loss(out['value'],returns)
    mask=torch.tensor([strategic(r) for r in rows],device=device)
    entropy=torch.where(mask,out['full_entropy']*cfg['strategic_entropy_multiplier'],out['entropy']).mean()
    # Convert the logical-batch conditional mean to a microbatch contribution.
    bonus=out['full_entropy'][mask].sum()/max(1,strategic_count)*logical_size/len(rows)
    open_ent_coef=float(cfg.get('opening_entropy_coefficient',0.))
    if open_ent_coef>0:
        open_mask=torch.tensor([r['a_type'] in OPENING for r in rows],device=device)
        eff_open=opening_count if opening_count is not None else int(open_mask.sum())
        open_bonus=out['full_entropy'][open_mask].sum()/max(1,eff_open)*logical_size/len(rows)
    else:
        open_bonus=value.new_zeros(())
    row_pol=-torch.minimum(ratio*adv,ratio.clamp(1-eps,1+eps)*adv)
    if cfg.get('layout_ppo_mode')=='per_operator' and out.get('layout_steps') is not None:
        ls=out['layout_steps']
        if not ls['has_old']:raise ValueError('Missing old_step_log_probs for per_operator layout PPO')
        idx=ls['indices'].to(device)
        if ls['step_log_probs'].shape[0]>0:
            active=ls['active'].to(device);denom=ls['lengths'].to(device).clamp_min(1).float()
            old_step=ls['old_step_log_probs'].to(device)
            step_raw=(ls['step_log_probs']-old_step)*active
            if check_finite and not torch.isfinite(step_raw).all():raise FloatingPointError('Nonfinite per-operator PPO ratio')
            step_lr=step_raw.clamp(-20.,20.);step_ratio=step_lr.exp()
            adv_exp=adv[idx].unsqueeze(0)
            step_surr=-torch.minimum(step_ratio*adv_exp,step_ratio.clamp(1-eps,1+eps)*adv_exp)
            lay_pol=(((step_surr*active).sum(0)/denom)*float(cfg.get('layout_policy_weight',1.))).to(row_pol.dtype)
            lay_kl=((.5*step_lr.square()*active).sum(0)/denom).to(kl.dtype)
            lay_clip=((((step_ratio-1.).abs()>eps).float()*active).sum(0)/denom).to(clipped.dtype)
        else:
            lay_pol=row_pol.new_zeros(len(idx));lay_kl=kl.new_zeros(len(idx));lay_clip=clipped.new_zeros(len(idx))
        row_pol=row_pol.clone();row_pol[idx]=lay_pol
        kl=kl.clone();kl[idx]=lay_kl
        clipped=clipped.clone();clipped[idx]=lay_clip
    pol_weights=torch.tensor([float(r.get('policy_weight',1.)) for r in rows],device=device,dtype=row_pol.dtype)
    policy=(row_pol*pol_weights).mean()
    if ref is not None:
        if cfg.get('reference_anchor_mode','l2')=='asymmetric_huber':
            raw_anchor=F.smooth_l1_loss(out['log_prob'],ref,reduction='none',beta=2.0)
            w_anchor=torch.where((adv>0)&(out['log_prob'].detach()>ref),0.25,1.0)
            anchor=(raw_anchor*w_anchor).mean()
        else:
            anchor=.5*(out['log_prob']-ref).square().mean()
    else:
        anchor=value.new_zeros(())
    aux_coef=float(cfg.get('aux_coefficient',0.25))
    aux_loss=value.new_zeros(())
    aux_vic_acc=value.new_zeros(())
    if not cfg.get('critic_only') and aux_coef>0 and 'aux_raw' in out and batch is not None and batch.get('has_aux'):
        aux_loss,aux_parts=auxiliary_loss(out['aux_raw'],batch)
        aux_vic_acc=aux_parts['aux_victory_acc']
    if cfg.get('critic_only'):
        loss=value;policy=policy.detach()*0;anchor=anchor.detach()*0;kl=kl.detach()*0;clipped=clipped*0
    else:
        if cfg['reference_coefficient']>0 and ref is None:raise ValueError('Missing frozen reference probabilities')
        loss=policy+cfg['value_coefficient']*value+aux_coef*aux_loss-cfg['entropy_coefficient']*entropy-cfg['strategic_entropy_coefficient']*bonus-open_ent_coef*open_bonus+cfg['reference_coefficient']*anchor
    return loss,dict(policy=policy,value=value,aux_loss=aux_loss,aux_victory_acc=aux_vic_acc,entropy=entropy,strategic_entropy=bonus,reference_penalty=anchor,kl=kl,clip_fraction=clipped)


def update(model,optimizer,groups,episodes,cfg,device='cuda',reference=None,devices=None):
    from .bc_batches import prepare_batch,evaluate_prepared,CudaBatchPrefetch,map_tensors
    from stronghold_rl.model import amp_autocast
    from contextlib import ExitStack,nullcontext
    flat,adv,returns=advantages(episodes,cfg)
    # Unbounded inventories must never be truncated to fit the selected batch.
    # Lower only the accumulation chunk when a rollout contains longer views.
    reference_tokens=cfg.get('performance',{}).get('reference_tokens_per_view')
    if reference_tokens:
        def view_tokens(row):
            if 'raw_observation' in row:return len(row['raw_observation'][0])//5
            if 'packed_observation' in row:return row['packed_observation'][0]//5
            return len(row['cat_ids'])//5
        longest=max(view_tokens(r) for r in flat);micro=cfg['microbatch']
        budget=micro*reference_tokens**2
        while micro>1 and micro*longest**2>budget:micro//=2
        cfg=dict(cfg,microbatch=micro)
    devs=resolve_devices(device,cfg,devices)
    refs=reference_log_probs(reference,flat,cfg,device,devices=devs) if not cfg.get('critic_only') and cfg['reference_coefficient']>0 else None
    prepared=[dict(r,returns=float(returns[i])) for i,r in enumerate(flat)]
    model.train();metrics=[];epoch_stats=[]
    stream=None
    if str(device).startswith('cuda'):
        if device not in _COPY_STREAMS:_COPY_STREAMS[device]=torch.cuda.Stream(device=device)
        stream=_COPY_STREAMS[device]
    metric_keys=('loss','policy','value','aux_loss','aux_victory_acc','entropy','strategic_entropy','reference_penalty','kl','clip_fraction')
    group_names=list(groups)
    adv_device=adv.to(device);returns_device=returns.to(device)
    refs_device=refs.to(device) if refs is not None else None
    value_bins=getattr(model,'value_bins',None)
    multi_gpu=len(devs)>1
    replicas=[];dp_streams=[]
    if multi_gpu:
        for dev in devs[1:]:
            rep=_get_replica(model,dev)
            _sync_replica(model,rep,trainable_only=False)
            replicas.append(rep)
            dp_streams.append(torch.cuda.Stream(device=dev) if str(dev).startswith('cuda') else None)
    prev_threads=torch.get_num_threads()
    target_threads=max(prev_threads,min(8,os.cpu_count() or 4))
    torch.set_num_threads(target_threads)
    try:
        with ThreadPoolExecutor(max_workers=len(devs),thread_name_prefix='ppo-dp') if multi_gpu else nullcontext() as dp_pool:
            for epoch in range(cfg['epochs']):
                order=torch.randperm(len(flat));order_device=order.to(device)
                epoch_metrics=[];branch_sums={};branch_clips={};branch_counts={}
                # Logical minibatches are divisible by microbatch, so continuous prefetch
                # preserves their boundaries, including the final short logical batch.
                with ExitStack() as epoch_stack:
                    prefetch=epoch_stack.enter_context(CudaBatchPrefetch(prepared,order,cfg['microbatch'],device,stream)) if (stream and not multi_gpu) else None
                    dev_prefetches=None
                    if multi_gpu:
                        dev_chunks=[[] for _ in devs]
                        for s_mb in range(0,len(flat),cfg['minibatch']):
                            mb_idx=order[s_mb:s_mb+cfg['minibatch']]
                            mb_offs=list(range(0,len(mb_idx),cfg['microbatch']))
                            if len(mb_offs)==1:
                                dev_chunks[0].append(mb_idx.tolist())
                            else:
                                for g in range(len(devs)):
                                    for o in mb_offs[g::len(devs)]:
                                        dev_chunks[g].append(mb_idx[o:o+cfg['microbatch']].tolist())
                        per_dev_workers=max(1,4//len(devs))
                        dev_prefetches=[
                            epoch_stack.enter_context(CudaBatchPrefetch(
                                prepared,None,cfg['microbatch'],devs[g],
                                _COPY_STREAMS.setdefault(devs[g],torch.cuda.Stream(device=devs[g])),
                                workers=per_dev_workers,prefetch=4,chunks=dev_chunks[g]))
                            if (str(devs[g]).startswith('cuda') and dev_chunks[g]) else None
                            for g in range(len(devs))
                        ]
                    for start in range(0,len(flat),cfg['minibatch']):
                        idx=order[start:start+cfg['minibatch']];n=len(idx);rows=[flat[int(i)] for i in idx]
                        nstrat=sum(strategic(r) for r in rows)
                        nopen=sum(r['a_type'] in OPENING for r in rows)
                        sums=torch.zeros(len(metric_keys),dtype=torch.float64,device=device)
                        finite=torch.ones((),dtype=torch.bool,device=device)
                        optimizer.zero_grad(set_to_none=True)
                        try:
                            offsets=list(range(0,n,cfg['microbatch']))
                            if not multi_gpu or len(offsets)==1:
                                single_prefetch=dev_prefetches[0] if (multi_gpu and dev_prefetches) else prefetch
                                for offset in offsets:
                                    sub=idx[offset:offset+cfg['microbatch']];subrows=[flat[int(i)] for i in sub]
                                    subdev=order_device[start+offset:start+offset+len(sub)]
                                    batch=next(single_prefetch) if single_prefetch else map_tensors(prepare_batch([prepared[int(i)] for i in sub]),lambda t:t.to(device))
                                    with amp_autocast(device,cfg['bf16']):
                                        out=evaluate_prepared(model,batch)
                                        loss,info=objective(out,subrows,adv_device[subdev],returns_device[subdev],cfg,
                                            refs_device[subdev] if refs_device is not None else None,n,nstrat,
                                            value_bins=value_bins,batch=batch,check_finite=False,opening_count=nopen)
                                    old=out['log_prob'].new_tensor([r['old_log_prob'] for r in subrows])
                                    finite=finite & torch.isfinite(loss.detach()) & torch.isfinite(out['log_prob'].detach()-old).all()
                                    if cfg.get('layout_ppo_mode')=='per_operator' and out.get('layout_steps') is not None:
                                        ls=out['layout_steps']
                                        if ls['step_log_probs'].shape[0]>0:
                                            finite=finite & torch.isfinite((ls['step_log_probs'].detach()-ls['old_step_log_probs'].to(device))*ls['active'].to(device)).all()
                                    weight=len(sub)/n;(loss*weight).backward()
                                    for kind in ('economy','layout'):
                                        flags=[r['kind']==kind for r in subrows];count=sum(flags)
                                        if count:
                                            mask=torch.tensor(flags,device=device)
                                            branch_sums[kind]=branch_sums.get(kind,0.)+info['kl'][mask].detach().sum().double()
                                            branch_clips[kind]=branch_clips.get(kind,0.)+info['clip_fraction'][mask].detach().sum().double()
                                            branch_counts[kind]=branch_counts.get(kind,0)+count
                                    items=dict(loss=loss,**info)
                                    sums+=torch.stack([items[k].detach().mean() for k in metric_keys]).double()*weight
                                    del loss,out,info,batch
                            else:
                                for rep,rep_dev in zip(replicas,devs[1:]):
                                    _sync_replica(model,rep,trainable_only=True)
                                    rep.zero_grad(set_to_none=True)
                                    if str(rep_dev).startswith('cuda'):torch.cuda.synchronize(rep_dev)
                                def run_dev_chunks(dev_idx,dev_offsets):
                                    dev=devs[dev_idx]
                                    mod=model if dev_idx==0 else replicas[dev_idx-1]
                                    is_cuda=str(dev).startswith('cuda')
                                    d_ctx=torch.cuda.device(dev) if is_cuda else nullcontext()
                                    local_sums=torch.zeros(len(metric_keys),dtype=torch.float64,device=dev)
                                    local_finite=torch.ones((),dtype=torch.bool,device=dev)
                                    local_bsums={};local_bclips={};local_bcounts={}
                                    vb=getattr(mod,'value_bins',None)
                                    local_prefetch=dev_prefetches[dev_idx] if dev_prefetches else None
                                    with d_ctx:
                                        for offset in dev_offsets:
                                            sub=idx[offset:offset+cfg['microbatch']];subrows=[flat[int(i)] for i in sub]
                                            batch=next(local_prefetch) if local_prefetch else map_tensors(prepare_batch([prepared[int(i)] for i in sub]),lambda t:t.to(dev))
                                            adv_s=adv[sub].to(dev,non_blocking=is_cuda)
                                            ret_s=returns[sub].to(dev,non_blocking=is_cuda)
                                            ref_s=refs[sub].to(dev,non_blocking=is_cuda) if refs is not None else None
                                            with amp_autocast(dev,cfg['bf16']):
                                                out=evaluate_prepared(mod,batch)
                                                loss,info=objective(out,subrows,adv_s,ret_s,cfg,ref_s,n,nstrat,
                                                    value_bins=vb,batch=batch,check_finite=False,opening_count=nopen)
                                            old=out['log_prob'].new_tensor([r['old_log_prob'] for r in subrows])
                                            local_finite=local_finite & torch.isfinite(loss.detach()) & torch.isfinite(out['log_prob'].detach()-old).all()
                                            if cfg.get('layout_ppo_mode')=='per_operator' and out.get('layout_steps') is not None:
                                                ls=out['layout_steps']
                                                if ls['step_log_probs'].shape[0]>0:
                                                    local_finite=local_finite & torch.isfinite((ls['step_log_probs'].detach()-ls['old_step_log_probs'].to(dev))*ls['active'].to(dev)).all()
                                            weight=len(sub)/n;(loss*weight).backward()
                                            for kind in ('economy','layout'):
                                                flags=[r['kind']==kind for r in subrows];count=sum(flags)
                                                if count:
                                                    mask=torch.tensor(flags,device=dev)
                                                    local_bsums[kind]=local_bsums.get(kind,0.)+info['kl'][mask].detach().sum().double()
                                                    local_bclips[kind]=local_bclips.get(kind,0.)+info['clip_fraction'][mask].detach().sum().double()
                                                    local_bcounts[kind]=local_bcounts.get(kind,0)+count
                                            items=dict(loss=loss,**info)
                                            local_sums+=torch.stack([items[k].detach().mean() for k in metric_keys]).double()*weight
                                            del loss,out,info,batch
                                    if is_cuda and dev_idx>0:torch.cuda.synchronize(dev)
                                    return local_sums,local_finite,local_bsums,local_bclips,local_bcounts
                                active_devs=[(g,offsets[g::len(devs)]) for g in range(len(devs)) if offsets[g::len(devs)]]
                                futs=[dp_pool.submit(run_dev_chunks,g,dev_offs) for g,dev_offs in active_devs]
                                shard_res=[f.result() for f in futs]
                                for rep in replicas:
                                    for p_src,p_rep in zip(model.parameters(),rep.parameters()):
                                        if p_rep.grad is None:continue
                                        g_moved=p_rep.grad.to(device,non_blocking=str(device).startswith('cuda'))
                                        if p_src.grad is None:p_src.grad=g_moved
                                        else:p_src.grad.add_(g_moved)
                                        p_rep.grad=None
                                for ls,lf,lbs,lbc,lbn in shard_res:
                                    sums+=ls.to(device);finite=finite & lf.to(device)
                                    for kind,cnt in lbn.items():
                                        branch_sums[kind]=branch_sums.get(kind,0.)+lbs[kind].to(device)
                                        branch_clips[kind]=branch_clips.get(kind,0.)+lbc[kind].to(device)
                                        branch_counts[kind]=branch_counts.get(kind,0)+cnt
                            norms=[]
                            for name in group_names:
                                grads=[p.grad.detach().norm() for p in groups[name] if p.grad is not None]
                                norms.append(torch.linalg.vector_norm(torch.stack(grads)) if grads else sums.new_zeros(()).float())
                            total=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],cfg['max_grad_norm'],error_if_nonfinite=False)
                            # One host synchronization per optimizer step. Validate losses,
                            # ratios and gradient norms before parameters can be changed.
                            values=torch.cat((sums,torch.stack([total,*norms]).double(),finite.double()[None])).cpu().tolist()
                            if values[-1]!=1. or not all(math.isfinite(v) for v in values):
                                raise FloatingPointError('Nonfinite repository PPO loss, ratio or gradient')
                            optimizer.step()
                        except BaseException:
                            optimizer.zero_grad(set_to_none=True)
                            for rep in replicas:rep.zero_grad(set_to_none=True)
                            raise
                        record=dict(zip(metric_keys,values[:len(metric_keys)]))
                        record.update(zip(['grad_total']+['grad_'+k for k in group_names],values[len(metric_keys):-1]))
                        metrics.append(record);epoch_metrics.append(record)
                avg_kl=float(np.mean([x['kl'] for x in epoch_metrics]))
                exceeded=not cfg.get('critic_only') and avg_kl>cfg['target_kl']
                kinds=list(branch_counts)
                branch_values=torch.stack([v for k in kinds for v in (branch_sums[k],branch_clips[k])]).cpu().tolist()
                epoch_stats.append(dict(epoch=epoch+1,samples=len(flat),minibatches=len(epoch_metrics),kl=avg_kl,
                    branch_kl={k:branch_values[2*i]/branch_counts[k] for i,k in enumerate(kinds)},branch_counts=branch_counts,
                    branch_clip_fraction={k:branch_values[2*i+1]/branch_counts[k] for i,k in enumerate(kinds)},threshold_exceeded=exceeded,
                    stop_before_next_epoch=exceeded and epoch+1<cfg['epochs']))
                if exceeded:break
    finally:
        torch.set_num_threads(prev_threads)
    optimizer.zero_grad(set_to_none=True)
    summary={k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    variance=returns.var(unbiased=False);oldvalues=torch.tensor([float(r['value']) for r in flat])
    summary.update(stage='critic' if cfg.get('critic_only') else 'full',ppo_recipe=RECIPE,
        credit_assignment=cfg.get('credit_assignment','room'),critic_prediction_mean=float(oldvalues.mean()),
        critic_target_mean=float(returns.mean()),critic_target_std=float(returns.std(unbiased=False)),
        critic_mse_before=float((returns-oldvalues).square().mean()),
        effective_learning_rates={g['name']:g['lr'] for g in optimizer.param_groups},
        effective_entropy_coefficient=cfg['entropy_coefficient'],effective_strategic_entropy_coefficient=cfg['strategic_entropy_coefficient'],
        effective_reference_coefficient=0. if cfg.get('critic_only') else cfg['reference_coefficient'],
        effective_train_probabilities=list(cfg['train_probabilities']),
        transitions=len(flat),economy_actions=sum(r['kind']=='economy' for r in flat),layout_actions=sum(r['kind']=='layout' for r in flat),
        optimizer_steps=len(metrics),logical_minibatch=cfg['minibatch'],microbatch=cfg['microbatch'],
        epochs_completed=len(epoch_stats),epochs_planned=cfg['epochs'],samples_processed=len(flat)*len(epoch_stats),data_passes=len(epoch_stats),
        epoch_statistics=epoch_stats,early_stop=epoch_stats[-1]['stop_before_next_epoch'],target_kl=cfg['target_kl'],kl_stop_mode='epoch',
        explained_variance=float(1-(returns-oldvalues).var(unbiased=False)/variance) if variance>1e-8 else None)
    return summary
