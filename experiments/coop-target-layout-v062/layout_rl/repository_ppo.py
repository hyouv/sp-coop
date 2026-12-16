"""NORMAL PPO recipe ported from strong-latest 4058f8f5.

Keep the cooperative observation/action space. Logical minibatches, including
the rare strategic-entropy mean, are independent of microbatch boundaries.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from . import runtime
from stronghold_rl.rollout import STRATEGIC_ACTION_TYPES as _BASE_STRATEGIC_ACTION_TYPES
from .inventory_codec import TYPE_LEVEL_UP
from .distributional import two_hot_loss, auxiliary_loss
from .seat_credit import MODE_V3, round_targets

STRATEGIC_ACTION_TYPES = _BASE_STRATEGIC_ACTION_TYPES | frozenset({TYPE_LEVEL_UP})

RECIPE='repository-normal-v1'
OPENING=(14,16,17)
_COPY_STREAMS={}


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
    reference=cfg['reference_coefficient']
    if reference:
        if cfg.get('reference_coefficient_end') is not None:
            end_ref=float(cfg['reference_coefficient_end'])
            reference=reference+(end_ref-reference)*min(1.,step/cfg['reference_anneal_updates'])
        elif cfg.get('reference_anchor_mode')!='sampled_kl':
            reference*=1-min(1.,step/cfg['reference_anneal_updates'])
    return dict(critic_only=critic_only,stage='critic' if critic_only else 'full',
        learning_rates=dict(actor=actor,adapter=actor*adapter_mult,layout=actor*layout_mult,critic=critic),
        entropy_coefficient=cfg['entropy_coefficient']+(cfg['entropy_coefficient_end']-cfg['entropy_coefficient'])*progress,
        strategic_entropy_coefficient=cfg['strategic_entropy_coefficient']+(cfg['strategic_entropy_coefficient_end']-cfg['strategic_entropy_coefficient'])*progress,
        opening_entropy_coefficient=open_ent0+(open_ent1-open_ent0)*progress,
        reference_coefficient=reference,
        train_probabilities=probs,schedule_progress=progress)


def configure_update(model,optimizer,cfg,number):
    current=schedule(cfg,number)
    if cfg.get('coop_aux'):
        current['learning_rates']['coop_heads']=cfg['coop_aux']['lr']
    model.configure_trainable(current['stage'])
    # Upstream uses a separate fresh full optimizer after the value-only phase.
    # Only critic state exists before this boundary; reset it once, including on resume.
    if number==cfg['critic_warmup_updates']+1 and cfg['critic_warmup_updates']:
        optimizer.state.clear()
    for group in optimizer.param_groups:group['lr']=current['learning_rates'][group['name']]
    return dict(cfg,**current)


def strategic(row):
    return row['kind']=='economy' and (row.get('phase','PREP')!='PREP' or row['a_type'] in STRATEGIC_ACTION_TYPES)


def advantages(episodes,cfg,*,distributed=True):
    flat=[];advs=[];returns=[]
    opening_return_mode=cfg.get('opening_return_mode','mc')
    seat=cfg['learning_seat'] if cfg.get('seat_sync_interval') else None
    for ep in episodes:
        if not ep or not ep[-1]['done']:raise ValueError('Only complete room trajectories are accepted')
        if any(t['done'] for t in ep[:-1]):raise ValueError('Terminal transition inside a room')
        if cfg.get('credit_assignment') == MODE_V3:
            ea,er=round_targets(ep,cfg)
            if seat is not None:
                # Keep shared outcomes even after elimination. Filter before
                # normalization, PPO, reference scoring, critic and auxiliary losses.
                indices=[i for i,r in enumerate(ep) if r['seat']==seat]
                if not indices:raise ValueError('Learning seat absent from episode')
                flat.extend(ep[i] for i in indices)
                advs.extend(ea[i] for i in indices)
                returns.extend(er[i] for i in indices)
                continue
            if cfg.get('paired_win_weight'):
                from .paired import mix_advantage
                ea=mix_advantage(ea,ep[0]['paired_win_delta'],cfg)
            flat.extend(ep);advs.extend(ea);returns.extend(er)
            continue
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
    from .dist_utils import is_dist
    if distributed and is_dist():
        import torch.distributed as dist
        dist_dev=torch.device(f'cuda:{torch.cuda.current_device()}') if (dist.get_backend()=='nccl' and torch.cuda.is_available()) else torch.device('cpu')
        if cfg.get('adv_norm_mode','global')=='per_mode_band':
            mode_list=list(dict.fromkeys(list(cfg.get('train_modes') or [])+['default']))
            band_list=list(dict.fromkeys(list(cfg.get('route_bands') or [])+['__OTHER__','__OPEN__']))
            keys=[(m,b,False) for m in mode_list for b in band_list if b!='__OPEN__']+[(m,'__OPEN__',True) for m in mode_list]
            key_to_idx={k:idx for idx,k in enumerate(keys)}
            strata={idx:[] for idx in range(len(keys))}
            for i,r in enumerate(flat):
                if r.get('phase')=='BAND_DRAFT' and r.get('forced_band'):
                    adv[i]=0.0
                    continue
                is_open=r['a_type'] in OPENING
                m_key=r.get('mode','default')
                if m_key not in mode_list:m_key='default'
                if is_open:
                    k=(m_key,'__OPEN__',True)
                else:
                    b_key=str(r.get('band') or '')
                    k=(m_key,b_key if b_key in band_list else '__OTHER__',False)
                strata[key_to_idx[k]].append(i)
            stats=torch.zeros((len(keys),3),dtype=torch.float64,device=dist_dev)
            for idx,idxs in strata.items():
                if idxs:
                    g=adv[idxs].double()
                    stats[idx,0]=len(idxs);stats[idx,1]=g.sum();stats[idx,2]=(g*g).sum()
            dist.all_reduce(stats,op=dist.ReduceOp.SUM)
            stats_cpu=stats.cpu()
            leftovers={False:[],True:[]}
            for idx,(_,_,is_open) in enumerate(keys):
                cnt=float(stats_cpu[idx,0]);idxs=strata[idx]
                if cnt>=2:
                    if idxs:
                        mean=float(stats_cpu[idx,1])/cnt
                        var=max(0.0,(float(stats_cpu[idx,2])-cnt*mean*mean)/max(1.0,cnt-1.0))
                        std=math.sqrt(var);g=adv[idxs]
                        adv[idxs]=(g-mean)/(std+1e-8) if std>1e-6 else g-mean
                else:
                    leftovers[is_open].extend(idxs)
            lo_stats=torch.zeros((2,3),dtype=torch.float64,device=dist_dev)
            for oi,is_open in enumerate((False,True)):
                idxs=leftovers[is_open]
                if idxs:
                    g=adv[idxs].double()
                    lo_stats[oi,0]=len(idxs);lo_stats[oi,1]=g.sum();lo_stats[oi,2]=(g*g).sum()
            dist.all_reduce(lo_stats,op=dist.ReduceOp.SUM)
            lo_cpu=lo_stats.cpu()
            for oi,is_open in enumerate((False,True)):
                cnt=float(lo_cpu[oi,0]);idxs=leftovers[is_open]
                if not idxs:continue
                if cnt>=2:
                    mean=float(lo_cpu[oi,1])/cnt
                    var=max(0.0,(float(lo_cpu[oi,2])-cnt*mean*mean)/max(1.0,cnt-1.0))
                    std=math.sqrt(var);g=adv[idxs]
                    adv[idxs]=(g-mean)/(std+1e-8) if std>1e-6 else g-mean
                elif cnt==1:
                    adv[idxs]=0.0
        elif cfg.get('adv_norm_mode','global')=='per_mode':
            mode_list=list(dict.fromkeys(list(cfg.get('train_modes') or [])+['default']))
            keys=[(m,o) for m in mode_list for o in (False,True)]
            key_to_idx={k:idx for idx,k in enumerate(keys)}
            strata={idx:[] for idx in range(len(keys))}
            for i,r in enumerate(flat):
                k=(r.get('mode','default'),r['a_type'] in OPENING)
                if k not in key_to_idx:
                    k=('default',r['a_type'] in OPENING)
                strata[key_to_idx[k]].append(i)
            stats=torch.zeros((len(keys),3),dtype=torch.float64,device=dist_dev)
            for idx,idxs in strata.items():
                if idxs:
                    g=adv[idxs].double()
                    stats[idx,0]=len(idxs);stats[idx,1]=g.sum();stats[idx,2]=(g*g).sum()
            dist.all_reduce(stats,op=dist.ReduceOp.SUM)
            stats_cpu=stats.cpu()
            leftovers={False:[],True:[]}
            for idx,(_,is_open) in enumerate(keys):
                cnt=float(stats_cpu[idx,0])
                idxs=strata[idx]
                if cnt>=2:
                    if idxs:
                        mean=float(stats_cpu[idx,1])/cnt
                        var=max(0.0,(float(stats_cpu[idx,2])-cnt*mean*mean)/max(1.0,cnt-1.0))
                        std=math.sqrt(var)
                        g=adv[idxs]
                        adv[idxs]=(g-mean)/(std+1e-8) if std>1e-6 else g-mean
                else:
                    leftovers[is_open].extend(idxs)
            lo_stats=torch.zeros((2,3),dtype=torch.float64,device=dist_dev)
            for oi,is_open in enumerate((False,True)):
                idxs=leftovers[is_open]
                if idxs:
                    g=adv[idxs].double()
                    lo_stats[oi,0]=len(idxs);lo_stats[oi,1]=g.sum();lo_stats[oi,2]=(g*g).sum()
            dist.all_reduce(lo_stats,op=dist.ReduceOp.SUM)
            lo_cpu=lo_stats.cpu()
            for oi,is_open in enumerate((False,True)):
                cnt=float(lo_cpu[oi,0]);idxs=leftovers[is_open]
                if not idxs:continue
                if cnt>=2:
                    mean=float(lo_cpu[oi,1])/cnt
                    var=max(0.0,(float(lo_cpu[oi,2])-cnt*mean*mean)/max(1.0,cnt-1.0))
                    std=math.sqrt(var)
                    g=adv[idxs]
                    adv[idxs]=(g-mean)/(std+1e-8) if std>1e-6 else g-mean
                elif cnt==1:
                    adv[idxs]=0.0
        else:
            opening=torch.tensor([r['a_type'] in OPENING for r in flat])
            stats=torch.zeros((2,3),dtype=torch.float64,device=dist_dev)
            for oi,m in enumerate((opening,~opening)):
                if m.any():
                    g=adv[m].double()
                    stats[oi,0]=int(m.sum());stats[oi,1]=g.sum();stats[oi,2]=(g*g).sum()
            dist.all_reduce(stats,op=dist.ReduceOp.SUM)
            s_cpu=stats.cpu()
            if float(s_cpu[0,0])>=2 and float(s_cpu[1,0])>=2:
                for oi,m in enumerate((opening,~opening)):
                    if not m.any():continue
                    cnt=float(s_cpu[oi,0]);mean=float(s_cpu[oi,1])/cnt
                    std=math.sqrt(max(0.0,(float(s_cpu[oi,2])-cnt*mean*mean)/max(1.0,cnt-1.0)))
                    g=adv[m];adv[m]=(g-mean)/(std+1e-8) if std>1e-6 else g-mean
            else:
                cnt=float(s_cpu[:,0].sum())
                if cnt>=2:
                    mean=float(s_cpu[:,1].sum())/cnt
                    std=math.sqrt(max(0.0,(float(s_cpu[:,2].sum())-cnt*mean*mean)/max(1.0,cnt-1.0)))
                    adv=(adv-mean)/(std+1e-8) if std>1e-6 else adv-mean
    elif len(adv)>1:
        def _norm_mask(mask):
            group=adv[mask];std=group.std()
            adv[mask]=(group-group.mean())/(std+1e-8) if std>1e-6 else group-group.mean()
        if cfg.get('adv_norm_mode','global')=='per_mode_band':
            strata={}
            for i,r in enumerate(flat):
                if r.get('phase')=='BAND_DRAFT' and r.get('forced_band'):
                    adv[i]=0.0
                    continue
                is_open=r['a_type'] in OPENING
                m_key=r.get('mode','default')
                b_key='__OPEN__' if is_open else str(r.get('band') or '')
                strata.setdefault((m_key,b_key,is_open),[]).append(i)
            mode_leftovers={}
            for (m_key,_,is_open),idxs in strata.items():
                if len(idxs)>=2:
                    m=torch.zeros(len(flat),dtype=torch.bool);m[idxs]=True
                    _norm_mask(m)
                else:
                    mode_leftovers.setdefault((m_key,is_open),[]).extend(idxs)
            leftovers={False:[],True:[]}
            for (_,is_open),idxs in mode_leftovers.items():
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
        elif cfg.get('adv_norm_mode','global')=='per_mode':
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


def elimination_penalties(result, rw):
    # Use engine settlement, including the last round of a team wipe.
    rounds = result.get('eliminated_rounds_by_seat')
    boss = result.get('boss_round')
    if not rounds or len(rounds) != 4 or not isinstance(boss, int) or boss < 1:
        raise ValueError('Missing four-seat elimination rounds or boss round')
    penalties = {}
    for seat, rnd in enumerate(rounds):
        if rnd is None or rnd >= boss:
            continue
        early = boss - 1 - rnd
        penalties[seat] = max(rw['death_cap'], rw['death_base'] + early * rw['death_per_round'])
    return penalties


def reweight_rooms(episodes,results,cfg):
    """Apply the repository reward constants to complete four-seat trajectories.

    In seat_shared_room_reward_v1, all rewards flow through one room timeline.
    In seat_local_plus_team_reward_v2, personal prep/forced/repeat penalties hit
    only the triggering seat (1x) and LP loss is split between own_lp_weight and
    team_lp_loss_fraction while progress, boss_damage, terminal, and hidden remain shared.
    V3 separates team LP from personal combat losses before the boss LP merge.
    """
    if len(episodes)!=len(results):raise ValueError('Room/result pairing mismatch')
    rw=cfg['reward']
    credit_mode=cfg.get('credit_assignment')
    dual=credit_mode == MODE_V3
    separate=dual or credit_mode=='seat_local_plus_team_reward_v2'
    divisor=cfg.get('local_penalty_divisor',1)
    own_lp_weight=float(cfg.get('own_lp_weight',0.5))
    team_lp_weight=1. if dual else 1.0-own_lp_weight
    personal_lp_coef=rw['personal_lp_loss_fraction'] if dual else own_lp_weight*rw['lp_loss_fraction']
    lp_key='personal_loss_fractions' if dual else 'seat_lp_loss_fractions'
    lp_start_round=int(rw.get('lp_loss_start_round',1))
    boss_dmg_coef=float(rw.get('boss_damage',0.))
    hard_win_w=float(cfg.get('hard_win_policy_weight',1.))
    hard_boss_w=float(cfg.get('hard_boss_policy_weight',1.))
    for ep,result in zip(episodes,results):
        if not ep or not ep[-1]['done']:raise ValueError('Incomplete room')
        boss_dmg_ratio=max(0.,min(1.,float(result.get('boss_damage_ratio') or 0.)))
        mode_id=str(result.get('mode') or '')
        _bs=result.get('bands_by_seat') or ()
        is_hard_mode=mode_id in ('mode_multi_hard','mode_multi_abyss') or (
            mode_id.startswith('mode_multi_') and mode_id[11:].isdigit() and int(mode_id[11:])>=11
        ) or (
            mode_id.startswith('mode_single_') and mode_id[12:].isdigit() and int(mode_id[12:])>=9
        )
        if is_hard_mode and result.get('victory'):ep_pol_w=hard_win_w
        elif is_hard_mode and int(result.get('rounds_passed',0))>=13 and boss_dmg_ratio>=0.5:ep_pol_w=hard_boss_w
        else:ep_pol_w=1.
        aux_victory=1.0 if result.get('victory') else 0.0
        aux_rounds=min(14.0,float(result.get('rounds_passed',0)))/14.0
        aux_boss_dmg=boss_dmg_ratio if result.get('boss_damage_ratio') is not None else (1.0 if result.get('victory') else 0.0)
        # Each penalty belongs to the eliminated seat's last decision in
        # the combat round, even if teammates keep acting for many rounds.
        death_by_index = {}
        if dual and 'death_base' in rw:
            deaths = elimination_penalties(result, rw)
            for idx in range(len(ep)-1, -1, -1):
                if not deaths:
                    break
                s = ep[idx]['seat']
                if s in deaths and ep[idx]['round'] == result['eliminated_rounds_by_seat'][s]:
                    death_by_index[idx] = deaths.pop(s)
            if deaths:
                raise ValueError(f'No decision in elimination round for seats {list(deaths)}')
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
            seat=tr.get('seat',0)
            ep_band=str(_bs[seat] or '') if isinstance(seat,int) and 0 <= seat < len(_bs) else ''
            ep_forced_band=bool(ep_band and result.get('force_band') == ep_band)
            final=i==len(ep)-1
            nxt=result if final else ep[i+1]
            progress=min(14,result['rounds_passed']) if final else nxt['progress']
            delta=max(0,progress-tr['progress'])
            prog_r=progress_reward(tr['progress'],progress,rw)
            boss_r=(boss_dmg_coef*boss_dmg_ratio) if (final and boss_dmg_coef>0.) else 0.
            eff_round=max(int(tr.get('round',1)),int(progress))
            lp_scale=1.0 if eff_round>=lp_start_round else 0.0
            delta_team_lp=max(0.,float(nxt['team_lp_loss_fraction'])-float(tr['team_lp_loss_fraction']))
            aux_fields=dict(aux_victory=aux_victory,aux_rounds=aux_rounds,aux_boss_dmg=aux_boss_dmg,
                aux_next_lp_loss=next_lp_map.get((tr.get('seat'),int(tr.get('round',0))),0.0))
            if separate:
                seat=tr.get('seat')
                if seat not in (0,1,2,3):raise ValueError('Separate rewards require an explicit seat in [0,3]')
                for rec in (tr,nxt):
                    for key in ('timeouts_by_seat','repeat_states_by_seat',lp_key):
                        if key not in rec or len(rec[key])!=4:raise ValueError(f'Missing 4-seat field {key} for separate rewards')
                delta_timeouts=[max(0,int(nxt['timeouts_by_seat'][s])-int(tr['timeouts_by_seat'][s])) for s in range(4)]
                delta_repeats=[max(0,int(nxt['repeat_states_by_seat'][s])-int(tr['repeat_states_by_seat'][s])) for s in range(4)]
                delta_seat_lp=[max(0.,float(nxt[lp_key][s])-float(tr[lp_key][s])) for s in range(4)]
                shared_components=dict(
                    progress=prog_r,
                    team_lp=lp_scale*team_lp_weight*rw['lp_loss_fraction']*delta_team_lp,
                    boss_damage=boss_r,
                    terminal=(rw['victory'] if result['victory'] else rw['failure']) if final else 0.,
                    hidden=rw['hidden_clear']*result['hidden_cleared'] if final else 0.)
                shared_reward=sum(shared_components.values())
                seat_components=[
                    dict(
                        prep=(rw['prep_decision'] if (s==seat and tr['phase']=='PREP') else 0.)/divisor,
                        forced=rw['forced_prep']*delta_timeouts[s]/divisor,
                        repeat=rw['repeat_state']*delta_repeats[s]/divisor,
                        own_lp=lp_scale*personal_lp_coef*delta_seat_lp[s])
                    for s in range(4)]
                if dual and 'death_base' in rw:
                    for s, c in enumerate(seat_components):
                        c['death'] = death_by_index.get(i, 0.) if s == seat else 0.
                seat_rewards=[sum(c.values()) for c in seat_components]
                avg_private={k:sum(seat_components[s][k] for s in range(4))/4 for k in ('prep','forced','repeat','own_lp')}
                components=dict(
                    prep=avg_private['prep'],progress=shared_components['progress'],
                    forced=avg_private['forced'],repeat=avg_private['repeat'],
                    lp=avg_private['own_lp']+shared_components['team_lp'],
                    own_lp=avg_private['own_lp'],team_lp=shared_components['team_lp'],
                    boss_damage=shared_components['boss_damage'],
                    terminal=shared_components['terminal'],hidden=shared_components['hidden'])
                if dual and 'death_base' in rw:
                    components['death'] = death_by_index.get(i, 0.) / 4
                tr.update(reward=shared_reward+sum(seat_rewards)/4,reward_components=components,
                    shared_reward=shared_reward,seat_rewards=seat_rewards,seat_reward_components=seat_components,
                    policy_weight=ep_pol_w,round_end=delta>0,discount=rw['round_discount']**delta,band=ep_band,forced_band=ep_forced_band,**aux_fields)
            else:
                components=dict(prep=(rw['prep_decision'] if tr['phase']=='PREP' else 0.)/divisor,
                    progress=prog_r,
                    forced=rw['forced_prep']*max(0,nxt['timeouts']-tr['timeouts'])/divisor,
                    repeat=rw['repeat_state']*max(0,nxt['repeat_states']-tr['repeat_states'])/divisor,
                    lp=lp_scale*rw['lp_loss_fraction']*delta_team_lp,
                    boss_damage=boss_r,
                    terminal=(rw['victory'] if result['victory'] else rw['failure']) if final else 0.,
                    hidden=rw['hidden_clear']*result['hidden_cleared'] if final else 0.)
                tr.update(reward=sum(components.values()),reward_components=components,policy_weight=ep_pol_w,round_end=delta>0,band=ep_band,forced_band=ep_forced_band,
                    discount=rw['round_discount']**delta if credit_mode else rw['round_discount'] if delta else 1.,**aux_fields)


@torch.no_grad()
def reference_log_probs(reference,flat,cfg,device):
    from contextlib import nullcontext
    from .bc_batches import prepare_batch,evaluate_prepared,CudaBatchPrefetch
    from stronghold_rl.model import amp_autocast
    if reference is None:raise ValueError('Frozen BC reference is required')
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


def objective(out,rows,adv,returns,cfg,ref,logical_size,strategic_count,*,value_bins=None,batch=None,check_finite=True,opening_count=None,train_critic=True):
    device=out['log_prob'].device
    old=torch.tensor([float(r['old_log_prob']) for r in rows],device=device)
    raw=out['log_prob']-old
    if check_finite and not torch.isfinite(raw).all():raise FloatingPointError('Nonfinite PPO ratio')
    logratio=raw.clamp(-20.,20.);ratio=logratio.exp();eps=cfg['clip_epsilon']
    kl=.5*logratio.square();clipped=(ratio.sub(1).abs()>eps).float()
    if not train_critic:
        value=team_loss=personal_loss=raw.new_zeros(())
    elif cfg.get('credit_assignment') == MODE_V3:
        team_loss=two_hot_loss(out['value_logits'],batch['team_return'],value_bins)
        personal_loss=F.mse_loss(out['personal_value'].float(),batch['personal_return'])
        value=team_loss + personal_loss
    elif value_bins is not None and 'value_logits' in out:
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
        if cfg.get('reference_anchor_mode')=='sampled_kl':
            from .joint_aux import expert_kl
            anchor=expert_kl(out['log_prob'],old,ref)
        elif cfg.get('reference_anchor_mode','l2')=='asymmetric_huber':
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
    parts={}
    if cfg.get('credit_assignment') == MODE_V3:
        parts.update(team_value_loss=team_loss,personal_value_loss=personal_loss)
    return loss,dict(**parts,policy=policy,value=value,aux_loss=aux_loss,aux_victory_acc=aux_vic_acc,entropy=entropy,strategic_entropy=bonus,reference_penalty=anchor,kl=kl,clip_fraction=clipped)


def update(model,optimizer,groups,episodes,cfg,device='cuda',reference=None,replay_buffer=None,room_results=None):
    from .bc_batches import prepare_batch,evaluate_prepared,CudaBatchPrefetch
    from .dist_utils import is_dist,get_world_size,all_reduce_scalar,all_reduce_grads,all_gather_object
    from stronghold_rl.model import amp_autocast
    import torch.distributed as dist
    ddp=is_dist();world_size=get_world_size()
    flat,adv,returns=advantages(episodes,cfg)
    if replay_buffer is not None and room_results is not None:
        extracted=replay_buffer.extract_qualified(episodes,room_results,returns)
        if ddp:
            gathered=all_gather_object(extracted)
            extracted=[ep for shard in gathered for ep in shard]
        replay_buffer.add_extracted(extracted)
    # Unbounded inventories must never be truncated to fit the selected batch.
    # Lower only the accumulation chunk when a rollout contains longer views.
    reference_tokens=cfg.get('performance',{}).get('reference_tokens_per_view')
    if reference_tokens:
        def view_tokens(row):
            if 'raw_observation' in row:return len(row['raw_observation'][0])//5
            if 'packed_observation' in row:return row['packed_observation'][0]//5
            return len(row['cat_ids'])//5
        longest=max(view_tokens(r) for r in flat)
        if ddp:longest=int(all_reduce_scalar(longest,'max',device))
        micro=cfg['microbatch']
        budget=micro*reference_tokens**2
        while micro>1 and micro*longest**2>budget:micro//=2
        cfg=dict(cfg,microbatch=micro)
    refs=reference_log_probs(reference,flat,cfg,device) if not cfg.get('critic_only') and cfg['reference_coefficient']>0 else None
    prepared=[dict(r,returns=float(returns[i])) for i,r in enumerate(flat)]
    model.train();metrics=[];epoch_stats=[]
    stream=None
    if str(device).startswith('cuda'):
        if device not in _COPY_STREAMS:_COPY_STREAMS[device]=torch.cuda.Stream(device=device)
        stream=_COPY_STREAMS[device]
    from contextlib import nullcontext
    metric_keys=('loss','policy','value','aux_loss','aux_victory_acc','entropy','strategic_entropy','reference_penalty','kl','clip_fraction')
    if cfg.get('credit_assignment') == MODE_V3:
        metric_keys+=('team_value_loss','personal_value_loss')
    joint=cfg.get('coop_aux')
    if joint:
        from .joint_aux import cooperative_loss
        metric_keys+=('coop_public','coop_central')
    group_names=list(groups)
    adv_device=adv.to(device);returns_device=returns.to(device)
    refs_device=refs.to(device) if refs is not None else None
    value_bins=getattr(model,'value_bins',None)
    local_mb=max(cfg['microbatch'],cfg['minibatch']//world_size) if ddp else cfg['minibatch']
    if ddp and local_mb%cfg['microbatch']:
        local_mb=max(cfg['microbatch'],(local_mb//cfg['microbatch'])*cfg['microbatch'])
    epoch_n=int(all_reduce_scalar(len(flat),'min',device)) if ddp else len(flat)
    critic_epochs=cfg.get('critic_epochs',cfg['epochs'])
    for epoch in range(cfg['epochs']):
        # Skipping both critic graphs leaves grad=None, so AdamW also skips
        # momentum and weight decay on actor-only passes.
        train_critic=epoch<critic_epochs
        order=torch.randperm(len(flat))[:epoch_n];order_device=order.to(device)
        epoch_metrics=[];branch_sums={};branch_clips={};branch_counts={}
        # Logical minibatches are divisible by microbatch, so continuous prefetch
        # preserves their boundaries, including the final short logical batch.
        prefetch=CudaBatchPrefetch(prepared,order,cfg['microbatch'],device,stream) if stream else None
        with prefetch if prefetch else nullcontext():
            for start in range(0,epoch_n,local_mb):
                idx=order[start:start+local_mb];n=len(idx);rows=[flat[int(i)] for i in idx]
                nstrat=sum(strategic(r) for r in rows)
                nopen=sum(r['a_type'] in OPENING for r in rows)
                sums=torch.zeros(len(metric_keys),dtype=torch.float64,device=device)
                finite=torch.ones((),dtype=torch.bool,device=device)
                optimizer.zero_grad(set_to_none=True)
                try:
                    for offset in range(0,n,cfg['microbatch']):
                        sub=idx[offset:offset+cfg['microbatch']];subrows=[flat[int(i)] for i in sub]
                        subdev=order_device[start+offset:start+offset+len(sub)]
                        batch=next(prefetch) if prefetch else prepare_batch([prepared[int(i)] for i in sub])
                        with amp_autocast(device,cfg['bf16']):
                            out=evaluate_prepared(model,batch,compute_value=train_critic,return_features=True) if joint else evaluate_prepared(model,batch)
                            loss,info=objective(out,subrows,adv_device[subdev],returns_device[subdev],cfg,
                                refs_device[subdev] if refs_device is not None else None,n,nstrat,
                                value_bins=value_bins,batch=batch,check_finite=False,opening_count=nopen,train_critic=train_critic)
                            if joint:
                                public,central=cooperative_loss(model,optimizer.coop_heads,batch,out,train_critic=train_critic)
                                loss=loss+joint['coefficient']*(public+central)
                                info.update(coop_public=public,coop_central=central)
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
                    if ddp:
                        all_reduce_grads(model,device)
                        dist.all_reduce(sums,op=dist.ReduceOp.SUM);sums.div_(world_size)
                        f_int=finite.to(torch.int32);dist.all_reduce(f_int,op=dist.ReduceOp.MIN);finite=f_int.bool()
                    norms=[]
                    for name in group_names:
                        grads=[p.grad.detach().norm() for p in groups[name] if p.grad is not None]
                        norms.append(torch.linalg.vector_norm(torch.stack(grads)) if grads else sums.new_zeros(()).float())
                    trainable=[p for p in model.parameters() if p.requires_grad]
                    if joint:trainable.extend(groups['coop_heads'])
                    total=torch.nn.utils.clip_grad_norm_(trainable,cfg['max_grad_norm'],error_if_nonfinite=False)
                    # One host synchronization per optimizer step. Validate losses,
                    # ratios and gradient norms before parameters can be changed.
                    values=torch.cat((sums,torch.stack([total,*norms]).double(),finite.double()[None])).cpu().tolist()
                    if values[-1]!=1. or not all(math.isfinite(v) for v in values):
                        raise FloatingPointError('Nonfinite repository PPO loss, ratio or gradient')
                    optimizer.step()
                except BaseException:
                    optimizer.zero_grad(set_to_none=True);raise
                record=dict(zip(metric_keys,values[:len(metric_keys)]))
                record.update(zip(['grad_total']+['grad_'+k for k in group_names],values[len(metric_keys):-1]))
                metrics.append(record);epoch_metrics.append(record)
        avg_kl=float(np.mean([x['kl'] for x in epoch_metrics]))
        exceeded=not cfg.get('critic_only') and avg_kl>cfg['target_kl']
        kinds=('economy','layout') if ddp else list(branch_counts)
        if ddp:
            b_vec=torch.tensor([
                float(branch_sums.get(k,0.0)) if not isinstance(branch_sums.get(k,0.0),torch.Tensor) else float(branch_sums[k].item())
                for k in kinds
            ]+[
                float(branch_clips.get(k,0.0)) if not isinstance(branch_clips.get(k,0.0),torch.Tensor) else float(branch_clips[k].item())
                for k in kinds
            ]+[float(branch_counts.get(k,0)) for k in kinds],dtype=torch.float64,device=device)
            dist.all_reduce(b_vec,op=dist.ReduceOp.SUM)
            bv=b_vec.cpu().tolist();nk=len(kinds)
            g_counts={k:int(bv[2*nk+i]) for i,k in enumerate(kinds) if int(bv[2*nk+i])>0}
            g_kl={k:bv[i]/g_counts[k] for i,k in enumerate(kinds) if k in g_counts}
            g_clip={k:bv[nk+i]/g_counts[k] for i,k in enumerate(kinds) if k in g_counts}
            epoch_stats.append(dict(epoch=epoch+1,samples=epoch_n*world_size,minibatches=len(epoch_metrics),kl=avg_kl,
                branch_kl=g_kl,branch_counts=g_counts,branch_clip_fraction=g_clip,threshold_exceeded=exceeded,
                stop_before_next_epoch=exceeded and epoch+1<cfg['epochs']))
        else:
            branch_values=torch.stack([v for k in kinds for v in (branch_sums[k],branch_clips[k])]).cpu().tolist()
            epoch_stats.append(dict(epoch=epoch+1,samples=len(flat),minibatches=len(epoch_metrics),kl=avg_kl,
                branch_kl={k:branch_values[2*i]/branch_counts[k] for i,k in enumerate(kinds)},branch_counts=branch_counts,
                branch_clip_fraction={k:branch_values[2*i+1]/branch_counts[k] for i,k in enumerate(kinds)},threshold_exceeded=exceeded,
                stop_before_next_epoch=exceeded and epoch+1<cfg['epochs']))
        if exceeded:break
    optimizer.zero_grad(set_to_none=True)
    replay_metrics={}
    if replay_buffer is not None and not cfg.get('critic_only'):
        from .win_replay import replay_update
        replay_metrics=replay_update(model,optimizer,groups,replay_buffer,cfg,device=device)
    summary={k:float(np.mean([m[k] for m in metrics])) for k in metrics[0]}
    if joint:
        passes=min(critic_epochs,len(epoch_stats))
        steps=sum(e['minibatches'] for e in epoch_stats[:passes])
        summary.update(critic_epochs_completed=passes,critic_optimizer_steps=steps)
        for k in ('value','team_value_loss','personal_value_loss','coop_central','grad_critic'):
            summary[k]=float(np.mean([m[k] for m in metrics[:steps]]))
    oldvalues=torch.tensor([float(r['value']) for r in flat])
    if ddp:
        # Exact global critic stats across all ranks.
        diff=returns.double()-oldvalues.double()
        c_vec=torch.tensor([float(len(flat)),float(oldvalues.double().sum()),float(returns.double().sum()),
            float((returns.double()**2).sum()),float((diff**2).sum()),float(diff.sum()),
            float(sum(r['kind']=='economy' for r in flat)),float(sum(r['kind']=='layout' for r in flat))],
            dtype=torch.float64,device=device)
        dist.all_reduce(c_vec,op=dist.ReduceOp.SUM)
        n_tot,ov_sum,ret_sum,ret_sq,diff_sq,diff_sum,econ_tot,lay_tot=c_vec.cpu().tolist()
        ret_mean=ret_sum/max(1.0,n_tot);ret_var=max(0.0,ret_sq/max(1.0,n_tot)-ret_mean*ret_mean)
        diff_mean=diff_sum/max(1.0,n_tot);diff_var=max(0.0,diff_sq/max(1.0,n_tot)-diff_mean*diff_mean)
        c_pred_mean=ov_sum/max(1.0,n_tot);c_tgt_mean=ret_mean;c_tgt_std=math.sqrt(ret_var)
        c_mse=diff_sq/max(1.0,n_tot);ev=(1.0-diff_var/ret_var) if ret_var>1e-8 else None
        total_trans=int(n_tot);econ_n=int(econ_tot);lay_n=int(lay_tot)
        samples_proc=epoch_n*world_size*len(epoch_stats)
    else:
        variance=returns.var(unbiased=False)
        c_pred_mean=float(oldvalues.mean());c_tgt_mean=float(returns.mean());c_tgt_std=float(returns.std(unbiased=False))
        c_mse=float((returns-oldvalues).square().mean());ev=float(1-(returns-oldvalues).var(unbiased=False)/variance) if variance>1e-8 else None
        total_trans=len(flat);econ_n=sum(r['kind']=='economy' for r in flat);lay_n=sum(r['kind']=='layout' for r in flat)
        samples_proc=len(flat)*len(epoch_stats)
    summary.update(stage='critic' if cfg.get('critic_only') else 'full',ppo_recipe=RECIPE,
        credit_assignment=cfg.get('credit_assignment','room'),critic_prediction_mean=c_pred_mean,
        critic_target_mean=c_tgt_mean,critic_target_std=c_tgt_std,
        critic_mse_before=c_mse,
        effective_learning_rates={g['name']:g['lr'] for g in optimizer.param_groups},
        effective_entropy_coefficient=cfg['entropy_coefficient'],effective_strategic_entropy_coefficient=cfg['strategic_entropy_coefficient'],
        effective_reference_coefficient=0. if cfg.get('critic_only') else cfg['reference_coefficient'],
        effective_train_probabilities=list(cfg['train_probabilities']),
        transitions=total_trans,economy_actions=econ_n,layout_actions=lay_n,
        optimizer_steps=len(metrics),logical_minibatch=cfg['minibatch'],microbatch=cfg['microbatch'],
        epochs_completed=len(epoch_stats),epochs_planned=cfg['epochs'],samples_processed=samples_proc,data_passes=len(epoch_stats),
        epoch_statistics=epoch_stats,early_stop=epoch_stats[-1]['stop_before_next_epoch'],target_kl=cfg['target_kl'],kl_stop_mode='epoch',
        explained_variance=ev,**replay_metrics)
    return summary
