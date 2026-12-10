"""Exact conversion of original bot demonstrations to the new action space."""
import gzip
import json
import pickle
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from .runtime import DATA
from .model import expand_spec,choice_mask,decoded_plan,DIRS,STASH
from .ppo import MASK_KEYS,ACTION_KEYS
from stronghold_rl.catalog import get_catalog
from .inventory_codec import encode_frame
from .inventory_policy import extract_step_masks
from .observation import encode_observation,pack_observations

def target_record(spec,target,catalog):
    rows=expand_spec(spec,catalog);ops={o['uid']:o for o in target['operators']}
    if not set(ops).issubset({o['uid'] for o in spec['operators']}):raise ValueError('Teacher target references unknown operator')
    summons=defaultdict(list)
    for s in target['summons']:summons[(s['ownerUid'],s['tokenId'])].append(s)
    for group in summons.values():group.sort(key=lambda s:(s['row'],s['col'],s['dir']))
    def code(t):
        if not (9<=t['row']<=12 and 2<=t['col']<=10):raise ValueError('Target outside field')
        return ((t['row']-9)*9+t['col']-2)*4+DIRS.index(t['dir'])
    used=set();operator_choices=[];choices=[];masks=[]
    for row in rows:
        if row['kind']==0:
            uid=spec['operators'][row['op']]['uid']
            choice=code(ops[uid]) if uid in ops else STASH
        else:
            owner_choice=operator_choices[row['group']['ownerIndex']]
            group=summons[(row['group']['ownerUid'],row['group']['id'])]
            if owner_choice==STASH:
                if group:raise ValueError('Teacher target places summon for stashed owner')
                choice=STASH
            else:choice=code(group.pop(0)) if group else STASH
        mask=choice_mask(row,spec,used,operator_choices)
        if not mask[choice]:raise ValueError(f'Teacher target violates original engine mask: {row}, choice={choice}')
        choices.append(choice);masks.append(torch.from_numpy(mask))
        if row['kind']==0:operator_choices.append(choice)
        if choice!=STASH:used.add(choice//4)
    if any(summons.values()):raise ValueError('Teacher target exceeds available summon inventory')
    decoded=decoded_plan(spec,rows,choices)
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True) for x in xs)
    if any(canonical(decoded[k])!=canonical(target[k]) for k in ('operators','summons')):raise ValueError('Target round trip mismatch')
    return dict(**{k:torch.tensor([r[k] for r in rows],dtype=torch.long) for k in ('source','entity','kind')},
        choices=torch.tensor(choices,dtype=torch.long),masks=torch.stack(masks) if masks else torch.empty((0,145),dtype=torch.bool))

def convert(path):
    catalog=get_catalog(DATA);records=[];prep=[0]*4;last_round=-1;summary=None;header=None
    initial_lp={};prev_lp={};round_lp={}
    cum_seat_loss=[0.,0.,0.,0.];cum_team_loss=0.
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            raw=json.loads(line)
            if header is None:
                header=raw
                if raw.get('schema')!='bot-layout-demonstration/3' or raw.get('seats') not in (1,4):raise ValueError('Unexpected teacher schema')
                continue
            if raw.get('terminal'):summary=raw;continue
            frame=raw['frame'];seat=frame['seat'];rnd=int(frame['pub'].get('round') or 0)
            players={int(p['seat']):max(0.,float(p.get('lp') or 0.)) for p in frame['pub'].get('players') or ()}
            for ps,lp in players.items():
                if lp>0 and ps not in initial_lp:initial_lp[ps]=lp
                if (ps,rnd) not in round_lp:round_lp[(ps,rnd)]=lp
            if last_round>=0 and rnd>last_round:
                td=0.
                for ps,lp in players.items():
                    if ps in initial_lp:
                        dl=max(0.,prev_lp.get(ps,lp)-lp)/initial_lp[ps]
                        if 0<=ps<4:cum_seat_loss[ps]+=dl
                        td+=dl
                cum_team_loss+=td/max(1,len(players))
            if rnd!=last_round:prep=[0]*4;last_round=rnd
            prev_lp=players
            enc=encode_frame(frame,catalog,prep_steps=prep[seat])
            (cat,cont,valid),_=encode_observation(frame,catalog,prep,raw['kind']=='layout')
            row=dict(kind=raw['kind'],cat_ids=torch.from_numpy(cat),cont_feats=torch.from_numpy(cont),valid_mask=torch.from_numpy(valid),
                     round=rnd,phase=frame['phase'],seat=seat,nontrivial=bool(raw.get('nontrivial')),
                     _cum_seat=list(cum_seat_loss),_cum_team=cum_team_loss)
            if row['kind']=='layout':
                row['layout']=target_record(raw['spec'],raw['target'],catalog)
            else:
                action=enc.action_tree.key_to_tuple[raw['index']]
                if enc.action_tree.decode(*action)!=raw['index']:raise ValueError('Teacher economy round trip mismatch')
                row.update(zip(ACTION_KEYS,action));masks=extract_step_masks(enc,*action)
                row.update({k:torch.as_tensor(getattr(masks,k)) for k in MASK_KEYS})
                if frame['phase']=='PREP':prep[seat]+=1
            records.append(row)
    if not summary or summary.get('modeId')!=header['modeId'] or summary['seed']!=header['seed']:raise ValueError('Incomplete or mismatched teacher room')
    if summary['examples']['unsupported']:raise ValueError(f"Unsupported teacher actions: {summary['examples']['unsupported']}")
    if len(records)!=summary['examples']['economy']+summary['examples']['layout']:raise ValueError('Teacher record count mismatch')
    # Per-seat returns aligned with v2 reward scale; outcome-weighted bc_weight.
    aux_victory=1.0 if summary['victory'] else 0.0
    aux_rounds=min(14.0,float(summary['roundsPassed']))/14.0
    raw_boss=summary.get('bossDmgRatio')
    aux_boss_dmg=max(0.0,min(1.0,float(raw_boss))) if raw_boss is not None else (1.0 if summary['victory'] else 0.0)
    seat_rounds={s:sorted(r for (ps,r) in round_lp if ps==s) for s in range(4)}
    next_lp_map={}
    for s,rnds in seat_rounds.items():
        init=max(1.0,float(initial_lp.get(s,30.0)))
        for idx_r,r in enumerate(rnds):
            cur=round_lp[(s,r)]
            if idx_r+1<len(rnds):
                nxt=round_lp[(s,rnds[idx_r+1])]
                loss=max(0.0,cur-nxt)/init
            else:
                loss=0.0 if summary['victory'] else min(1.0,cur/init)
            next_lp_map[(s,r)]=max(0.0,min(1.0,loss))
    term_seat_loss=list(cum_seat_loss)
    term_team_loss=cum_team_loss
    if not summary['victory']:
        td=0.
        for ps,lp in prev_lp.items():
            if ps in initial_lp and lp>0:
                dl=lp/initial_lp[ps]
                if 0<=ps<4:term_seat_loss[ps]+=dl
                td+=dl
        term_team_loss+=td/max(1,len(prev_lp))
    mode_id=header['modeId']
    if mode_id in ('mode_multi_hard','mode_multi_abyss'):
        bc_weight=2.5 if summary['victory'] else (1.25 if summary['roundsPassed']>=13 else (0.75 if summary['roundsPassed']>=11 else 0.25))
    else:
        bc_weight=1.0 if summary['victory'] else 0.35
    by_seat={s:[] for s in range(4)}
    for idx_r,row in enumerate(records):by_seat[row['seat']].append(idx_r)
    for s,idxs in by_seat.items():
        ret=0.
        for j in range(len(idxs)-1,-1,-1):
            cur_i=idxs[j];row=records[cur_i];end=j==len(idxs)-1
            prev_prog=max(0,min(14,row['round']-1))
            if end:
                next_prog=min(14,summary['roundsPassed'])
                nxt_seat=term_seat_loss[s];nxt_team=term_team_loss
            else:
                nxt=records[idxs[j+1]]
                next_prog=max(0,min(14,nxt['round']-1))
                nxt_seat=nxt['_cum_seat'][s];nxt_team=nxt['_cum_team']
            delta=max(0,next_prog-prev_prog)
            prog_r=sum(0.10 if r>=7 else 0.04 for r in range(prev_prog+1,next_prog+1))
            prep_r=-0.0005 if row['phase']=='PREP' else 0.
            dl_own=max(0.,nxt_seat-row['_cum_seat'][s]);dl_team=max(0.,nxt_team-row['_cum_team'])
            lp_r=-0.15*(0.5*dl_own+0.5*dl_team)
            term_r=((1.5 if summary['victory'] else -1.5)+0.6*aux_boss_dmg+0.5*summary['hidden_cleared']) if end else 0.
            ret=(prep_r+prog_r+lp_r+term_r)+(0.97**delta)*ret
            row['returns']=ret;row['bc_weight']=bc_weight
            row['aux_victory']=aux_victory;row['aux_rounds']=aux_rounds
            row['aux_boss_dmg']=aux_boss_dmg;row['aux_next_lp_loss']=next_lp_map.get((s,row['round']),0.0)
    for row in records:
        row.pop('_cum_seat',None);row.pop('_cum_team',None)
    return records,summary

def write_shard(source,dest):
    torch.set_num_threads(1)
    rows,summary=convert(source);dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    # Store common arrays contiguously, losslessly; bounded one-room decoding RAM.
    keys=('cat_ids','cont_feats','valid_mask')
    common=dict(zip(keys,(v.numpy() for v in pack_observations([tuple(r.pop(k) for k in keys) for r in rows]))))
    tmp=dest.with_suffix('.tmp')
    with gzip.open(tmp,'wb',compresslevel=1) as f:pickle.dump(dict(common=common,rows=rows,summary=summary),f,protocol=5)
    tmp.replace(dest)
    return dict(path=str(dest),samples=len(rows),**summary)

def read_shard(path):
    with gzip.open(path,'rb') as f:payload=pickle.load(f)
    rows=payload['rows']
    for i,r in enumerate(rows):r.update({k:torch.from_numpy(v[i]) for k,v in payload['common'].items()})
    return rows,payload['summary']

if __name__=='__main__':
    import sys,time
    start=time.perf_counter();result=write_shard(sys.argv[1],sys.argv[2]);result['seconds']=time.perf_counter()-start
    print(json.dumps(result),flush=True)
