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
    initial_lp={};round_lp={}
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            raw=json.loads(line)
            if header is None:
                header=raw
                if raw.get('schema')!='bot-layout-demonstration/3' or raw.get('seats')!=4:raise ValueError('Unexpected teacher schema')
                continue
            if raw.get('terminal'):summary=raw;continue
            frame=raw['frame'];seat=frame['seat'];rnd=int(frame['pub'].get('round') or 0)
            for p in frame['pub'].get('players') or ():
                ps=int(p['seat']);lp=max(0.,float(p.get('lp') or 0.))
                if lp>0 and ps not in initial_lp:initial_lp[ps]=lp
                if (ps,rnd) not in round_lp:round_lp[(ps,rnd)]=lp
            if rnd!=last_round:prep=[0]*4;last_round=rnd
            enc=encode_frame(frame,catalog,prep_steps=prep[seat])
            (cat,cont,valid),_=encode_observation(frame,catalog,prep,raw['kind']=='layout')
            row=dict(kind=raw['kind'],cat_ids=torch.from_numpy(cat),cont_feats=torch.from_numpy(cont),valid_mask=torch.from_numpy(valid),
                     round=rnd,phase=frame['phase'],seat=seat,nontrivial=bool(raw.get('nontrivial')))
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
    # Same complete-room rewards and round discount as PPO; no bootstrapped values.
    aux_victory=1.0 if summary['victory'] else 0.0
    aux_rounds=min(14.0,float(summary['roundsPassed']))/14.0
    raw_boss=summary.get('bossDmgRatio')
    aux_boss_dmg=max(0.0,min(1.0,float(raw_boss))) if raw_boss is not None else (1.0 if summary['victory'] else 0.0)
    seat_rounds={s:sorted(r for (ps,r) in round_lp if ps==s) for s in range(4)}
    next_lp_loss={}
    for s,rnds in seat_rounds.items():
        init=max(1.0,float(initial_lp.get(s,30.0)))
        for idx_r,r in enumerate(rnds):
            cur=round_lp[(s,r)]
            if idx_r+1<len(rnds):
                nxt=round_lp[(s,rnds[idx_r+1])]
                loss=max(0.0,cur-nxt)/init
            else:
                loss=0.0 if summary['victory'] else min(1.0,cur/init)
            next_lp_loss[(s,r)]=max(0.0,min(1.0,loss))
    ret=0.
    for i in range(len(records)-1,-1,-1):
        row=records[i];progress=max(0,min(14,row['round']-1))
        end=i==len(records)-1
        next_progress=min(14,summary['roundsPassed']) if end else max(0,min(14,records[i+1]['round']-1))
        delta=max(0,next_progress-progress)
        reward=(-.0002 if row['phase']=='PREP' else 0.)+.03*delta
        if end:reward+=(1.5 if summary['victory'] else -1.5)+.25*summary['hidden_cleared']
        ret=reward+.97**delta*ret;row['returns']=ret
        row['aux_victory']=aux_victory;row['aux_rounds']=aux_rounds
        row['aux_boss_dmg']=aux_boss_dmg;row['aux_next_lp_loss']=next_lp_loss.get((row['seat'],row['round']),0.0)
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
