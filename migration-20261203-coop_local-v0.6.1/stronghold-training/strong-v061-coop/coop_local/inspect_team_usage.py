"""CPU-only diagnostics on fixed validation states; never consumed by training."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from stronghold_rl.bc import load_checkpoint
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import encode_frame_into
from stronghold_sim import RoomClient
from .bootstrap import ADAPTER,CHECKPOINT,DATA
from .team import encode_team_into,load_team_checkpoint


def capture(path,seed,mode):
    os.environ['STRONG_TEAM_OBS']='1'
    catalog=get_catalog(DATA)
    model,_=load_checkpoint(CHECKPOINT,catalog=catalog,device='cpu',dropout_override=0)
    model.eval()
    rng=np.random.default_rng(seed ^ 0x519A17)
    rows=[];meta=[];seen=set();prep=[0]*4;last_round=-1
    start=time.perf_counter()
    with RoomClient(worker_script=ADAPTER/'coop_worker.mjs') as room:
        frame=room.reset(seed,mode,0,compact=True)
        for step in range(16000):
            if frame.get('terminal'):break
            seat=int(frame['seat']);rnd=int(frame['pub']['round'])
            if rnd!=last_round:prep=[0]*4;last_round=rnd
            cat=np.empty((605,12),np.int32);cont=np.empty((605,28),np.float32);valid=np.empty(605,bool)
            dec=encode_frame_into(frame,catalog,cat[:121],cont[:121],valid[:121],prep_steps=prep[seat])
            phase=frame['phase'];key=(seat,rnd,phase)
            forced=phase=='PREP' and prep[seat]>=80
            if forced:
                action=dec.pick_force_unblock_action()
            else:
                encode_team_into(frame,catalog,cat[121:],cont[121:],valid[121:],prep)
                with torch.no_grad():
                    out=model.act_batch_tensors(torch.from_numpy(cat[:121])[None],torch.from_numpy(cont[:121])[None],
                        torch.from_numpy(valid[:121])[None],[dec.mask_spec],sample_uniforms=torch.from_numpy(rng.random((1,4),dtype=np.float32)),
                        temperature=.7,device='cpu')
                if key not in seen and (rnd in (1,6,10,14,15) or phase in ('BAND_DRAFT','BOND_CHOICE')):
                    seen.add(key)
                    rows.append((cat,cont,valid,out['type_mask'][0].numpy()))
                    meta.append(dict(seat=seat,round=rnd,phase=phase,step=step))
                action=dec.decode(*(int(out[k][0]) for k in ('a_type','a_src','a_tgt','a_opt')))
            frame=room.step(frame['decision_id'],action,0)
            prep[seat]+=int(phase=='PREP')
            if step%250==0:print(json.dumps(dict(event='capture',step=step,round=rnd,states=len(rows))),flush=True)
        if not frame.get('terminal'):raise RuntimeError('Diagnostic room exceeded action limit')
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,cat=np.stack([r[0] for r in rows]),cont=np.stack([r[1] for r in rows]),
                        valid=np.stack([r[2] for r in rows]),type_mask=np.stack([r[3] for r in rows]))
    info=dict(seed=seed,mode=mode,split='validation_diagnostic_only',states=meta,
              victory=frame['victory'],rounds_passed=frame['roundsPassed'],seconds=time.perf_counter()-start)
    path.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in info.items() if k!='states'}),flush=True)


@torch.no_grad()
def inspect(path,checkpoint,output):
    data=np.load(path)
    cat=torch.from_numpy(data['cat']);cont=torch.from_numpy(data['cont']);valid=torch.from_numpy(data['valid'])
    masks=torch.from_numpy(data['type_mask'])
    model,extra=load_team_checkpoint(checkpoint,get_catalog(DATA),device='cpu')
    model.eval()
    metrics=[]
    details=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))['states']
    for i in range(len(cat)):
        c=cat[i:i+1];f=cont[i:i+1];v=valid[i:i+1];mask=masks[i:i+1]
        full=model.encode_tokens(c,f,v)
        lp=torch.log_softmax(model.type_head(full[:,0]).float().masked_fill(~mask,-1e9),-1)
        # Remove only other players' observations. Own input and own team copy stay fixed.
        ac=c.clone();af=f.clone();av=v.clone()
        ac[:,242:]=0;af[:,242:]=0;av[:,242:]=False
        for off in (242,363,484):av[:,off+1]=True
        ablated=model.encode_tokens(ac,af,av)
        ap=torch.log_softmax(model.type_head(ablated[:,0]).float().masked_fill(~mask,-1e9),-1)
        metrics.append(dict(details[i],type_kl=float((lp.exp()*(lp-ap)).sum()),
            max_probability_delta=float((lp.exp()-ap.exp()).abs().max()),
            relative_representation_change=float((full-ablated).norm()/full.norm().clamp_min(1e-9))))
    source=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['state_dict']
    distance=scale=0.
    for name,p in model.named_parameters():
        if name in source and not name.startswith('value_head.'):
            distance+=float((p-source[name]).square().sum());scale+=float(source[name].square().sum())
    result=dict(checkpoint=str(checkpoint),update=extra.get('update'),states=len(metrics),
        actor_relative_weight_change=(distance/max(scale,1e-12))**.5,
        team_output_weight_norm=float(model.team_out.weight.norm()),
        mean_type_kl=float(np.mean([r['type_kl'] for r in metrics])),
        max_probability_delta=max(r['max_probability_delta'] for r in metrics),per_state=metrics,
        interpretation='Sensitivity diagnostic, not a causal cooperation or win-rate claim.')
    output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='per_state'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--states',type=Path,required=True)
    p.add_argument('--capture',action='store_true');p.add_argument('--seed',type=int)
    p.add_argument('--mode',default='mode_multi_hard');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args();torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    if a.capture:
        if a.seed is None:p.error('--capture requires --seed')
        if a.states.exists():p.error('States already exist; reuse instead of overwriting')
        capture(a.states,a.seed,a.mode)
    if a.checkpoint:
        if not a.output:p.error('--checkpoint requires --output')
        inspect(a.states,a.checkpoint,a.output)
