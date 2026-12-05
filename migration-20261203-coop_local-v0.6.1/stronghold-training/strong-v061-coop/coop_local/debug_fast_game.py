import json
import sys
import numpy as np
import torch
from stronghold_rl.bc import load_checkpoint
from stronghold_rl.catalog import get_catalog
from stronghold_rl.codec import encode_frame_into
from stronghold_sim import RoomClient
from .bootstrap import CHECKPOINT,DATA,ADAPTER
from .fast_policy import FastPolicy


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    catalog=get_catalog(DATA)
    model,_=load_checkpoint(CHECKPOINT,catalog=catalog,device='cuda',dropout_override=0)
    model.eval();fast=FastPolicy(model,bf16=False)
    rng=np.random.default_rng(2200000 ^ 0x519A17)
    cat=np.empty((121,12),np.int32);cont=np.empty((121,28),np.float32);valid=np.empty(121,bool)
    prep=[0]*4;last_round=-1;max_error=0.;diffs=[];steps=0
    with RoomClient(worker_script=ADAPTER/'coop_worker.mjs') as room:
        frame=room.reset(2200000,'mode_multi_hard',0,compact=True)
        while not frame.get('terminal'):
            s=frame['seat'];r=frame['pub']['round']
            if r!=last_round:prep=[0]*4;last_round=r
            dec=encode_frame_into(frame,catalog,cat,cont,valid,prep_steps=prep[s])
            if frame['phase']=='PREP' and prep[s]>=80:
                action=dec.pick_force_unblock_action()
            else:
                c=torch.from_numpy(cat.copy())[None];f=torch.from_numpy(cont.copy())[None];v=torch.from_numpy(valid.copy())[None]
                u=torch.from_numpy(rng.random((1,4),dtype=np.float32))
                eager=model.act_batch_tensors(c,f,v,[dec.mask_spec],device='cuda',temperature=.7,sample_uniforms=u)
                replay=fast.act(c,f,v,[dec.mask_spec],u,.7)
                if '--mha-compare' in sys.argv:
                    torch.backends.mha.set_fastpath_enabled(True)
                    replay=model.act_batch_tensors(c,f,v,[dec.mask_spec],device='cuda',temperature=.7,sample_uniforms=u)
                    torch.backends.mha.set_fastpath_enabled(False)
                error=abs(eager['log_prob'][0]-replay['log_prob'][0]);max_error=max(error,max_error)
                keys=('a_type','a_src','a_tgt','a_opt')
                a=[eager[k][0] for k in keys];b=[replay[k][0] for k in keys]
                if a!=b or error>.0001:
                    diffs.append(dict(step=steps,round=r,seat=s,phase=frame['phase'],eager=a,fast=b,error=error))
                    print(json.dumps(diffs[-1]),flush=True)
                    if len(diffs)>=3:break
                action=dec.decode(*a)
            phase=frame['phase'];frame=room.step(frame['decision_id'],action,0)
            prep[s]+=int(phase=='PREP');steps+=1
        print(json.dumps({'steps':steps,'max_error':max_error,'differences':len(diffs),
                          'terminal':frame.get('terminal'),'victory':frame.get('victory'),
                          'actions_by_seat':frame.get('actionsBySeat')}))


if __name__=='__main__':main()
