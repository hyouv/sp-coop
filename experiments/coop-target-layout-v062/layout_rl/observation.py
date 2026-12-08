"""Five variable-length inventory views, padded per batch without truncation."""
import numpy as np
import torch
from .inventory_codec import encode_frame_into, CONT_DIM
from .inventory_team import encode_team_into

def encode_observation(frame,catalog,prep,layout=False):
    if frame.get('inventory_schema')!='full-engine-inventory/1':raise ValueError('Full inventory schema is required')
    views=[frame['own']]+[p['own'] for p in frame['team']]
    n=121+max(max(0,len(v.get('temp') or [])-5) for v in views)
    cat=np.zeros((5*n,12),np.int32);cont=np.zeros((5*n,CONT_DIM),np.float32);valid=np.zeros(5*n,bool)
    dec=encode_frame_into(frame,catalog,cat[:n],cont[:n],valid[:n],prep_steps=prep[frame['seat']])
    encode_team_into(frame,catalog,cat[n:],cont[n:],valid[n:],prep,own_encoded=(cat[:n],cont[:n],valid[:n]))
    if layout:cont[::n,0]=1.
    return (cat,cont,valid),dec

def pack_observations(observations):
    lengths=[len(o[0]) for o in observations]
    if lengths and min(lengths)==max(lengths):
        return (
            torch.stack([torch.as_tensor(o[0]).to(torch.int16) for o in observations]),
            torch.stack([torch.as_tensor(o[1]).to(torch.float32) for o in observations]),
            torch.stack([torch.as_tensor(o[2]).to(torch.bool) for o in observations]),
        )
    n=max(lengths)//5;result=[]
    for column,tail,dtype in ((0,(12,),torch.int16),(1,(CONT_DIM,),torch.float32),(2,(),torch.bool)):
        out=torch.zeros((len(observations),5,n,*tail),dtype=dtype)
        for i,o in enumerate(observations):
            arr=torch.as_tensor(o[column]);m=len(arr)//5
            out[i,:,:m]=arr.reshape(5,m,*tail)
        result.append(out.reshape(len(observations),5*n,*tail))
    return tuple(result)

def pad_pointer_mask(mask,n):
    if len(mask)>n:
        # Collection batches may be longer than this row's original inventory.
        # Remove only false batch padding; a legal out-of-view action is an error.
        if mask[n:].any():raise ValueError('Pointer mask exceeds observation size')
        return mask[:n]
    if len(mask)==n:return mask
    return torch.cat((mask,torch.zeros(n-len(mask),dtype=torch.bool)))
