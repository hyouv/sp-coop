"""Measure batch-size numerical sensitivity on the exact same real observations."""
import json
from pathlib import Path
import numpy as np
import torch

from stronghold_rl.catalog import get_catalog
from stronghold_rl.model import amp_autocast
from .bootstrap import DATA
from .team import load_team_checkpoint


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    model,_=load_team_checkpoint(Path('runs/team_pilot/update_0002.pt'),get_catalog(DATA),device='cuda')
    model.eval()
    d=np.load('runs/diagnostics/team_states.npz')
    c=torch.from_numpy(d['cat']).to('cuda');f=torch.from_numpy(d['cont']).to('cuda');v=torch.from_numpy(d['valid']).to('cuda')
    masks=torch.from_numpy(d['type_mask']).to('cuda')
    results=[]
    for bf16 in (False,True):
        for i in (4,8,12,16,20):
            reference=None
            for size in (4,8,16,32):
                with amp_autocast('cuda',bf16):
                    h=model.encode_tokens(c[i:i+1].expand(size,-1,-1),f[i:i+1].expand(size,-1,-1),v[i:i+1].expand(size,-1))
                    logits=model.type_head(h[:,0])[0].float()
                probability=torch.softmax(logits.masked_fill(~masks[i],-1e9),-1)
                if reference is None:reference=(h[0].float().clone(),logits.clone(),probability.clone())
                results.append(dict(bf16=bf16,state=i,batch=size,hidden_max_difference=float((h[0]-reference[0]).abs().max()),
                    logits_max_difference=float((logits-reference[1]).abs().max()),
                    probability_max_difference=float((probability-reference[2]).abs().max())))
    out={'reference_batch':4,'rows':results,'interpretation':'A numerical sensitivity probe; does not by itself attribute all whole-game divergence.'}
    Path('runs/diagnostics/batch_numerics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    for bf16 in (False,True):
        rows=[r for r in results if r['bf16']==bf16]
        print(json.dumps(dict(bf16=bf16,hidden_max_difference=max(r['hidden_max_difference'] for r in rows),
            logits_max_difference=max(r['logits_max_difference'] for r in rows),
            probability_max_difference=max(r['probability_max_difference'] for r in rows))),flush=True)


if __name__=='__main__':main()
