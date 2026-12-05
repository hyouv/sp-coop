"""Compare graph replay to eager output, including an in-place weight update."""
import json
import time
import torch
from .test_contracts import Contracts
from .cuda_graph import RolloutGraphs


def main():
    Contracts.setUpClass()
    model=Contracts.model.cuda().eval()
    for p in model.parameters():p.requires_grad_(False)
    c=Contracts.cat.cuda().repeat(8,1,1)
    f=Contracts.cont.cuda().repeat(8,1,1)
    v=Contracts.valid.cuda().repeat(8,1)
    graph=RolloutGraphs(model,True)
    with torch.no_grad():
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            expected=model.encode_tokens(c,f,v);value=model._team_value.clone()
        actual,got=graph.forward(c,f,v)
        torch.testing.assert_close(expected,actual,atol=.02,rtol=.02)
        torch.testing.assert_close(value,got,atol=.02,rtol=.02)
        before=actual.clone()
        model.out_norm.bias.add_(.125)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            expected=model.encode_tokens(c,f,v)
        actual,_=graph.forward(c,f,v)
        torch.testing.assert_close(expected,actual,atol=.02,rtol=.02)
        assert (actual-before).abs().max()>.05,'Graph reused stale parameters'
        # A different number of live rows in the same padded capacity.
        actual,_=graph.forward(c[:5],f[:5],v[:5])
        torch.testing.assert_close(expected[:5],actual,atol=.02,rtol=.02)
        timings={}
        for label in ('eager','graph'):
            torch.cuda.synchronize();t=time.perf_counter()
            for _ in range(40):
                if label=='graph':graph.forward(c,f,v)
                else:
                    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):model.encode_tokens(c,f,v)
            torch.cuda.synchronize();timings[label]=(time.perf_counter()-t)*1000/40
    print(json.dumps({'checks':'passed','encoder_ms_batch8':timings,'speedup':timings['eager']/timings['graph']}))


if __name__=='__main__':main()
