"""Optional CUDA graph replay for rollout encoders; optimizer weights stay live.

Captures only the neural encoder/value computation. Game logic, legality masks
and random action sampling remain on their original paths.
"""
import torch


class RolloutGraphs:
    def __init__(self,model,bf16=True):
        self.model=model
        self.bf16=bf16
        self.cache={}

    def forward(self,cat,cont,valid):
        n=cat.shape[0]
        capacity=max(4,1<<(n-1).bit_length())
        key=(capacity,cat.shape[1],self.bf16)
        if key not in self.cache:
            c=cat[-1:].expand(capacity,-1,-1).clone()
            f=cont[-1:].expand(capacity,-1,-1).clone()
            v=valid[-1:].expand(capacity,-1).clone()
            # Disabling the autocast weight cache is essential: every replay must
            # read current FP32 parameters after PPO has updated them in place.
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.bf16,cache_enabled=False):
                for _ in range(3):
                    h=self.model.encode_tokens(c,f,v)
                    value=self.model.predict_values(h[:,1])
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.bf16,cache_enabled=False):
                h=self.model.encode_tokens(c,f,v)
                value=self.model.predict_values(h[:,1])
            self.cache[key]=(graph,c,f,v,h,value)
        graph,c,f,v,h,value=self.cache[key]
        c[:n].copy_(cat);f[:n].copy_(cont);v[:n].copy_(valid)
        if n<capacity:
            c[n:].copy_(cat[-1:]);f[n:].copy_(cont[-1:]);v[n:].copy_(valid[-1:])
        graph.replay()
        return h[:n],value[:n]
