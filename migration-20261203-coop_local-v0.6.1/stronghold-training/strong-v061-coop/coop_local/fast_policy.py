"""GPU-only hierarchical action decoding with the exact existing legal tree.

Dense prefix masks replace intermediate GPU-to-CPU synchronization. Actor,
pointer scores, temperature and joint T=1 log probabilities remain unchanged.
"""
import numpy as np
import torch
from torch.nn import functional as F


def dense_masks(specs):
    b=len(specs)
    types=np.zeros((b,19),bool)
    sources=np.zeros((b,19,121),bool)
    targets=np.zeros((b,19,121,121),bool)
    options=np.zeros((b,19,121,121),np.uint8)
    for i,spec in enumerate(specs):
        types[i]=np.frombuffer(spec.type_mask_bytes,dtype=np.bool_)
        for t,srcs in spec.src_keys.items():sources[i,t,srcs]=True
        for (t,s),tgts in spec.tgt_keys.items():targets[i,t,s,tgts]=True
        for (t,s,d),bits in spec.opt_bits.items():options[i,t,s,d]=bits
    return tuple(torch.from_numpy(a) for a in (types,sources,targets,options))


def draw(logits,mask,active,uniform,temperature):
    first=torch.arange(logits.shape[-1],device=logits.device)==0
    safe=mask | ((~active)[:,None]&first[None])
    raw=logits.float().masked_fill(~safe,-1e9)
    lp=F.log_softmax(raw,-1)
    entropy=-(lp*lp.exp()).sum(-1)*active
    probs=F.softmax((logits.float()/temperature).masked_fill(~safe,-1e9),-1)
    uniform=uniform.clamp(torch.finfo(torch.float32).eps,1-torch.finfo(torch.float32).eps)
    idx=(probs.cumsum(-1)<uniform[:,None]).sum(-1).clamp_max(logits.shape[-1]-1)
    chosen=lp.gather(1,idx[:,None]).squeeze(1)*active
    return idx,chosen,entropy


def neural_forward(model,cat,cont,valid,types,sources,targets,options,uniforms,temperature):
    h=model.encode_tokens(cat,cont,valid)
    value=model.predict_values(h[:,1])
    ar=torch.arange(h.shape[0],device=h.device)
    all_active=torch.ones(h.shape[0],dtype=torch.bool,device=h.device)
    t,lp,ent=draw(model.type_head(h[:,0]),types,all_active,uniforms[:,0],temperature)
    ctx=model.src_ctx_proj(torch.cat((h[:,0],model.type_emb(t)),-1))
    src_logits=torch.einsum('bd,bnd->bn',ctx,model.src_key_proj(h))*model._scale
    band_logits=F.pad(model.band_head(ctx),(0,121-model.num_bands),value=-1e9)
    is_band=t==16
    src_logits=torch.where(is_band[:,None],band_logits,src_logits)
    sm=sources[ar,t]
    active_src=sm.any(-1)
    s,ls,es=draw(src_logits,sm,active_src,uniforms[:,1],temperature)
    ctx2=model.tgt_ctx_proj(torch.cat((ctx,h[ar,s]),-1))
    tgt_logits=torch.einsum('bd,bnd->bn',ctx2,model.tgt_key_proj(h))*model._scale
    tm=targets[ar,t,s]
    active_tgt=tm.any(-1)
    d,ld,ed=draw(tgt_logits,tm,active_tgt,uniforms[:,2],temperature)
    ctx3=model.opt_ctx_proj(torch.cat((ctx2,h[ar,d]),-1))
    opt_logits=torch.where((t==7)[:,None],model.replace_head(ctx3),model.dir_head(ctx3))
    bits=options[ar,t,s,d]
    om=(bits[:,None].long() & (1<<torch.arange(6,device=h.device))[None])!=0
    active_opt=om.any(-1)
    o,lo,eo=draw(opt_logits,om,active_opt,uniforms[:,3],temperature)
    a_s=torch.where(active_src,s,-1);a_d=torch.where(active_tgt,d,-1);a_o=torch.where(active_opt,o,-1)
    scalars=torch.stack((t.float(),a_s.float(),a_d.float(),a_o.float(),lp+ls+ld+lo,ent+es+ed+eo,value),1)
    has_band=active_src&is_band;has_src=active_src&~is_band
    masks=torch.cat((types,sm&has_src[:,None],sm[:,:model.num_bands]&has_band[:,None],tm,om,
                     torch.stack((has_src,has_band,active_tgt,active_opt),1)),1)
    return scalars,masks


class FastPolicy:
    def __init__(self,model,bf16=True,graphs=True):
        self.model=model;self.bf16=bf16;self.graphs=graphs;self.cache={}

    def _forward(self,inputs,temperature):
        n=inputs[0].shape[0]
        capacity=max(4,1<<(n-1).bit_length())
        key=(capacity,inputs[0].shape[1],temperature,self.bf16)
        if not self.graphs:
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.bf16,cache_enabled=False):
                return neural_forward(self.model,*inputs,temperature)
        if key not in self.cache:
            static=[x[-1:].expand(capacity,*x.shape[1:]).clone() for x in inputs]
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.bf16,cache_enabled=False):
                for _ in range(3):out=neural_forward(self.model,*static,temperature)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.bf16,cache_enabled=False):
                out=neural_forward(self.model,*static,temperature)
            self.cache[key]=(graph,static,out)
        graph,static,out=self.cache[key]
        for target,source in zip(static,inputs):
            target[:n].copy_(source)
            if n<capacity:target[n:].copy_(source[-1:])
        graph.replay()
        return out[0][:n],out[1][:n]

    @torch.no_grad()
    def act(self,cat,cont,valid,specs,uniforms,temperature):
        cpu=[cat,cont,valid,*dense_masks(specs),uniforms]
        # One forward graph and two bulk returns, no intermediate CPU decisions.
        inputs=[x.to('cuda',non_blocking=True) for x in cpu]
        scalars,masks=self._forward(inputs,temperature)
        scalars=scalars.cpu().tolist();masks=masks.cpu()
        out={k:[int(x[j]) for x in scalars] for j,k in enumerate(('a_type','a_src','a_tgt','a_opt'))}
        out.update({k:[x[j+4] for x in scalars] for j,k in enumerate(('log_prob','entropy','value'))})
        offset=0
        for key,width in (('type_mask',19),('src_mask',121),('band_mask',self.model.num_bands),('tgt_mask',121),('opt_mask',6)):
            out[key]=masks[:,offset:offset+width];offset+=width
        for j,key in enumerate(('has_src','has_band','has_tgt','has_opt')):out[key]=masks[:,offset+j]
        return out
