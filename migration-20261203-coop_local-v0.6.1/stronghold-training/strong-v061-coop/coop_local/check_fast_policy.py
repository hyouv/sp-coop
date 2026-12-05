"""All 19 action types and all pointer stages, including six equipment options."""
import json
import torch
from stronghold_rl.codec import ActionMaskSpec
from .test_contracts import Contracts
from .fast_policy import FastPolicy


def main():
    Contracts.setUpClass()
    model=Contracts.model.cuda().eval()
    with torch.no_grad():
        model.type_head[-1].weight.zero_();model.type_head[-1].bias.zero_()
    src={1:[63,64],2:[12,13],6:[12,13],7:[58,59],9:[69,70],11:[12,13],12:[83,84],13:[75,76],14:[75,76],16:[0,1,2]}
    tgt={(6,12):[13,14],(6,13):[12,15],(7,58):[12,13],(7,59):[13,14]}
    opts={(t,s,d):(15 if t==6 else 63) for (t,s),ds in tgt.items() for d in ds}
    spec=ActionMaskSpec(bytes([1]*19),src,tgt,opts,model.num_bands)
    specs=[spec]*19
    c=Contracts.cat.repeat(19,1,1);f=Contracts.cont.repeat(19,1,1);v=Contracts.valid.repeat(19,1)
    uniforms=torch.tensor([[(i+.5)/19,.37,.43,.67] for i in range(19)])
    reports=[]
    for bf16 in (False,True):
        for temp in (1.,.7):
            old=model.act_batch_tensors(c,f,v,specs,device='cuda',amp_bf16=bf16,temperature=temp,sample_uniforms=uniforms)
            fast=FastPolicy(model,bf16=bf16,graphs=True)
            new=fast.act(c,f,v,specs,uniforms,temp)
            for k in ('a_type','a_src','a_tgt','a_opt'):assert old[k]==new[k],(bf16,temp,k,old[k],new[k])
            assert new['a_type']==list(range(19))
            for k in ('type_mask','src_mask','has_src','band_mask','has_band','tgt_mask','has_tgt','opt_mask','has_opt'):
                torch.testing.assert_close(old[k],new[k])
            error=max(abs(a-b) for a,b in zip(old['log_prob'],new['log_prob']))
            assert error<(0.025 if bf16 else .00005),(bf16,temp,error)
            # Replay after a parameter update: graphs may not freeze the policy.
            with torch.no_grad():
                model.type_head[-1].bias[0]+=.01
                model.critic_head[-1].bias.add_(.125)
            replay=fast.act(c,f,v,specs,uniforms,temp)
            fresh=model.act_batch_tensors(c,f,v,specs,device='cuda',amp_bf16=bf16,temperature=temp,sample_uniforms=uniforms)
            for k in ('a_type','a_src','a_tgt','a_opt'):assert replay[k]==fresh[k]
            assert max(abs(a-b) for a,b in zip(replay['log_prob'],fresh['log_prob']))<(0.025 if bf16 else .00005)
            assert max(abs(a-b) for a,b in zip(replay['value'],fresh['value']))<.005
            assert min(replay['value'])>.1,'Graph reused a stale critic'
            with torch.no_grad():
                model.type_head[-1].bias.zero_()
                model.critic_head[-1].bias.zero_()
            reports.append({'bf16':bf16,'temperature':temp,'max_logprob_error':error})
            del fast
    print(json.dumps({'all_action_types':19,'mask_and_sampling_checks':'passed','live_weight_replay':'passed','comparisons':reports}))


if __name__=='__main__':main()
