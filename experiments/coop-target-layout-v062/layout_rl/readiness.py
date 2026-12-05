"""Bounded inference-only integration check; never calls optimizer.step()."""
import json
import argparse
import subprocess
import time
import torch
from .runtime import ROOT,DATA
from .experiment import configure,digest,source_check,atomic_json,emit
from .checkpoint import load
from .pool import LayoutPool
from .ppo import evaluate_rows,objective,advantages
from stronghold_rl.catalog import get_catalog
from stronghold_rl.model import amp_autocast

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--report-dir',type=__import__('pathlib').Path,default=ROOT/'reports')
    args=parser.parse_args();reports=args.report_dir.resolve();reports.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((ROOT/'config/train.json').read_text(encoding='utf-8'));configure(cfg['seed'])
    source=source_check();checkpoint=ROOT/'initial/random-full-inventory.pt';before=digest(checkpoint)
    start=time.time();model,optimizer,groups,payload=load(checkpoint,get_catalog(DATA),'cuda')
    assert payload['extra']['update']==0 and not optimizer.state
    torch.cuda.reset_peak_memory_stats()
    results_path=reports/'inference-smoke-results.jsonl'
    if results_path.exists():raise FileExistsError('Preserve previous smoke results before another check')
    def result(x):
        with results_path.open('a',encoding='utf-8') as f:f.write(json.dumps(x)+'\n')
    # Two complete rooms test terminal/worker/GAE plumbing. The small prep cap is
    # intentional to exercise forced-FINISH, layout and terminal paths cheaply.
    with LayoutPool(2,team=True,min_batch=2,batch_ms=4,trace_dir=reports/'layout_actions') as pool:
        episodes,results,stats=pool.collect(model,[dict(mode='mode_multi_normal',seed=39000101,split='readiness'),
            dict(mode='mode_multi_hard',seed=39000102,split='readiness')],version=0,temperature=1.,cap=12,
            training=True,bf16=True,device='cuda',result_callback=result,progress_callback=emit)
    flat,adv,ret=advantages(episodes)
    selected=[]
    for kind in ('economy','layout'):
        candidates=[i for i,r in enumerate(flat) if r['kind']==kind and (kind!='layout' or len(r['layout']['choices'])>0)]
        if not candidates:raise AssertionError(f'Smoke did not exercise nonempty {kind}')
        selected+=candidates[:4]
    rows=[flat[i] for i in selected]
    model.train()
    with amp_autocast('cuda',True):
        out=evaluate_rows(model,rows,'cuda')
        old=torch.tensor([r['old_log_prob'] for r in rows],device='cuda');old_value=torch.tensor([r['value'] for r in rows],device='cuda')
        loss,info=objective(out,old,old_value,adv[selected].to('cuda'),ret[selected].to('cuda'),cfg)
    differences=(out['log_prob']-old).detach()
    if float(differences.abs().max())>.05:raise AssertionError(f'BF16 probability mismatch {differences.tolist()}')
    loss.backward()
    grads={name:sum(float(p.grad.float().abs().sum()) for p in params if p.grad is not None) for name,params in groups.items()}
    assert all(v>0 for v in grads.values()),grads
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.zero_grad(set_to_none=True)
    assert not optimizer.state and before==digest(checkpoint)
    report=dict(status='ready_paused',training_updates=0,optimizer_steps=0,initial_checkpoint_sha256=before,
        initialization='random_all',parameters=sum(p.numel() for p in model.parameters()),
        smoke=dict(rooms=len(results),prep_cap=12,precision='bf16',rollout=stats,complete_trajectories=all(ep[-1]['done'] for ep in episodes)),
        bf16_joint_log_probability_max_error=float(differences.abs().max()),bf16_approx_kl=float(info['kl'].mean()),
        finite_backward_gradients=grads,peak_cuda_gb=torch.cuda.max_memory_allocated()/2**30,
        python_version=__import__('sys').version,torch_version=torch.__version__,cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),elapsed_seconds=time.time()-start,source=source)
    traces=[json.loads(line) for p in (reports/'layout_actions').glob('*.jsonl') for line in p.read_text(encoding='utf-8').splitlines()]
    assert len(traces)==stats['layout']['attempts']+stats['layout']['fallbacks']
    report['layout_traces_verified']=len(traces)
    atomic_json(reports/'training-readiness.json',report);emit(report)

if __name__=='__main__':main()
