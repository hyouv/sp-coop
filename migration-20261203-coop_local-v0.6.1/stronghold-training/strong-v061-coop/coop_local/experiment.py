"""Reproducible evaluation and cooperative PPO experiment entry point."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

import numpy as np
import psutil
import torch
from stronghold_rl.bc import load_checkpoint
from stronghold_rl.catalog import get_catalog
from .bootstrap import CHECKPOINT, DATA
from .pool import CoopPool
from .process_usage import FamilyCpu


def emit(data):
    print(json.dumps(data,ensure_ascii=False),flush=True)


def atomic_json(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    temp.replace(path)


class Resources:
    def __init__(self,out):
        self.stop=threading.Event()
        self.out=out
        self.thread=threading.Thread(target=self.run,daemon=True)
    def run(self):
        psutil.cpu_percent()
        cpu=FamilyCpu()
        while not self.stop.wait(5):
            try:
                proc=psutil.Process()
                family=[proc]+proc.children(recursive=True)
                data={'time':time.time(),'cpu_percent':psutil.cpu_percent(),
                    'available_gb':psutil.virtual_memory().available/2**30,
                    'processes':len(family),'rss_gb':sum(p.memory_info().rss for p in family if p.is_running())/2**30}
                data.update(cpu.sample(family))
                gpu=subprocess.run(['nvidia-smi','-i',os.environ['ARK_GPU_UUID'],'--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if gpu.returncode==0:
                    vals=gpu.stdout.strip().split(',')
                    data.update(dict(zip(('gpu_percent','gpu_memory_mb','gpu_celsius','gpu_watts'),map(float,vals))))
                with (self.out/'resources.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
            except (psutil.Error,OSError,ValueError,subprocess.TimeoutExpired):
                pass
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join(10)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=CHECKPOINT)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--worker-priority',choices=['normal','below-normal'],default='normal')
    p.add_argument('--battle-audit',action='store_true',help='Record original battle outcomes and deployments for failure analysis')
    p.add_argument('--episodes-per-mode',type=int,default=16)
    p.add_argument('--modes',nargs='+',default=['mode_multi_hard','mode_multi_abyss'])
    p.add_argument('--seed',type=int,default=2200000)
    p.add_argument('--temperature',type=float,default=.7)
    p.add_argument('--prep-cap',type=int,default=80)
    p.add_argument('--bf16',action='store_true')
    p.add_argument('--cuda-graphs',action='store_true')
    p.add_argument('--fast-policy',action='store_true')
    p.add_argument('--min-batch',type=int,default=0)
    p.add_argument('--batch-ms',type=float,default=3)
    p.add_argument('--team',action='store_true')
    p.add_argument('--train-updates',type=int,default=0)
    p.add_argument('--variant',choices=['own','team'],default='team')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--verbose-games',action='store_true')
    p.add_argument('--episodes-per-update',type=int,default=24)
    p.add_argument('--minibatch',type=int,default=128)
    p.add_argument('--epochs',type=int,default=2)
    p.add_argument('--eval-every',type=int,default=5)
    p.add_argument('--eval-episodes-per-mode',type=int,default=16)
    p.add_argument('--actor-lr',type=float,default=1e-5)
    p.add_argument('--adapter-lr',type=float,default=1e-4)
    p.add_argument('--critic-lr',type=float,default=2e-4)
    p.add_argument('--warmup-updates',type=int,default=2)
    p.add_argument('--adapter-updates',type=int,default=0,
                   help='Additional updates after critic warmup with the original actor frozen')
    p.add_argument('--separate-grad-clips',action='store_true')
    p.add_argument('--override-learning-rates',action='store_true',
                   help='Explicitly replace saved optimizer learning rates when resuming')
    args=p.parse_args()
    if args.warmup_updates<0 or args.adapter_updates<0:
        p.error('Training stage lengths must be nonnegative')
    if args.adapter_updates and args.variant!='team':
        p.error('Adapter-only training requires the team variant')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'status.json').exists() and not args.resume:
        raise RuntimeError('Output already has a run; use a fresh directory or --resume')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261201)
    np.random.seed(20261201)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    catalog=get_catalog(DATA)
    if args.team or args.train_updates:
        from .team import load_team_checkpoint
        model,metadata=load_team_checkpoint(args.checkpoint,catalog,args.variant,'cuda')
    else:
        model,metadata=load_checkpoint(args.checkpoint,catalog=catalog,device='cuda',dropout_override=0)
    if args.adapter_updates and getattr(model,'variant',None)!='team':
        raise ValueError('Checkpoint variant cannot support adapter-only training')
    selection_path=args.output/'selection.json'
    if selection_path.exists() and not (args.output/'status.json').exists():
        chosen=json.loads(selection_path.read_text(encoding='utf-8'))['chosen']
        expected_score=chosen['wins']/chosen['games']
        if metadata.get('update')!=chosen['update'] or abs(metadata.get('best_score',-1)-expected_score)>1e-8:
            raise ValueError('Selected checkpoint metadata does not match completed validation evidence')
    if args.cuda_graphs:
        from .cuda_graph import RolloutGraphs
        model._rollout_accelerator=RolloutGraphs(model,args.bf16)
    if args.fast_policy:
        model._fast_policies={}
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config.update(pid=os.getpid(),checkpoint_update=metadata.get('update'),
                  parameters=sum(p.numel() for p in model.parameters()),break_cycles=False,
                  sampling_rng='per-room seed xor 0x519A17, four uniforms per model decision')
    config['effective_variant']=getattr(model,'variant','original')
    config['observation_tokens']=605 if args.team or args.train_updates else 121
    config['started_at']=time.time()
    config['mha_fastpath']=False
    config['matmul_tf32']=False
    root=Path(__file__).resolve().parents[1]
    snapshot=args.output/'source_snapshots'/str(time.time_ns())
    files=list((root/'coop_local').glob('*.py'))+list((root/'coop_local').glob('*.mjs'))+list((root/'coop_local/adapter').glob('*.mjs'))
    files += [root/'stronghold_rl/model.py',root/'stronghold_rl/codec.py']
    for source in files:
        destination=snapshot/source.relative_to(root)
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
    config['source_snapshot']=str(snapshot)
    previous_config=args.output/'config.json'
    if previous_config.exists():
        with (args.output/'config_history.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(json.loads(previous_config.read_text(encoding='utf-8')))+'\n')
    atomic_json(args.output/'config.json',config)
    atomic_json(args.output/'status.json',{'phase':'starting','pid':os.getpid(),'time':time.time()})
    emit(config)
    def progress(data):
        data=dict(data,pid=os.getpid(),time=time.time())
        atomic_json(args.output/'status.json',data)
        with (args.output/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        emit(data)
    def result(data):
        with (args.output/'results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        if args.verbose_games:emit(dict(event='game',**data))
    try:
        with Resources(args.output),CoopPool(args.workers,team=args.team or bool(args.train_updates),min_batch=args.min_batch,
                batch_ms=args.batch_ms,worker_priority=args.worker_priority,battle_audit=args.battle_audit) as pool:
            if args.train_updates:
                from .train import train
                train(model,catalog,pool,args,metadata,progress,result)
                return
            cases=[{'mode':m,'seed':args.seed+i} for i in range(args.episodes_per_mode) for m in args.modes]
            _,results,stats=pool.collect(model,cases,temperature=args.temperature,cap=args.prep_cap,bf16=args.bf16,result_callback=result,progress_callback=progress)
            stats['by_mode']={m:{'games':sum(r['mode']==m for r in results),
                'wins':sum(r['victory'] for r in results if r['mode']==m)} for m in args.modes}
            atomic_json(args.output/'summary.json',stats)
            atomic_json(args.output/'status.json',dict(phase='completed',pid=os.getpid(),time=time.time(),**stats))
            emit(dict(event='completed',**stats))
    except BaseException as e:
        atomic_json(args.output/'status.json',dict(phase='failed',pid=os.getpid(),time=time.time(),error=repr(e)))
        raise


if __name__=='__main__':main()
