"""Lossless parallel tensorization of a completed teacher dataset."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time
from .collect_teacher import atomic,sha
from .teacher_data import write_shard,read_shard

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    d=a.dataset.resolve();manifest=json.loads((d/'manifest.json').read_text(encoding='utf-8'))
    if json.loads((d/'status.json').read_text())['phase']!='collected':raise ValueError('Collect all 600 rooms first')
    encoded=d/'encoded';encoded.mkdir(exist_ok=True);results=[];start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={}
        for c in manifest['cases']:
            name=f"{c['mode']}_{c['seed']}";dest=encoded/f'{name}.pkl.gz';raw=d/'raw'/f'{name}.jsonl.gz'
            if dest.exists():
                rows,summary=read_shard(dest);results.append(dict(path=str(dest),samples=len(rows),**summary));del rows
            else:futures[pool.submit(write_shard,raw,dest)]=name
        for f in as_completed(futures):
            results.append(f.result())
            status=dict(phase='encoding',completed=len(results),total=600,elapsed=time.time()-start)
            atomic(d/'encoding-status.json',status)
            if len(results)%10==0:print(json.dumps(status),flush=True)
    if len(results)!=600:raise ValueError('Encoded room count mismatch')
    results.sort(key=lambda r:r['seed'])
    report=dict(phase='encoded',rooms=600,samples=sum(r['samples'] for r in results),
        economy=sum(r['examples']['economy'] for r in results),layouts=sum(r['examples']['layout'] for r in results),
        nontrivial_layouts=sum(r['examples']['nontrivial_layout'] for r in results),elapsed=time.time()-start,
        unobservable_temp_actions=sum(r['examples'].get('unobservable_temp',0) for r in results),
        manifest_sha256=sha(d/'manifest.json'),shards=[dict(path=r['path'],sha256=sha(r['path']),seed=r['seed'],mode=r['modeId'],samples=r['samples']) for r in results])
    atomic(d/'encoding-report.json',report);atomic(d/'encoding-status.json',{k:v for k,v in report.items() if k!='shards'})
    print(json.dumps({k:v for k,v in report.items() if k!='shards'}),flush=True)

if __name__=='__main__':main()
