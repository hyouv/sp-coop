"""Bounded 24-process original-bot collection; complete rooms only, resumable."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import psutil
from .runtime import ROOT,ENGINE

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def inspect_raw(path):
    first=last=None
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            if first is None:first=json.loads(line)
            last=line
    terminal=json.loads(last)
    if first.get('schema')!='bot-layout-demonstration/3' or first.get('seats') not in (1,4) or not terminal.get('terminal'):raise ValueError(f'Incomplete teacher room: {path}')
    if terminal['examples']['unsupported']:raise ValueError(f"Unencodable teacher actions: {terminal['examples']['unsupported']}")
    return terminal
def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--workers',type=int,default=24)
    p.add_argument('--mode-mix',choices=['default','v4','solo'],default='default');p.add_argument('--rehearsal-hard',type=int,default=0)
    a=p.parse_args()
    d=a.dataset.resolve();d.mkdir(parents=True,exist_ok=True)
    for name in ('raw','logs'): (d/name).mkdir(exist_ok=True)
    if a.mode_mix=='solo':
        solo_modes=[f'mode_single_{k}' for k in range(1,9)]
        cases=[dict(mode=solo_modes[i%len(solo_modes)],seed=420200000+i,rehearsal=0) for i in range(600)]
        mode_counts={m:sum(1 for c in cases if c['mode']==m) for m in solo_modes}
        seats_count=1
    elif a.mode_mix=='v4':
        cases=[]
        for i in range(600):
            if i%2==0:mode='mode_multi_normal';reh=0
            elif (i//2)%10<7:mode='mode_multi_hard';reh=a.rehearsal_hard
            else:mode='mode_multi_abyss';reh=a.rehearsal_hard
            cases.append(dict(mode=mode,seed=420100000+i,rehearsal=reh))
        mode_counts={'mode_multi_normal':sum(1 for c in cases if c['mode']=='mode_multi_normal'),
                     'mode_multi_hard':sum(1 for c in cases if c['mode']=='mode_multi_hard'),
                     'mode_multi_abyss':sum(1 for c in cases if c['mode']=='mode_multi_abyss')}
        seats_count=4
    else:
        cases=[dict(mode='mode_multi_hard' if i%5==4 else 'mode_multi_normal',seed=420000000+i) for i in range(600)]
        mode_counts={'mode_multi_normal':480,'mode_multi_hard':120}
        seats_count=4
    quarantine=json.loads((d/'quarantined-cases.json').read_text(encoding='utf-8')) if (d/'quarantined-cases.json').exists() else []
    for excluded in quarantine:
        matches=[c for c in cases if c['mode']==excluded['mode'] and c['seed']==excluded['seed']]
        if len(matches)!=1 or not excluded.get('diagnostic') or not excluded.get('reason'):raise ValueError('Invalid documented quarantine')
        matches[0]['seed']=int(excluded['replacement_seed'])
    if len({(c['mode'],c['seed']) for c in cases})!=600:raise ValueError('Duplicate replacement seed')
    sources=[ROOT/'src/teacher_examples.mjs',ROOT/'src/teacher_context.mjs',ROOT/'src/inventory_view.mjs',ROOT/'src/bindings.mjs',ROOT/'src/layout_session.mjs',ROOT/'src/executor.mjs',ENGINE/'server/match/bot.js',ENGINE/'server/match/botBondGroups.js']
    manifest=dict(schema='bot-layout-dataset/1',rooms=600,seats=seats_count,modes=mode_counts,
        workers=a.workers,teacher='pinned-original-bot.js',bot_rehearsal=a.rehearsal_hard,turn_order='serial',cases=cases,
        source_sha256={str(x):sha(x) for x in sources})
    if quarantine:manifest['quarantined_cases']=quarantine
    if (d/'manifest.json').exists():
        previous=json.loads((d/'manifest.json').read_text(encoding='utf-8'))
        if previous!=manifest:
            proposed=dict(previous,cases=cases,quarantined_cases=quarantine)
            if not quarantine or proposed!=manifest:raise ValueError('Existing dataset manifest differs beyond the documented quarantine')
            history=d/f'manifest-before-quarantine-{len(quarantine)}.json'
            if history.exists():raise FileExistsError(history)
            atomic(history,previous);atomic(d/'manifest.json',manifest)
    else:atomic(d/'manifest.json',manifest)
    results=[];pending=[]
    for c in cases:
        path=d/'raw'/f"{c['mode']}_{c['seed']}.jsonl.gz"
        if path.exists():
            r=inspect_raw(path)
            if r['modeId']!=c['mode'] or r['seed']!=c['seed']:raise ValueError('Case mismatch')
            results.append(r)
        else:pending.append(c)
    def job(c):
        name=f"{c['mode']}_{c['seed']}";started=time.time()
        cmd=[os.environ.get('STRONGHOLD_NODE','node'),str(ROOT/'src/teacher_examples.mjs'),str(d/'raw'),c['mode'],str(c['seed'])]
        if c.get('rehearsal',0)>0:cmd.append(str(c['rehearsal']))
        with (d/'logs'/f'{name}.stdout').open('w',encoding='utf-8') as out,(d/'logs'/f'{name}.stderr').open('w',encoding='utf-8') as err:
            kw=dict(creationflags=subprocess.CREATE_NO_WINDOW) if hasattr(subprocess,'CREATE_NO_WINDOW') else {}
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=err,**kw)
            atomic(d/'logs'/f'{name}.process.json',dict(pid=proc.pid,started=started,case=c))
            rc=proc.wait()
        if rc:raise RuntimeError(f'Teacher failed: {name}; exit={rc}; see logs/{name}.stderr')
        r=inspect_raw(d/'raw'/f'{name}.jsonl.gz');r['seconds']=time.time()-started
        return r
    start=time.time();failure=None;active={};lastlog=0;process=psutil.Process()
    def status(phase):
        children=process.children(recursive=True);rss=sum(x.memory_info().rss for x in children if x.is_running())
        data=dict(phase=phase,pid=os.getpid(),host=socket.gethostname(),time=time.time(),elapsed=time.time()-start,completed=len(results),total=600,
            active=len(active),workers=a.workers,available_ram_gb=psutil.virtual_memory().available/2**30,rss_gb=rss/2**30,cpu_percent=psutil.cpu_percent(),
            economy=sum(r['examples']['economy'] for r in results),layouts=sum(r['examples']['layout'] for r in results),
            nontrivial_layouts=sum(r['examples']['nontrivial_layout'] for r in results),wins=sum(r['victory'] for r in results),error=failure)
        data['unobservable_temp_actions']=sum(r['examples'].get('unobservable_temp',0) for r in results)
        atomic(d/'status.json',data)
        with (d/'resources.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        print(json.dumps(data),flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        while pending or active:
            while pending and len(active)<a.workers and not failure and not (d/'stop.request').exists():
                if psutil.virtual_memory().available<3.5*2**30:break
                c=pending.pop(0);active[pool.submit(job,c)]=c
            if not active:
                if failure or (d/'stop.request').exists():break
                time.sleep(2)
            else:
                done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for future in done:
                    active.pop(future)
                    try:
                        r=future.result();results.append(r)
                        with (d/'results.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r)+'\n')
                    except BaseException as e:failure=repr(e)
            if time.time()-lastlog>=15:status('draining_after_error' if failure else 'collecting');lastlog=time.time()
            if failure and not active:break
    atomic(d/'completed_rooms.json',results)
    status('failed_paused' if failure else 'collected' if len(results)==600 else 'stopped_paused')
    if failure:raise RuntimeError(failure)

if __name__=='__main__':main()
