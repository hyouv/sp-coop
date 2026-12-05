"""Supervise one sequential local experiment without overlapping training jobs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from .report import evaluation_rows


def write(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(path)


def select_checkpoint(root,sources):
    candidates=[]
    for source in sources:
        directory=root/source
        state=json.loads((directory/'status.json').read_text(encoding='utf-8'))
        if state.get('phase')!='completed':raise RuntimeError(f'Selection source is still active: {directory}')
        checkpoints=[]
        for path in directory.glob('validation_*.json'):
            update=int(path.stem.split('_')[-1])
            rows,_=evaluation_rows(directory,update)
            if len(rows)!=64:raise RuntimeError('Pilot selection requires exactly 64 completed games')
            modes={m:[r for r in rows if r['mode']==m] for m in ('mode_multi_hard','mode_multi_abyss')}
            if any(len(group)!=32 for group in modes.values()):
                raise RuntimeError('Pilot checkpoint selection requires the same 32 seeds per mode')
            if any({r['seed'] for r in group}!=set(range(2200000,2200032)) for group in modes.values()):
                raise RuntimeError('Checkpoint selection seed set differs from the development protocol')
            checkpoints.append(dict(run=source,update=update,games=len(rows),wins=sum(r['victory'] for r in rows),
                by_mode={m:sum(r['victory'] for r in group) for m,group in modes.items()}))
        if not checkpoints:raise RuntimeError(f'No completed validation: {source}')
        # Match train.py: best.pt keeps the earliest checkpoint in an exact score tie.
        candidate=max(checkpoints,key=lambda r:(r['wins']/r['games'],-r['update']))
        candidate['checkpoint']=str(directory/'best.pt')
        if not Path(candidate['checkpoint']).is_file():raise FileNotFoundError(candidate['checkpoint'])
        candidates.append(candidate)
    chosen=max(candidates,key=lambda r:(r['wins']/r['games'],min(r['by_mode'].values()),-r['update']))
    return dict(chosen=chosen,candidates=candidates,
        method='Per-run earliest highest development win rate; across runs break equal scores by worst-mode wins, then earlier update.',
        used_holdout=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True)
    a=p.parse_args();plan=json.loads(a.plan.read_text(encoding='utf-8'))
    root=Path(__file__).resolve().parents[1]
    previous=root/plan['previous_run'];output=root/plan['output']
    status=a.plan.with_suffix('.status.json')
    process=psutil.Process(plan['previous_pid'])
    command=' '.join(process.cmdline())
    if 'coop_local.experiment' not in command or previous.name not in command:
        raise RuntimeError('Previous PID does not match the specified experiment')
    write(status,dict(phase='waiting',supervisor_pid=os.getpid(),previous_pid=process.pid))
    print(f'Watching experiment PID {process.pid}; next run is queued.',flush=True)
    while process.is_running():time.sleep(2)
    state=json.loads((previous/'status.json').read_text(encoding='utf-8'))
    if state.get('phase')!='completed' or state.get('update')!=plan['previous_update']:
        write(status,dict(phase='previous_run_incomplete',state=state));raise RuntimeError(state)
    for proc in psutil.process_iter(['name','cmdline']):
        cmd=' '.join(proc.info['cmdline'] or [])
        if proc.info['name']=='python.exe' and 'coop_local.experiment' in cmd and '--train-updates' in cmd:
            raise RuntimeError(f'Another training process is live: {proc.pid}')
    if (output/'status.json').exists():raise RuntimeError('Output already has an experiment; inspect it first')
    output.mkdir(parents=True,exist_ok=True)
    arguments=plan['arguments']
    if plan.get('select_from'):
        if '--checkpoint' in arguments or '--resume' in arguments:
            raise ValueError('Automatic selection supplies checkpoint and resume arguments')
        selection=select_checkpoint(root,plan['select_from'])
        checkpoint=output/'starting_checkpoint.pt'
        shutil.copy2(selection['chosen']['checkpoint'],checkpoint)
        shutil.copy2(checkpoint,output/'best.pt')
        write(output/'selection.json',selection)
        print(json.dumps(dict(event='checkpoint_selected',**selection['chosen'])),flush=True)
        arguments=['--checkpoint',str(checkpoint),'--resume',*arguments]
    command=[sys.executable,'-u','-m','coop_local.experiment','--output',str(output),*arguments]
    with (output/'console.log').open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(status,dict(phase='running',supervisor_pid=os.getpid(),child_pid=child.pid,command=command))
        print(f'Started {output.name}, PID {child.pid}',flush=True)
        last=None
        while child.poll() is None:
            try:
                state=json.loads((output/'status.json').read_text(encoding='utf-8'))
                key=(state.get('event') or state.get('phase'),state.get('update'))
                if key!=last:print(json.dumps(dict(event=key[0],update=key[1],pid=child.pid)),flush=True);last=key
            except (FileNotFoundError,json.JSONDecodeError):pass
            time.sleep(2)
        state=json.loads((output/'status.json').read_text(encoding='utf-8'))
        write(status,dict(phase='exited',child_pid=child.pid,exit_code=child.returncode,outcome=state))
        print(json.dumps(dict(event='exited',exit_code=child.returncode,outcome=state)),flush=True)
        if child.returncode:raise SystemExit(child.returncode)


if __name__=='__main__':main()
