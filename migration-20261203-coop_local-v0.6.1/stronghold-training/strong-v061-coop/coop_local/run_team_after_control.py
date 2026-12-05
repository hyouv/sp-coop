"""Run the next authorized experiment only after the control process exits cleanly."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil


def write(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf-8');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--control-pid',type=int,required=True);args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    control=root/'runs/own_critic_pilot'
    status=root/'runs/campaign_status.json'
    process=psutil.Process(args.control_pid)
    if 'coop_local.experiment' not in ' '.join(process.cmdline()) or 'own_critic_pilot' not in ' '.join(process.cmdline()):
        raise RuntimeError('PID does not belong to the expected control experiment')
    write(status,dict(phase='waiting_for_control',supervisor_pid=os.getpid(),control_pid=process.pid))
    print(f'Watching control PID {process.pid}; team experiment is queued, not running.',flush=True)
    while process.is_running():time.sleep(2)
    outcome=json.loads((control/'status.json').read_text(encoding='utf-8'))
    if outcome.get('phase')!='completed' or outcome.get('update')!=8:
        write(status,dict(phase='control_did_not_complete',outcome=outcome));raise RuntimeError(outcome)
    for process in psutil.process_iter(['name','cmdline']):
        cmd=' '.join(process.info['cmdline'] or [])
        if process.info['name']=='python.exe' and 'coop_local.experiment' in cmd and '--train-updates' in cmd:
            raise RuntimeError(f'Another training process is live: {process.pid}')
    out=root/'runs/team_pilot'
    if (out/'status.json').exists():raise RuntimeError('Team experiment already exists; inspect instead of restarting')
    out.mkdir(exist_ok=True)
    command=[sys.executable,'-u','-m','coop_local.experiment','--output',str(out),
             '--variant','team','--workers','24','--train-updates','8','--warmup-updates','2',
             '--episodes-per-update','24','--eval-every','4','--eval-episodes-per-mode','32',
             '--bf16','--fast-policy','--minibatch','256','--epochs','2','--min-batch','16','--batch-ms','4']
    with (out/'console.log').open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        write(status,dict(phase='team_training',supervisor_pid=os.getpid(),team_pid=child.pid,command=command))
        print(f'Started team attention experiment PID {child.pid}',flush=True)
        previous=None
        while child.poll() is None:
            try:
                state=json.loads((out/'status.json').read_text(encoding='utf-8'))
                key=(state.get('event') or state.get('phase'),state.get('update'))
                if key!=previous:
                    print(json.dumps(dict(event=key[0],update=key[1],pid=child.pid)),flush=True);previous=key
            except (FileNotFoundError,json.JSONDecodeError):pass
            time.sleep(2)
        write(status,dict(phase='team_exited',supervisor_pid=os.getpid(),team_pid=child.pid,exit_code=child.returncode))
        print(f'Team process exited: {child.returncode}',flush=True)
        if child.returncode:raise SystemExit(child.returncode)


if __name__=='__main__':main()
