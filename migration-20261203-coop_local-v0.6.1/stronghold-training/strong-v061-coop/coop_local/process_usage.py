"""CPU accounting for one training process tree, separate from host load."""
import argparse
import json
from pathlib import Path
import time

import psutil


class FamilyCpu:
    def __init__(self):
        self.previous={};self.timestamp=None

    def sample(self,family):
        now=time.monotonic();current={}
        for proc in family:
            try:
                times=proc.cpu_times()
                current[(proc.pid,proc.create_time())]=times.user+times.system
            except psutil.Error:pass
        if self.timestamp is None:
            result={}
        else:
            elapsed=max(1e-9,now-self.timestamp)
            used=sum(max(0,seconds-self.previous[key]) for key,seconds in current.items() if key in self.previous)
            cores=used/elapsed
            result={'family_cpu_cores':cores,'family_cpu_percent':100*cores/(psutil.cpu_count() or 1)}
        self.timestamp=now;self.previous=current
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=psutil.Process(a.pid)
    if 'coop_local.experiment' not in ' '.join(root.cmdline()):raise RuntimeError('PID is not a cooperative experiment')
    meter=FamilyCpu();psutil.cpu_percent()
    print(json.dumps({'watching_pid':root.pid}),flush=True)
    while root.is_running():
        try:
            family=[root]+root.children(recursive=True)
            data={'time':time.time(),'pid':root.pid,'cpu_percent':psutil.cpu_percent(),**meter.sample(family)}
            with a.output.open('a',encoding='utf-8') as f:f.write(json.dumps(data)+'\n')
        except psutil.NoSuchProcess:break
        time.sleep(5)
    print(json.dumps({'exited_pid':a.pid}),flush=True)
