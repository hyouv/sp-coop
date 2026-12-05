"""Verify Windows priority on actual persistent workers, then close only those workers."""
import json
import os
import psutil

from .pool import CoopPool


def main():
    if os.name!='nt':raise RuntimeError('This check is specific to the local Windows experiment')
    report=[]
    for mode,want in [('normal',psutil.NORMAL_PRIORITY_CLASS),('below-normal',psutil.BELOW_NORMAL_PRIORITY_CLASS)]:
        with CoopPool(workers=1,team=True,worker_priority=mode) as pool:
            child=psutil.Process(pool.procs[0].pid)
            nodes=[p for p in child.children(recursive=True) if p.name()=='node.exe']
            assert len(nodes)==1,[(p.pid,p.name()) for p in child.children(recursive=True)]
            actual=nodes[0].nice()
            assert actual==want,(mode,actual,want)
            report.append(dict(requested=mode,node_pid=nodes[0].pid,observed_priority=int(actual)))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
