"""Attribute sampled resource usage to actual rollout/optimization phases."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import statistics

from .report import load


def phase_statistics(grouped):
    result={}
    for phase,rows in grouped.items():
        stats={'samples':len(rows)}
        for key in ('cpu_percent','family_cpu_percent','family_cpu_cores','gpu_percent','rss_gb','available_gb','gpu_memory_mb','gpu_celsius','gpu_watts'):
            vals=[r[key] for r in rows if r.get(key) is not None]
            if vals:stats[key]={'median':statistics.median(vals),'min':min(vals),'max':max(vals)}
        result[phase]=stats
    return result


def summarize(directory,samples='resources.jsonl'):
    events=load(directory/'events.jsonl')
    configs=load(directory/'config_history.jsonl')
    current=directory/'config.json'
    if current.exists():configs.append(json.loads(current.read_text(encoding='utf-8')))
    configs=sorted({c['started_at']:c for c in configs if 'started_at' in c}.values(),key=lambda c:c['started_at'])
    config_times=[c['started_at'] for c in configs]
    # A resumed process starts a fresh startup phase, even if the previous
    # process's final phase was checkpoint writing or validation.
    boundaries=[(t,'startup_or_unclassified') for t in config_times];starts={}
    phases={'collecting':'rollout','optimizing':'optimizer','update':'checkpoint','validation':'checkpoint'}
    for event in events:
        kind=event.get('event')
        if kind in phases:boundaries.append((event['time'],phases[kind]))
        if kind=='rollout_progress' and event.get('stage')=='validation':
            starts.setdefault(('validation',event.get('update')),event['time']-event['seconds'])
        elif kind=='rollout_progress' and 'stage' not in event:
            starts.setdefault(('evaluation',0),event['time']-event['seconds'])
    boundaries += [(t,phase) for (phase,_),t in starts.items()]
    boundaries.sort(key=lambda x:x[0])
    times=[x[0] for x in boundaries]
    grouped={};segmented=[{} for _ in configs]
    for sample in load(directory/samples):
        idx=bisect_right(times,sample['time'])-1
        phase=boundaries[idx][1] if idx>=0 else 'startup_or_unclassified'
        grouped.setdefault(phase,[]).append(sample)
        segment=bisect_right(config_times,sample['time'])-1
        if segment>=0:segmented[segment].setdefault(phase,[]).append(sample)
    result={'run':str(directory),'samples_file':samples,'sampling':'Approximately every five seconds; GPU utilization is an instantaneous sample.',
            'phases':phase_statistics(grouped),'updates':[], 'segments':[],
            'aggregate_note':('Pooled phases mix process/configuration segments; use segments for worker-count comparisons.' if len(configs)>1
                else 'One recorded configuration segment.' if configs else 'No configuration timestamps; process segmentation is unavailable.')}
    for index,(config,groups) in enumerate(zip(configs,segmented)):
        result['segments'].append({k:config.get(k) for k in ('pid','workers','worker_priority','min_batch','batch_ms','bf16','started_at')}
            | {'ended_at':config_times[index+1] if index+1<len(config_times) else None,'phases':phase_statistics(groups)})
    update_times={e['update']:e['time'] for e in events if e.get('event')=='update'}
    for row in load(directory/'updates.jsonl'):
        segment=bisect_right(config_times,update_times.get(row['update'],float('-inf')))-1
        config=configs[segment] if segment>=0 else {}
        result['updates'].append({k:row.get(k) for k in ('update','stage','transitions','optimizer_seconds','peak_cuda_gb')}
            | {'rollout_seconds':row['rollout']['elapsed_sec'],'actions_per_sec':row['rollout']['actions_per_sec'],
               'workers':config.get('workers'),'pid':config.get('pid')})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--samples',default='resources.jsonl')
    a=p.parse_args();result=summarize(a.run,a.samples)
    if a.output:a.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
