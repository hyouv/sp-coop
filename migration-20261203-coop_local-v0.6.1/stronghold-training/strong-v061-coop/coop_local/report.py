"""Compact, room-level statistics and paired validation comparisons."""
import argparse
import json
import math
from pathlib import Path
import statistics


def wilson(wins,n):
    if not n:return [0,1]
    p=wins/n;z=1.95996398454;d=1+z*z/n
    c=(p+z*z/(2*n))/d
    h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [c-h,c+h]


def load(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()] if path.exists() else []


def evaluation_rows(directory,update=None):
    rows=[r for r in load(directory/'results.jsonl') if r.get('split','validation')!='train']
    completed={int(p.stem.split('_')[-1]):json.loads(p.read_text(encoding='utf-8'))
               for p in directory.glob('validation_*.json')}
    summary=directory/'summary.json'
    if summary.exists():completed[0]=json.loads(summary.read_text(encoding='utf-8'))
    if update is None:update=max(completed,default=None)
    if update is None:return [],None
    if update not in completed:raise ValueError(f'Validation update {update} has not completed: {directory}')
    rows=[r for r in rows if r.get('update',0)==update]
    keys=[(r['mode'],r['seed']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError(f'Duplicate validation games: {directory}, update {update}')
    if len(rows)!=completed[update]['episodes']:
        raise ValueError(f'Incomplete validation records: {directory}, update {update}')
    return rows,update


def outcome_name(row):
    if row['hidden_cleared']:
        if not row['victory']:raise ValueError('Hidden clear cannot precede a main clear')
        return 'full_clear'
    if not row['victory']:
        return 'ordinary_loss' if row['rounds_passed']<13 else 'main_boss_loss'
    if 'hidden_reached' not in row:return 'unknown_hidden_status'
    return 'hidden_loss' if row['hidden_reached'] else 'main_clear_no_hidden'


def paired_result(group,base,field):
    matched=[r for r in group if (r['mode'],r['seed']) in base]
    gains=sum(r[field] and not base[r['mode'],r['seed']][field] for r in matched)
    losses=sum(not r[field] and base[r['mode'],r['seed']][field] for r in matched)
    discord=gains+losses
    p=min(1.,2*sum(math.comb(discord,k) for k in range(min(gains,losses)+1))/2**discord) if discord else 1.
    return {'games':len(matched),'gains':gains,'losses':losses,'mcnemar_exact_p':p}


def summarize(directory,baseline=None,update=None,baseline_update=None):
    all_rows=load(directory/'results.jsonl')
    rows,latest=evaluation_rows(directory,update)
    base_rows,base_update=evaluation_rows(baseline,baseline_update) if baseline else ([],None)
    resource=load(directory/'resources.jsonl')
    out={'run':str(directory),'validation_update':latest,'baseline_update':base_update,
         'modes':{},'completed_games':len(all_rows),
         'resource_scope':'Whole run, pooled across phases and resumes; use resource_report segments for configuration-specific usage.',
         'metric_definitions':{'win_rate':'Main Boss clear, including hidden-entry failure or hidden combat defeat.',
             'full_clear_rate':'Hidden Boss defeated; denominator is all evaluated games.'}}
    for mode in ('mode_multi_hard','mode_multi_abyss'):
        group=[r for r in rows if r['mode']==mode];n=len(group);wins=sum(r['victory'] for r in group)
        by_boss={}
        for r in group:
            b=by_boss.setdefault(r['boss'],{'games':0,'wins':0})
            b['games']+=1;b['wins']+=int(r['victory'])
        full=sum(r['hidden_cleared'] for r in group)
        outcomes={key:0 for key in ('ordinary_loss','main_boss_loss','main_clear_no_hidden','hidden_loss','full_clear','unknown_hidden_status')}
        for r in group:outcomes[outcome_name(r)]+=1
        hidden_known=all('hidden_reached' in r for r in group)
        hidden_entries=sum(r.get('hidden_reached',False) for r in group) if hidden_known else None
        out['modes'][mode]={'games':n,'wins':wins,'win_rate':wins/max(1,n),'wilson95':wilson(wins,n),
            'hidden_clears':full,'full_clear_rate':full/max(1,n),'full_clear_wilson95':wilson(full,n),
            'hidden_reached':hidden_entries,'outcomes':outcomes,
            'hidden_entry_rate_given_main_clear':hidden_entries/wins if hidden_known and wins else None,
            'hidden_clear_rate_given_entry':full/hidden_entries if hidden_entries else None,
            'forced':sum(sum(r['forced']) for r in group),
            'rejected':sum(r['rejected'] for r in group),'by_boss':by_boss}
        reached=sum(r['rounds_passed']>=13 for r in group)
        failures={}
        for r in group:
            if not r['victory']:
                key=str(r['rounds_passed']);failures[key]=failures.get(key,0)+1
        out['modes'][mode].update(passed_round_13=reached,
            win_rate_after_round_13=wins/reached if reached else None,
            failure_by_rounds_passed=failures)
        if baseline:
            base={(r['mode'],r['seed']):r for r in base_rows}
            out['modes'][mode]['paired']=paired_result(group,base,'victory')
            out['modes'][mode]['full_clear_paired']=paired_result(group,base,'hidden_cleared')
    for key in ('cpu_percent','gpu_percent','rss_gb','available_gb','gpu_memory_mb','gpu_celsius','gpu_watts'):
        values=[r[key] for r in resource if key in r]
        if values:out[key]={'median':statistics.median(values),'max':max(values),'min':min(values)}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--update',type=int);p.add_argument('--baseline-update',type=int)
    a=p.parse_args();r=summarize(a.run,a.baseline,a.update,a.baseline_update);text=json.dumps(r,ensure_ascii=False,indent=2)
    if a.output:a.output.write_text(text,encoding='utf-8')
    print(text)
