"""Durable fixed-development-set patience; never counts partial/duplicate evaluations."""
import json,math,re
from pathlib import Path

def plateau_status(output,cfg):
    if not cfg.get('run_until_plateau'):return None
    best=float(cfg['plateau_baseline_score']);stale=0;last_improvement=cfg.get('plateau_baseline_update',0);history=[]
    expected=cfg['eval_episodes_per_mode']*len(cfg['eval_modes'])
    files=[]
    for path in Path(output).glob('validation_*.json'):
        match=re.fullmatch(r'validation_(\d+)\.json',path.name)
        if match and int(match[1])>=cfg['plateau_start_update']:files.append((int(match[1]),path))
    for number,path in sorted(files):
        if number%cfg['eval_every']:continue
        data=json.loads(path.read_text(encoding='utf-8'));score=float(data['win_rate'])
        if not math.isfinite(score) or not 0<=score<=1 or data['episodes']!=expected or data.get('sim_errors',0):
            raise ValueError(f'Invalid completed development evaluation: {path}')
        if set(data['by_mode'])!=set(cfg['eval_modes']):raise ValueError('Development mode set changed')
        improved=score>best
        if improved:best=score;stale=0;last_improvement=number
        else:stale+=1
        history.append(dict(update=number,score=score,improved=improved,consecutive_non_improving=stale))
    return dict(metric='fixed_development_main_clear_rate',best_score=best,last_improvement_update=last_improvement,
        consecutive_non_improving=stale,patience=cfg['plateau_patience'],stop=stale>=cfg['plateau_patience'],
        anchor_update=cfg['plateau_start_update'],evaluations=history)
