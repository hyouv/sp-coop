"""Freeze the development-selected candidate, then run a paired untouched holdout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from .bootstrap import CHECKPOINT
from .report import evaluation_rows, summarize
from .run_after import write


def checked_development_rows(directory, update):
    rows, _ = evaluation_rows(directory, update)
    expected = {(mode, seed) for mode in ('mode_multi_hard', 'mode_multi_abyss')
                for seed in range(2200000, 2200032)}
    if len(rows) != 64 or {(r['mode'], r['seed']) for r in rows} != expected:
        raise ValueError('Candidate evidence differs from the completed development protocol')
    return rows


def resolve_evidence(root, directory, metadata):
    update = int(metadata['update'])
    if (directory / f'validation_{update:04d}.json').exists():
        evidence = directory
    else:
        # A resumed run can retain its starting checkpoint as best.pt.
        selection = json.loads((directory / 'selection.json').read_text(encoding='utf-8'))
        if selection['chosen']['update'] != update or selection.get('used_holdout') is not False:
            raise ValueError('Inherited checkpoint does not match its selection record')
        evidence = root / selection['chosen']['run']
    rows = checked_development_rows(evidence, update)
    wins = sum(r['victory'] for r in rows)
    if abs(float(metadata['best_score']) - wins / len(rows)) > 1e-8:
        raise ValueError('Best checkpoint score disagrees with completed development games')
    return dict(run=str(evidence), update=update, wins=wins, games=len(rows),
                by_mode={mode:sum(r['victory'] for r in rows if r['mode'] == mode)
                         for mode in ('mode_multi_hard', 'mode_multi_abyss')})


def ensure_idle():
    for proc in psutil.process_iter(['name', 'cmdline']):
        if proc.info['name'] == 'python.exe' and 'coop_local.experiment' in (proc.info['cmdline'] or []):
            raise RuntimeError(f'Another experiment is still running: {proc.pid}')


def evaluate(root, output, checkpoint, team, protocol, status):
    ensure_idle()
    if output.exists():
        raise FileExistsError(f'Holdout output already exists; inspect before continuing: {output}')
    output.mkdir(parents=True)
    command = [sys.executable, '-u', '-m', 'coop_local.experiment', '--output', str(output),
               '--checkpoint', str(checkpoint), '--workers', str(protocol['workers']),
               '--worker-priority', 'normal', '--episodes-per-mode', str(protocol['episodes_per_mode']),
               '--seed', str(protocol['seed']), '--temperature', str(protocol['temperature']),
               '--prep-cap', str(protocol['prep_cap']), '--fast-policy', '--min-batch', str(protocol['min_batch']), '--batch-ms', '4']
    if team:
        command += ['--team', '--variant', 'team']
    if protocol.get('battle_audit'):
        command += ['--battle-audit']
    with (output / 'console.log').open('w', encoding='utf-8') as log:
        child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        write(status, dict(phase='evaluating', supervisor_pid=os.getpid(), child_pid=child.pid,
                           output=str(output), command=command))
        print(json.dumps(dict(event='holdout_started', output=str(output), pid=child.pid)), flush=True)
        while child.poll() is None:
            time.sleep(2)
        if child.returncode:
            raise RuntimeError(f'Holdout failed with exit code {child.returncode}: {output}')
    state = json.loads((output / 'status.json').read_text(encoding='utf-8'))
    if state.get('phase') != 'completed':
        raise RuntimeError(f'Holdout did not complete: {state}')
    rows, _ = evaluation_rows(output, 0)
    expected = {(mode, seed) for mode in protocol['modes']
                for seed in range(protocol['seed'], protocol['seed'] + protocol['episodes_per_mode'])}
    if len(rows) != len(expected) or {(r['mode'], r['seed']) for r in rows} != expected:
        raise ValueError('Incomplete or mismatched holdout records')
    print(json.dumps(dict(event='holdout_completed', output=str(output), wins=sum(r['victory'] for r in rows))), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--previous-pid', type=int, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--expected-update', type=int, default=16)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--battle-audit', action='store_true')
    p.add_argument('--workers', type=int, default=10)
    p.add_argument('--resume-queue', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    run, output = root / args.run, root / args.output
    if args.workers < 1:
        raise ValueError('Worker count must be positive')
    if output.exists():
        previous_state = json.loads((output/'status.json').read_text(encoding='utf-8'))
        if not args.resume_queue or previous_state.get('phase') not in ('requeue_for_worker_count_change','paused_by_user'):
            raise FileExistsError(output)
        if any((output/name).exists() for name in ('reference','candidate','candidate.pt','selection.json')):
            raise RuntimeError('Holdout has already started; refusing to replace it')
        prior=dict(status=previous_state,protocol=json.loads((output/'protocol.json').read_text(encoding='utf-8')))
        with (output/'queue_history.jsonl').open('a',encoding='utf-8') as history:
            history.write(json.dumps(dict(resumed_at=time.time(),**prior))+'\n')
        write(output/'previous_queue.json', prior)
    else:
        output.mkdir(parents=True)
    status = output / 'status.json'
    protocol = dict(seed=3200000, episodes_per_mode=128, modes=['mode_multi_hard', 'mode_multi_abyss'],
                    temperature=.7, prep_cap=80, break_cycles=False, precision='float32',
                    mha_fastpath=False, matmul_tf32=False, workers=args.workers, min_batch=min(8,args.workers), worker_priority='normal',
                    battle_audit=args.battle_audit,
                    selection='Freeze the development-selected best before either holdout evaluation.',
                    reference_checkpoint=str(CHECKPOINT))
    write(output / 'protocol.json', protocol)
    try:
        previous = psutil.Process(args.previous_pid)
        command = previous.cmdline()
        if 'coop_local.experiment' not in command or str(run) not in command:
            raise ValueError('Previous PID does not match the expected experiment')
        write(status, dict(phase='waiting_for_training', supervisor_pid=os.getpid(), previous_pid=previous.pid))
        print(f'Watching training PID {previous.pid}; holdout is queued.', flush=True)
        while previous.is_running():
            time.sleep(2)
        state = json.loads((run / 'status.json').read_text(encoding='utf-8'))
        if state.get('phase') != 'completed' or state.get('update') != args.expected_update:
            raise RuntimeError(f'Training did not complete the expected update: {state}')
        ensure_idle()
        # Import/load only after training exits; keep the waiting supervisor lightweight.
        import torch
        torch.set_num_threads(2)
        source = run / 'best.pt'
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
        if checkpoint.get('coop', {}).get('variant') != 'team':
            raise ValueError('Expected a cooperative team checkpoint')
        evidence = resolve_evidence(root, run, checkpoint['extra'])
        del checkpoint
        frozen = output / 'candidate.pt'
        shutil.copy2(source, frozen)
        write(output / 'selection.json', dict(evidence=evidence, checkpoint=str(frozen), source=str(source),
                                             frozen_at=time.time(), used_holdout=False))
        print(json.dumps(dict(event='candidate_frozen', **evidence)), flush=True)
        reference, candidate = output / 'reference', output / 'candidate'
        evaluate(root, reference, CHECKPOINT, False, protocol, status)
        evaluate(root, candidate, frozen, True, protocol, status)
        report = dict(protocol=protocol, selection=evidence,
                      candidate=summarize(candidate, reference, 0, 0), reference=summarize(reference, update=0))
        write(output / 'comparison.json', report)
        write(status, dict(phase='completed', supervisor_pid=os.getpid(), time=time.time(),
                          candidate_checkpoint=str(frozen), comparison=str(output / 'comparison.json')))
        print(json.dumps(dict(event='campaign_holdout_completed', comparison=str(output / 'comparison.json'))), flush=True)
    except BaseException as exc:
        write(status, dict(phase='failed', supervisor_pid=os.getpid(), time=time.time(), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
