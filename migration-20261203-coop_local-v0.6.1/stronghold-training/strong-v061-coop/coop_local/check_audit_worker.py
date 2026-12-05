"""Exercise optional battle audit through the real generated worker protocol."""
import json
import os
from pathlib import Path

from stronghold_sim import RoomClient
from .bootstrap import ADAPTER


def play(enabled):
    os.environ['STRONG_BATTLE_AUDIT'] = '1' if enabled else '0'
    os.environ['STRONG_TEAM_OBS'] = '1'
    records = []
    with RoomClient(worker_script=ADAPTER/'coop_worker.mjs') as room:
        frame = room.reset(88003103, 'mode_multi_hard', 0, compact=False)
        for _ in range(400):
            records.extend(frame.get('battleAudit') or [])
            if frame.get('terminal'):
                break
            actions = frame['actions']
            preferred = 'g.ready' if frame['phase'] == 'PREP' else 'g.band'
            index = next((i for i, a in enumerate(actions) if a['t'] == preferred), 0)
            frame = room.step(frame['decision_id'], index, 0)
        else:
            raise AssertionError('Fixture did not finish')
    audit = frame.pop('battleAuditSummary', None)
    frame.pop('battleAudit', None)
    frame.pop('engineTimings', None)
    return frame, records, audit


def main():
    baseline, old_records, old_audit = play(False)
    audited, records, audit = play(True)
    assert baseline == audited, 'Audit changed the original terminal protocol'
    assert not old_records and old_audit is None
    assert records and audit['errors'] == 0 and audit['droppedRounds'] == 0
    assert all(r['completed'] and r.get('settlement') for r in records)
    assert audited.get('settlement'), 'Original full terminal settlement must be preserved'
    result = dict(ok=True, source='generated coop_worker.mjs through RoomClient',
                  rounds=len(records), fields=sum(len(r['fields']) for r in records),
                  original_terminal_unchanged=True, audit=audit)
    destination = Path('runs/failure_review/audit_worker_check.json')
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
