// Exercise the original Match refusal through the generated training adapter.
import assert from 'node:assert/strict';
import { RoomSession } from './adapter/session.mjs';

const session = new RoomSession({ headless: false });
try {
  let frame = session.reset(81000001, 'mode_multi_hard', 0, false);
  let checked = false;
  for (let n = 0; n < 60; n++) {
    let index = 0;
    if (frame.phase === 'BAND_DRAFT') {
      const picked = Object.values(frame.pub.draft.picks).filter(Boolean).length;
      if (picked === 3) {
        index = frame.actions.findIndex(a => a.t === 'g.bandSkip');
        assert.ok(index >= 0, 'Fixture must expose the last-player skip candidate');
        frame = session.step({ decision_id: frame.decision_id, policy_version: 0, action_key: index });
        assert.equal(frame.previous.accepted, false);
        assert.equal(frame.previous.code, 'BAD_TARGET');
        assert.equal(frame.previous.detail, 'nobody to pass to');
        console.log(JSON.stringify({ accepted: frame.previous.accepted, code: frame.previous.code, detail: frame.previous.detail }));
        checked = true;
        break;
      }
      index = frame.actions.findIndex(a => a.t === 'g.band');
      assert.ok(index >= 0);
    }
    frame = session.step({ decision_id: frame.decision_id, policy_version: 0, action_key: index });
  }
  assert.ok(checked, 'Did not exercise the intended refusal');
} finally {
  session.dispose();
}
