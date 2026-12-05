
import { RoomSession, compactOwn } from './session.mjs';
import { attachBattleAudit } from '../battle_audit.mjs';
const next = RoomSession.prototype._next;
RoomSession.prototype._next = function(...args) {
  const frame = next.apply(this, args);
  const m = this.match;
  if (process.env.STRONG_BATTLE_AUDIT === '1' && this._auditedMatch !== m) {
    this._battleAudit?.detach();
    this._auditedMatch = m;
    this._battleAudit = attachBattleAudit(m);
  }
  if (this._battleAudit && this._auditedMatch === m) {
    frame.battleAudit = this._battleAudit.drain();
    if (frame.terminal) frame.battleAuditSummary = this._battleAudit.summary();
  }
  if (this._timedMatch !== m) {
    this._timedMatch = m;
    this._engineTimings = {};
    const measure = (owner, name, label) => {
      const original = owner[name];
      const counter = this._engineTimings[label] ||= {calls:0,seconds:0};
      owner[name] = function(...values) {
        const start = performance.now();
        try { return original.apply(this, values); }
        finally { counter.calls++; counter.seconds += (performance.now()-start)/1000; }
      };
    };
    measure(m, 'unitStats', 'unit_stats');
    measure(m, 'publicView', 'public_view');
    for (const p of m.order) measure(p, 'privateView', 'private_view');
  }
  if (frame.terminal) {
    frame.engineTimings = this._engineTimings;
    frame.settlement = this.summary;
    frame.bossId = m.bossId;
    frame.hiddenReached = m.round >= m.gd.hiddenRound;
    frame.hiddenCleared = frame.roundsPassed >= m.gd.hiddenRound;
  } else {
    const pub = m.publicView();
    frame.pub.players = pub.players;
    frame.pub.bossPairs = pub.bossPairs;
    frame.pub.teamLp = pub.teamLp;
    frame.pub.draft = pub.draft ? {order:pub.draft.order,turn:pub.draft.turn,picks:pub.draft.picks,skipsLeft:pub.draft.skipsLeft} : null;
    if (pub.sp && frame.pub.sp) Object.assign(frame.pub.sp,{order:pub.sp.order,turn:pub.sp.turn,picks:pub.sp.picks});
    frame.previous = args[0] || null;
    if (process.env.STRONG_TEAM_OBS === '1') {
      // These are the four controlled AIs' own legitimate views. The actor's
      // teammate encoder masks private economy/offers/choices; only critic sees them.
      frame.team = m.order.map(p => ({seat:p.seat, own:compactOwn(p.privateView())}));
      frame.teamMeta = m.order.map(p => ({
        seat:p.seat, ready:pub.players.find(x=>x.seat===p.seat)?.ready || false,
        bossMate: m.bossMateView(p),
      }));
    }
  }
  return frame;
};
await import('./worker.mjs');
