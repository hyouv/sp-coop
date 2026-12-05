"""Bind the release adapter to the previously evaluated calibrated JS engine."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
ENGINE = WORKSPACE / 'artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine'
ADAPTER = ROOT / 'coop_local/adapter'
CHECKPOINT = WORKSPACE / 'artifacts/strong_v061_architecture_20261201/checkpoints/v2feat_14m_bc01_abyss_ft200_best.pt'
DATA = ENGINE / 'data/versions/act3autochess-v3_1'


def prepare():
    ADAPTER.mkdir(exist_ok=True)
    for path in (ROOT / 'simulator/js').glob('*.mjs'):
        content = path.read_text(encoding='utf-8').replace('../engine/', '../../../../artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine/')
        if path.name == 'context.mjs':
            content = content.replace("export const ROOT = path.resolve(fileURLToPath(new URL('../../', import.meta.url)));", "export const ROOT = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));")
            content = content.replace("export const ENGINE_ROOT = path.join(ROOT, 'simulator', 'engine');", "export const ENGINE_ROOT = path.resolve(ROOT, '../../artifacts/packages/stronghold-calibrated-engine-20261126/simulator/engine');")
        if path.name == 'session.mjs':
            # Match.fail returns {error, detail}; preserve the real refusal reason.
            content = content.replace('code: result?.code ?? null',
                                      'code: result?.error ?? result?.code ?? null, detail: result?.detail ?? null')
            content += '\nexport { compactOwn, compactPub };\n'
        if path.name == 'worker.mjs':
            content = content.replace('const session = new RoomSession();', 'const session = new RoomSession({ headless: false });')
        (ADAPTER / path.name).write_text(content, encoding='utf-8')
    # The wrapper extends observations only. All game actions and battles stay in
    # the original calibrated Match; headless=false matches the earlier benchmark.
    (ADAPTER / 'coop_worker.mjs').write_text('''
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
''', encoding='utf-8')
    manifest = {'base_release':'v0.6.1','checkpoint':str(CHECKPOINT),
                'engine':str(ENGINE),'data':str(DATA),'headless':False,
                'break_cycles':False,'evaluation_temperature':0.7,
                'training_temperature':1.0,'main_clear_round':14,'hidden_round':15}
    manifest['engine_timing_counters']='inclusive method wall time; rules and return values unchanged'
    (ROOT / 'coop_local/experiment.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest))


if __name__ == '__main__':
    prepare()
