// Optional observation-only audit. Importing this module attaches no hooks.
// Call attachBattleAudit on a fresh Match to opt in; never recalculate a battle/input.
const attached = new WeakMap();
const scalar = v => v == null || typeof v === 'boolean' || (typeof v === 'number' && Number.isFinite(v))
  || (typeof v === 'string' && v.length <= 256);
const pick = (obj, keys) => Object.fromEntries(keys.flatMap(k => obj && obj[k] !== undefined && scalar(obj[k]) ? [[k, obj[k]]] : []));
const rows = (value, cap) => Array.isArray(value) ? value.slice(0, cap) : [];
const entries = (value, cap) => value instanceof Map ? [...value.entries()].slice(0, cap)
  : value && typeof value === 'object' ? Object.entries(value).slice(0, cap) : [];

export function attachBattleAudit(match, context = {}) {
  if (attached.has(match)) return attached.get(match);
  const limit = (name, fallback, upper) => Number.isInteger(context[name])
    ? Math.max(1, Math.min(upper, context[name])) : fallback;
  const caps = { rounds:limit('maxRounds',20,64), fields:limit('maxFieldsPerRound',8,16),
    units:limit('maxUnitsPerPlayer',64,128), stats:limit('maxUnitStatsPerPlayer',160,256),
    leaks:limit('maxLeaksPerPlayer',400,1000) };
  const pending = new Map();
  const originals = [];
  const diagnostics = { errors:0, firstErrors:[], droppedRounds:0, droppedFields:0, truncatedLists:0 };
  const safe = fn => { try { return fn(); } catch (error) {
    diagnostics.errors++;
    if (diagnostics.firstErrors.length < 5) diagnostics.firstErrors.push(String(error).slice(0,256));
    return null;
  } };
  const capped = (value, n) => {
    if (Array.isArray(value) && value.length > n) diagnostics.truncatedLists++;
    return rows(value,n);
  };
  const roundRecord = (round = match.round) => {
    if (!Number.isInteger(round)) return null;
    if (!pending.has(round)) {
      if (pending.size >= caps.rounds) { diagnostics.droppedRounds++; return null; }
      pending.set(round, { round, modeId:match.modeId, seed:match.seed, fields:[], completed:false });
    }
    return pending.get(round);
  };
  const playerHealth = () => rows(match.order,4).map(p => ({
    ...pick(p,['playerId','seat','lp','alive','eliminatedRound']), billedLpLost:p.stats?.lpLost ?? null,
  }));
  const ownResults = () => entries(match.lastResults,4).map(([playerId,r]) => ({
    playerId, ...pick(r,['perfect','killed','resolved','total']),
    countedLeaks:rows(r?.leaked,10000).filter(l => l && l.counted !== false).length,
  }));
  const resultPlayer = p => ({
    ...pick(p,['perfect','killed','creditedKills','resolved','total','damageDealt','bossDamage','healingDone','deaths','coins']),
    leakCount:Array.isArray(p?.leaked) ? p.leaked.length : 0,
    countedLeakCount:Array.isArray(p?.leaked) ? p.leaked.reduce((n,l) => n+Number(!!l && l.counted!==false),0) : 0,
    leaked:capped(p?.leaked,caps.leaks).map(l => pick(l,['enemyKey','counted','sourcePlayerId','uniteRuntime','lpr','tag','boss','spawned'])),
    unitsEnd:capped(p?.unitsEnd,caps.units).map(u => pick(u,['uid','defId','hpPct','sp','alive','skillActive'])),
    unitStats:capped(p?.unitStats,caps.stats).map(u => pick(u,['uid','defId','kind','dmg','kills','heal','taken','attacks'])),
  });
  const deployment = p => ({
    ...pick(p,['playerId','seat','side','colOffset','bandId','lpForBoss']),
    units:capped(p?.units,caps.units).map(u => ({
      ...pick(u,['uid','kind','chessId','tokenId','row','col','dir','ownerUid','skillIndex','moduleId','standIn']),
      items:rows(u?.items,8).filter(scalar),
      carryState:pick(u?.carryState,['hpPct','sp','down']),
      diy:pick(u?.diy,['charId','skillIndex','uniEquipId']),
    })),
    bonds:entries(p?.bonds,40).map(([id,b]) => ({id,...pick(b,['count','active','tier','layers'])})),
    effects:rows(p?.playerEffects,64).map(e => pick(e,['id','key','source','counter'])),
  });
  const bossState = (round = match.round) => ({
    round, phase:match.phase, kind:round === match.gd?.hiddenRound ? 'hidden' : 'boss',
    bossId:round === match.gd?.hiddenRound ? match.hiddenBossId : match.bossId,
    ...pick(match,['teamLp','overtimeApplied','bossOvertimeStartReal','_finalEnding','hiddenLayerSum','hiddenBossId']),
    hiddenRound:match.gd?.hiddenRound ?? null,
    hiddenCore:{...pick(match.gd?.hiddenCore,['single','multi','minTeamLpExclusive']),
      difficulties:rows(match.gd?.hiddenCore?.difficulties,8).filter(scalar)},
    pool:pick(match.bossPool,['hp','maxHp']),
    damageByPlayer:Object.fromEntries(entries(match.bossPool?.byPlayer,4).filter(([,v]) => scalar(v))),
  });
  function wrap(name, before, after) {
    const original = match[name];
    if (typeof original !== 'function') return;
    const owned = Object.prototype.hasOwnProperty.call(match,name);
    const wrapper = function(...args) {
      const snapshot = this === match && before ? safe(() => before(args)) : null;
      // The original this, argument identities, return value and thrown exception are preserved.
      const result = original.apply(this,args);
      if (this === match && after) safe(() => after(args,result,snapshot));
      return result;
    };
    match[name] = wrapper;
    originals.push({name,original,owned,wrapper});
  }
  wrap('_collectSimErrors', () => ({round:match.round}), ([f,res],result,before) => {
    const record = roundRecord(before?.round);
    if (!record) return;
    if (record.fields.length >= caps.fields) { diagnostics.droppedFields++; return; }
    const opts = f?.battle?.opts || f?.opts || {};
    record.fields.push({
      ...pick(f,['fieldId','kind']), players:rows(f?.players,4).filter(scalar),
      options:pick(opts,['seed','kind','round','stageId','waveId','bossId','timeLimit']),
      deployment:rows(opts.players,4).map(deployment),
      result:{...pick(res,['reason','time','killed','resolved','total','errors','synthetic']),
        perPlayer:Object.fromEntries(entries(res?.perPlayer,4).map(([id,p]) => [id,resultPlayer(p)])),
        unspawned:capped(res?.unspawned,caps.leaks).map(u => pick(u,['enemyKey','time','sourcePlayerId','tag'])),
      },
    });
  });
  wrap('settle', ([plan]) => ({
    round:match.round,
    players:playerHealth(), own:ownResults(),
    helpers:rows(plan?.helpers,4).map(p => p.playerId), leakers:rows(plan?.leakers,4).map(p => p.playerId),
  }), (args,result,before) => {
    const record = roundRecord(before?.round);
    if (!record) return;
    const after = playerHealth();
    const view = match.uniteResultView;
    record.settlement = {before, after, unite:view ? {
      ...pick(view,['through']), helpers:rows(view.helpers,4), leakers:rows(view.leakers,4),
      losses:Object.fromEntries(entries(view.losses,4).filter(([,v]) => scalar(v))),
    } : null};
    record.completed = true;
  });
  wrap('startFinalAssault', () => ({round:match.round,players:playerHealth(),teamLp:match.teamLp ?? null}), (args,result,before) => {
    const record = roundRecord(before?.round);
    if (record) record.bossEntry = before;
  });
  wrap('_openTeamLp', () => ({round:match.round}), (args,result,before) => {
    const record = roundRecord(before?.round);
    if (record) record.openedTeamLp = match.teamLp;
  });
  wrap('_finishFinal', () => ({round:match.round,phase:match.phase, boss:bossState(), players:playerHealth()}), (args,result,before) => {
    if (!before || !['FINAL_ASSAULT','HIDDEN_CORE'].includes(before.phase)) return;
    const record = roundRecord(before.round);
    if (!record) return;
    record.boss = {before:before.boss, after:bossState(before.round), playersBefore:before.players, playersAfter:playerHealth()};
    record.completed = true;
  });
  const collector = {
    // Round-sized records: completed normal+unite or boss+hidden fields stay together.
    takeRounds({includeIncomplete=false} = {}) {
      const result = [];
      for (const [round,record] of [...pending].sort((a,b) => a[0]-b[0])) {
        if (record.completed || includeIncomplete) { result.push(record); pending.delete(round); }
      }
      return result;
    },
    diagnostics() { return {...diagnostics,firstErrors:[...diagnostics.firstErrors]}; },
    drain() { return this.takeRounds(); },
    summary() { return {...this.diagnostics(),pendingRounds:pending.size,caps:{...caps}}; },
    detach() {
      for (const {name,original,owned,wrapper} of originals.slice().reverse()) if (match[name] === wrapper) {
        if (owned) match[name] = original; else delete match[name];
      }
      attached.delete(match);
    },
  };
  attached.set(match,collector);
  return collector;
}
