import assert from 'node:assert/strict';
import { attachBattleAudit } from './battle_audit.mjs';
import { RoomSession } from './adapter/session.mjs';

function contractChecks() {
  const returned = {unchanged:true}, thrown = new Error('original exception');
  const p = {playerId:'p0',seat:0,lp:20,alive:true,stats:{lpLost:0}};
  const originalCalls = [];
  const match = {round:1,modeId:'fixture',seed:7,order:[p],lastResults:new Map(),
    _collectSimErrors(...args) { assert.equal(this,match); originalCalls.push(args); if (args[1]?.throw) throw thrown; return returned; },
    settle(...args) { originalCalls.push(args); p.lp-=3; p.stats.lpLost+=3; this.round=2;
      this.uniteResultView={through:3,helpers:['p0'],leakers:['p1'],losses:{p0:0,p1:3}}; return returned; },
  };
  const field = {fieldId:'n:p0',kind:'normal',players:['p0'],battle:{opts:{players:[{playerId:'p0',seat:0,
    units:[{uid:1,chessId:'test',row:9,col:4,items:['item_test']}],bonds:{bond_test:{count:3,active:true,tier:1,layers:4}}}]}}};
  const result = {reason:'cleared',time:2,perPlayer:{p0:{perfect:false,leaked:[{enemyKey:'enemy_test',counted:true}],
    unitStats:[{uid:1,defId:'test',dmg:9}],unitsEnd:[{uid:1,defId:'test',alive:true,hpPct:.5}]}}};
  const original = match._collectSimErrors;
  const collector = attachBattleAudit(match,{maxFieldsPerRound:1});
  assert.equal(attachBattleAudit(match),collector,'Attaching twice must not duplicate hooks');
  assert.equal(match._collectSimErrors(field,result),returned);
  assert.equal(originalCalls[0][0],field); assert.equal(originalCalls[0][1],result);
  assert.equal(match._collectSimErrors(field,result),returned);
  assert.equal(collector.summary().droppedFields,1);
  assert.deepEqual(collector.drain(),[],'Do not expose incomplete rounds as complete');
  assert.equal(match.settle(null,null),returned);
  const records = collector.drain();
  assert.equal(records.length,1); assert.equal(records[0].round,1,'Settlement belongs to original round');
  assert.equal(records[0].settlement.after[0].billedLpLost,3);
  assert.equal(records[0].settlement.unite.losses.p1,3);
  assert.equal(records[0].fields[0].deployment[0].bonds[0].id,'bond_test');
  assert.deepEqual(records[0].fields[0].deployment[0].units[0].items,['item_test']);
  assert.deepEqual(collector.drain(),[],'Drain emits each round once');
  assert.throws(() => match._collectSimErrors(field,{throw:true}),error => error===thrown);
  const badField = { get fieldId() { throw new Error('audit-only error'); } };
  assert.equal(match._collectSimErrors(badField,result),returned,'Audit errors must not change the original result');
  assert.equal(collector.summary().errors,1);
  collector.detach(); assert.equal(match._collectSimErrors,original);

  const boss = {round:14,phase:'FINAL_ASSAULT',seed:8,modeId:'fixture',gd:{hiddenRound:15,hiddenCore:{multi:1200,minTeamLpExclusive:1}},
    bossId:'main',hiddenBossId:'hidden',order:[p],teamLp:10,bossPool:{hp:12,maxHp:100,byPlayer:new Map([['p0',88]])},
    _finishFinal(hidden,callback) { assert.equal(this,boss); assert.equal(typeof hidden,'boolean'); assert.equal(callback,returned); this.round++; return returned; }};
  const bc = attachBattleAudit(boss);
  assert.equal(boss._finishFinal(false,returned),returned);
  const br=bc.drain()[0]; assert.equal(br.round,14); assert.equal(br.boss.after.bossId,'main');
  assert.equal(br.boss.after.damageByPlayer.p0,88);
  assert.equal(br.boss.after.hiddenCore.multi,1200);
  boss.phase='HIDDEN_CORE'; boss.bossPool={hp:90,maxHp:200,byPlayer:new Map([['p0',110]])};
  assert.equal(boss._finishFinal(true,returned),returned);
  const hr=bc.drain()[0]; assert.equal(hr.round,15); assert.equal(hr.boss.after.bossId,'hidden');
  assert.equal(hr.boss.after.pool.maxHp,200); assert.equal(hr.boss.after.kind,'hidden'); bc.detach();
}

function choose(frame) {
  const actions=frame.actions;
  if (frame.phase==='PREP') {
    const hand=new Set((frame.own.hand||[]).filter(p=>p?.kind==='chess').map(p=>p.uid));
    const occupied=new Set((frame.own.board||[]).map(p=>`${p.row},${p.col}`));
    const move=actions.findIndex(a=>a.t==='g.move' && hand.has(a.uid) && a.to?.area==='board'
      && !occupied.has(`${a.to.row},${a.to.col}`));
    if (move>=0) return move;
    if ((frame.own.board||[]).filter(p=>p.kind==='chess').length<(frame.seat===0 ? 4 : 0)) {
      const buy=actions.findIndex(a=>a.t==='g.buy' && frame.own.shop.slots[a.slot]?.kind==='chess');
      if (buy>=0) return buy;
    }
    const ready=actions.findIndex(a=>a.t==='g.ready');
    if (ready>=0) return ready;
  }
  const band=actions.findIndex(a=>a.t==='g.band');
  return band>=0 ? band : 0;
}

function play(audited, referenceActions=null) {
  const session=new RoomSession({headless:false});
  const records=[],actions=[];
  let collector;
  try {
    let frame=session.reset(88003102,'mode_multi_hard',0,false);
    if (audited) collector=attachBattleAudit(session.match);
    for (let n=0;!frame.terminal && n<1500;n++) {
      const index=choose(frame);
      const action=frame.actions[index];
      if (referenceActions) assert.deepEqual(action,referenceActions[n],`Decision ${n} changed under audit`);
      actions.push(structuredClone(action));
      frame=session.step({decision_id:frame.decision_id,policy_version:0,action_key:index});
      if (collector) records.push(...collector.drain());
    }
    assert.ok(frame.terminal,'Fixture must finish within its deterministic action limit: '+JSON.stringify({phase:frame.phase,
      round:frame.pub?.round,seat:frame.seat,last:actions.slice(-3),previous:frame.previous,
      available:frame.actions?.slice(0,8)}));
    if (referenceActions) assert.equal(actions.length,referenceActions.length);
    const result={actions,terminal:structuredClone(frame),summary:structuredClone(session.summary),records,
      audit:collector?.summary()};
    return result;
  } finally {
    collector?.detach(); session.dispose();
  }
}

contractChecks();
const baseline=play(false);
const audited=play(true,baseline.actions);
assert.deepEqual(audited.terminal,baseline.terminal,'Audit must preserve the terminal protocol');
assert.deepEqual(audited.summary,baseline.summary,'Audit must preserve original settlement');
assert.equal(audited.audit.errors,0);
assert.equal(audited.audit.droppedRounds,0);
assert.ok(audited.records.length>0);
assert.ok(audited.records.some(r=>r.fields.some(f=>f.deployment.some(p=>p.units.length>0))),'Fixture must exercise real deployment capture');
assert.ok(audited.records.some(r=>r.fields.some(f=>Object.values(f.result.perPlayer).some(p=>p.unitStats.length>0))),'Fixture must exercise real per-unit output');
console.log(JSON.stringify({ok:true,seed:88003102,decisions:baseline.actions.length,rounds:audited.records.length,
  fields:audited.records.reduce((n,r)=>n+r.fields.length,0),terminalRound:baseline.terminal.round,
  kinds:[...new Set(audited.records.flatMap(r=>r.fields.map(f=>f.kind)))],
  coverage:{real:['normal'],mock:['unite settlement fields','boss','hidden','round advance','return and exception identity','capacity','audit error isolation']},
  originalSettlementUnchanged:true,audit:audited.audit}));
