import test from 'node:test';
import assert from 'node:assert/strict';
import { LayoutSession, PREP_MOVE_CAP } from '../src/layout_session.mjs';
import { parseKey } from '../src/bindings.mjs';
import { currentTargets } from '../src/executor.mjs';

test('economy masks in-board moves and FINISH creates a target decision before READY',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  const p=s.match.order[f.seat],piece=p.newPiece('chess','chess_char_1_19_a');p.stow(piece);
  const [row,col]=[...p.deployMap().keys()].map(parseKey).find(([r,c])=>p._legal(piece,r,c));
  assert.equal(s.match.handle(p.playerId,{t:'g.move',uid:piece.uid,to:{area:'board',row,col},dir:'RIGHT'}).ok,true);
  f=s._next();
  assert.ok(!s.frame.actions.some(a=>a.t==='g.move'&&p.find(a.uid)?.area==='board'&&a.to.area==='board'));
  const idx=s.frame.actions.findIndex(a=>a.t==='g.ready');assert.ok(idx>=0);
  const macro=s.step({decision_id:f.decision_id,policy_version:0,action_key:idx});
  assert.ok(macro.layout_spec);assert.equal(p.ready,false);
  const target=currentTargets(p);
  const after=s.layout({decision_id:macro.decision_id,policy_version:0,...target});
  assert.equal(after.layout_execution.status,'complete');assert.equal(p.ready,true);
  assert.equal(s.collected,0);
});

test('two blocked targets are recorded; fallback retains actual board and is never a successful target',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  const p=s.match.order[f.seat],owner=p.newPiece('chess','chess_char_4_22_a');p.stow(owner);
  const place=(piece)=>{
    const [row,col]=[...p.deployMap().keys()].map(parseKey).find(([r,c])=>!p.board.has(`${r},${c}`)&&p._legal(piece,r,c));
    assert.equal(s.match.handle(p.playerId,{t:'g.move',uid:piece.uid,to:{area:'board',row,col},dir:'RIGHT'}).ok,true);
  };
  place(owner);
  for(let i=0;i<12;i++) {
    const token=[...p.hand,...p.temp].find(x=>x?.kind==='token'&&x.ownerUid===owner.uid);
    if(!token)break;place(token);
  }
  const summonCount=currentTargets(p).summons.length;assert.ok(summonCount>0);
  for(let i=0;p.hand.some(x=>!x)&&i<20;i++)assert.ok(p.stow(p.newPiece('chess','chess_char_1_19_a')));
  assert.ok(p.hand.every(Boolean));f=s._next();
  const finish=()=>{
    const idx=s.frame.actions.findIndex(a=>a.t==='g.ready');assert.ok(idx>=0);
    return s.step({decision_id:s.frame.decision_id,policy_version:0,action_key:idx});
  };
  for(let i=0;i<2;i++) {
    const macro=finish();const target=currentTargets(p);
    f=s.layout({decision_id:macro.decision_id,policy_version:0,operators:target.operators,summons:[]});
    assert.equal(f.layout_execution.status,'blocked');assert.equal(p.ready,false);
  }
  f=finish();assert.equal(f.layout_execution.status,'fallback');assert.equal(p.ready,true);
  assert.equal(s.layoutStats.blocked,2);assert.equal(s.layoutStats.complete,0);assert.equal(s.layoutStats.fallbacks,1);
  assert.equal(currentTargets(p).summons.length,summonCount);assert.equal(s.collected,0);
});

test('PREP masks hand-to-occupied moves while under deploy cap, keeps swaps at cap',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  const p=s.match.order[f.seat];
  const first=p.newPiece('chess','chess_char_1_19_a');p.stow(first);
  const [r0,c0]=[...p.deployMap().keys()].map(parseKey).find(([r,c])=>!p.board.has(`${r},${c}`)&&p._legal(first,r,c));
  assert.equal(s.match.handle(p.playerId,{t:'g.move',uid:first.uid,to:{area:'board',row:r0,col:c0},dir:'RIGHT'}).ok,true);
  const second=p.newPiece('chess','chess_char_1_19_a');p.stow(second);
  assert.ok(p.deployCount<p.deployCap);
  s._next();
  const secondMoves=s.frame.actions.filter(a=>a.t==='g.move'&&a.uid===second.uid&&a.to.area==='board');
  assert.ok(secondMoves.length>0);
  assert.ok(!secondMoves.some(a=>a.to.row===r0&&a.to.col===c0));
  while(p.deployCount<p.deployCap) {
    const filler=p.newPiece('chess','chess_char_1_19_a');p.stow(filler);
    const pos=[...p.deployMap().keys()].map(parseKey).find(([r,c])=>!p.board.has(`${r},${c}`)&&p._legal(filler,r,c));
    assert.ok(pos);
    assert.equal(s.match.handle(p.playerId,{t:'g.move',uid:filler.uid,to:{area:'board',row:pos[0],col:pos[1]},dir:'RIGHT'}).ok,true);
  }
  s._next();
  const swapMoves=s.frame.actions.filter(a=>a.t==='g.move'&&a.uid===second.uid&&a.to.area==='board');
  assert.ok(swapMoves.some(a=>a.to.row===r0&&a.to.col===c0));
});

test('PREP caps counted g.move per seat per round at PREP_MOVE_CAP, keeps temp moves, resets next round',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  const targetSeat=f.seat;
  const p=s.match.order[targetSeat];
  const ally=p.newPiece('chess','chess_char_1_19_a');assert.ok(p.stow(ally));
  const [ar,ac]=[...p.deployMap().keys()].map(parseKey).find(([rr,cc])=>!p.board.has(`${rr},${cc}`)&&p._legal(ally,rr,cc));
  assert.equal(s.match.handle(p.playerId,{t:'g.move',uid:ally.uid,to:{area:'board',row:ar,col:ac},dir:'RIGHT'}).ok,true);
  const unit=p.newPiece('chess','chess_char_1_19_a');assert.ok(p.stow(unit));
  const tempPiece=p.newPiece('chess','chess_char_1_19_a');p._putTemp(0,tempPiece);
  f=s._next();
  const advanceOther=()=>{
    while(f.seat!==targetSeat&&!f.terminal) {
      const readyIdx=s.frame.actions.findIndex(a=>a.t==='g.ready');
      if(readyIdx>=0) {
        const m=s.step({decision_id:f.decision_id,policy_version:0,action_key:readyIdx});
        const tgt=currentTargets(s.match.order[m.seat]);
        f=s.layout({decision_id:m.decision_id,policy_version:0,...tgt});
      } else {
        f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
      }
    }
  };
  let movesDone=0;
  while(movesDone<PREP_MOVE_CAP) {
    advanceOther();
    assert.equal(f.seat,targetSeat);
    const idx=s.frame.actions.findIndex(a=>a.t==='g.move'&&a.uid===unit.uid);
    assert.ok(idx>=0,`Expected g.move before cap at ${movesDone}`);
    f=s.step({decision_id:f.decision_id,policy_version:0,action_key:idx});
    movesDone++;
  }
  advanceOther();
  assert.equal(f.seat,targetSeat);
  assert.equal(s.prepMoves.get(`${s.match.round}:${targetSeat}`),PREP_MOVE_CAP);
  assert.ok(!s.frame.actions.some(a=>a.t==='g.move'&&p.find(a.uid)?.area!=='temp'));
  assert.ok(s.frame.actions.some(a=>a.t==='g.move'&&a.uid===tempPiece.uid));
  assert.ok(s.frame.actions.some(a=>a.t==='g.ready'));
  const clearIdx=s.frame.actions.findIndex(a=>a.t==='g.move'&&a.uid===tempPiece.uid);
  assert.ok(clearIdx>=0);
  f=s.step({decision_id:f.decision_id,policy_version:0,action_key:clearIdx});
  // Clearing temp does not add to prepMoves.
  assert.equal(s.prepMoves.get(`${s.match.round}:${targetSeat}`),PREP_MOVE_CAP);
  const r0=s.match.round;
  for(let guard=0;s.match.round===r0&&!f.terminal&&guard<40;guard++) {
    if(f.layout_spec) { const tgt=currentTargets(s.match.order[f.seat]); f=s.layout({decision_id:f.decision_id,policy_version:0,...tgt}); }
    else { const rIdx=s.frame.actions.findIndex(a=>a.t==='g.ready'); f=s.step({decision_id:f.decision_id,policy_version:0,action_key:rIdx>=0?rIdx:0}); }
  }
  for(let guard=0;(f.phase!=='PREP'||f.seat!==targetSeat)&&!f.terminal&&guard<80;guard++) {
    if(f.layout_spec) { const tgt=currentTargets(s.match.order[f.seat]); f=s.layout({decision_id:f.decision_id,policy_version:0,...tgt}); }
    else { const rIdx=s.frame.actions.findIndex(a=>a.t==='g.ready'); f=s.step({decision_id:f.decision_id,policy_version:0,action_key:rIdx>=0?rIdx:0}); }
  }
  assert.ok(!f.terminal&&f.phase==='PREP'&&f.seat===targetSeat);
  assert.ok(s.frame.actions.some(a=>a.t==='g.move'));
});
