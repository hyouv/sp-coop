import test from 'node:test';
import assert from 'node:assert/strict';
import { LayoutSession } from '../src/layout_session.mjs';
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

test('PREP masks all non-temp g.move while keeping temp moves, and layout deploys from hand and stashes from board',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  const p=s.match.order[f.seat];
  const boardOp=p.newPiece('chess','chess_char_1_19_a');p.stow(boardOp);
  const [r0,c0]=[...p.deployMap().keys()].map(parseKey).find(([r,c])=>!p.board.has(`${r},${c}`)&&p._legal(boardOp,r,c));
  assert.equal(s.match.handle(p.playerId,{t:'g.move',uid:boardOp.uid,to:{area:'board',row:r0,col:c0},dir:'RIGHT'}).ok,true);
  const handOp=p.newPiece('chess','chess_char_1_19_b');p.stow(handOp);
  const tempPiece=p.newPiece('chess','chess_char_1_19_a');p._putTemp(0,tempPiece);
  f=s._next();
  assert.ok(!s.frame.actions.some(a=>a.t==='g.move'&&p.find(a.uid)?.area!=='temp'));
  const tempMoveIdx=s.frame.actions.findIndex(a=>a.t==='g.move'&&a.uid===tempPiece.uid);
  assert.ok(tempMoveIdx>=0);
  f=s.step({decision_id:f.decision_id,policy_version:0,action_key:tempMoveIdx});
  while(f.seat!==p.seat&&!f.terminal) {
    const rIdx=s.frame.actions.findIndex(a=>a.t==='g.ready');
    if(rIdx>=0){ const m=s.step({decision_id:f.decision_id,policy_version:0,action_key:rIdx}); f=s.layout({decision_id:m.decision_id,policy_version:0,...currentTargets(s.match.order[m.seat])}); }
    else f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  }
  const readyIdx=s.frame.actions.findIndex(a=>a.t==='g.ready');assert.ok(readyIdx>=0);
  const macro=s.step({decision_id:f.decision_id,policy_version:0,action_key:readyIdx});
  const spec=macro.layout_spec;
  assert.equal(spec.schema,'layout-mask/2');
  const bSpec=spec.operators.find(o=>o.uid===boardOp.uid);
  const hSpec=spec.operators.find(o=>o.uid===handOp.uid);
  assert.ok(bSpec&&bSpec.source>=12&&bSpec.source<48);
  assert.ok(hSpec&&hSpec.source>=48&&hSpec.source<58);
  assert.equal(spec.deployCap,p.deployCap);
  assert.ok(spec.maxStash>=1);
  const cellIdx=hSpec.tiles.findIndex((ok,idx)=>ok&&idx!==(r0-9)*9+(c0-2));
  const hr=9+Math.floor(cellIdx/9),hc=2+cellIdx%9;
  const after=s.layout({decision_id:macro.decision_id,policy_version:0,operators:[{uid:handOp.uid,row:hr,col:hc,dir:'LEFT'}],summons:[]});
  assert.equal(after.layout_execution.status,'complete');
  assert.equal(s.layoutStats.complete,4);
  assert.equal(p.find(handOp.uid)?.area,'board');
  assert.equal(p.find(boardOp.uid)?.area,'hand');
});

test('compact mode emits cactions wire tuples omitting full actions while preserving step legality',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  assert.ok(Array.isArray(f.cactions)&&f.cactions.length>0);
  assert.equal('actions' in f,false);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  assert.equal(f.phase,'PREP');
  assert.ok(Array.isArray(f.cactions)&&f.cactions.length===s.frame.actions.length);
  assert.equal('actions' in f,false);
  assert.ok(!f.cactions.some(a=>a[0]===6||a[0]===19));
});

test('layoutSpec orders operators by golden, tier, item count, then UID',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  const p=s.match.order[f.seat];
  const low=p.newPiece('chess','chess_char_1_19_a');p.stow(low);
  const high=p.newPiece('chess','chess_char_4_22_a');p.stow(high);
  const gold=p.newPiece('chess','chess_char_1_19_a');gold.golden=true;p.stow(gold);
  const idx=s.frame.actions.findIndex(a=>a.t==='g.ready');
  const macro=s.step({decision_id:s.frame.decision_id,policy_version:0,action_key:idx});
  const uids=macro.layout_spec.operators.map(o=>o.uid);
  assert.ok(uids.indexOf(gold.uid)<uids.indexOf(high.uid));
  assert.ok(uids.indexOf(high.uid)<uids.indexOf(low.uid));
  for(const g of macro.layout_spec.summons){
    assert.equal(macro.layout_spec.operators[g.ownerIndex].uid,g.ownerUid);
  }
});

test('the last drafter has no skip in either action representation',t=>{
  const s=new LayoutSession({headless:false});t.after(()=>s.dispose());
  let f=s.reset(81000001,'mode_multi_hard',0,true),turns=0;
  for(let i=0;f.phase!=='PREP'&&i<30;i++) {
    if(f.phase==='BAND_DRAFT'){
      const canPass=turns++<3;
      assert.equal(s.frame.actions.some(a=>a.t==='g.bandSkip'),canPass);
      assert.equal(f.cactions.some(a=>a[0]===17),canPass);
    }
    f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  }
  assert.equal(turns,4);
});

test('sacrifice command feasibility follows the original engine plan without paying',async()=>{
  const {feasibleAction}=await import('../src/layout_session.mjs');
  const {data}=await import('../src/bindings.mjs');
  const effectId='aceffect_band_94';
  const ps={gd:{raw:data},command:{currentEffectId:effectId},lp:10};
  const mate={lp:10};
  const match={alivePlayers:()=>[ps,mate]};
  ps.m=match;
  const cmd={t:'g.command',effectId,target:{}};
  assert.equal(feasibleAction(match,ps,cmd),false);
  mate.lp=7;
  assert.equal(feasibleAction(match,ps,cmd),true);
  assert.equal(ps.lp,10);
});
