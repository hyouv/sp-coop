import test from 'node:test';
import assert from 'node:assert/strict';
import { RoomSession, data, parseKey, pieceDir } from '../src/bindings.mjs';
import { currentTargets, makePlan, executeLayout, stateFingerprint } from '../src/executor.mjs';

function fixture(t,capacity=3) {
  const session=new RoomSession({headless:false});
  t.after(()=>{try{assert.equal(session.collected,0,'checks must never settle a battle');}finally{session.dispose();}});
  let frame=session.reset(81000001,'mode_multi_hard',0,false);
  for(let i=0;frame.phase!=='PREP'&&i<60;i++) {
    let idx=frame.actions.findIndex(a=>a.t==='g.band'&&a.bandId==='band_bonus');
    if(idx<0) idx=frame.actions.findIndex(a=>a.t==='g.band');
    if(idx<0) idx=0;
    frame=session.step({decision_id:frame.decision_id,policy_version:0,action_key:idx});
  }
  assert.equal(frame.phase,'PREP');
  const match=session.match, ps=match.order[0];
  ps.addFunds(1000,{reason:'test-fixture'});
  while(ps.deployCap<capacity) assert.equal(ps.levelUp().ok,true);
  return {match,ps};
}
function command(f,a) { const result=f.match.handle(f.ps.playerId,a); assert.equal(result.ok,true,JSON.stringify({a,result})); }
function give(f,kind,id) { const p=f.ps.newPiece(kind,id); assert.ok(f.ps.stow(p)); return p; }
function operator(f,id='chess_char_1_19_a',at=null) {
  const p=give(f,'chess',id);
  const cell=at||[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>f.ps._legal(p,r,c)&&!f.ps.board.has(`${r},${c}`));
  command(f,{t:'g.move',uid:p.uid,to:{area:'board',row:cell[0],col:cell[1]},dir:'RIGHT'});
  return p;
}
function fillHand(f) {
  for(let i=0;i<30&&f.ps.hand.some(x=>!x);i++) give(f,'chess','chess_char_1_19_a');
  assert.ok(f.ps.hand.every(Boolean),'fixture hand must be full');
}
function plan(f,change=x=>x) { const x=change(currentTargets(f.ps)); return makePlan(f.match,f.ps,x.operators,x.summons); }
function summonFixture(t) {
  const f=fixture(t);
  const candidate=f.ps.newPiece('chess','chess_char_3_14_a');
  const tokenId='token_10028_vigil_wolf';
  const prototype={kind:'token',id:tokenId,ownerUid:candidate.uid};
  let start, tokenCell;
  for(const key of f.ps.deployMap().keys()) {
    const [row,col]=parseKey(key);
    if(!f.ps._legal(candidate,row,col))continue;
    const owner={piece:candidate,key,dir:'RIGHT'};
    const found=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>`${r},${c}`!==key&&f.ps._legal(prototype,r,c,owner));
    if(found){start=[row,col];tokenCell=found;break;}
  }
  assert.ok(start,'stage must have a legal owner/summon fixture');
  assert.ok(f.ps.stow(candidate));
  command(f,{t:'g.move',uid:candidate.uid,to:{area:'board',row:start[0],col:start[1]},dir:'RIGHT'});
  const token=[...f.ps.hand,...f.ps.temp].find(p=>p?.kind==='token'&&p.ownerUid===candidate.uid);
  assert.ok(token,'engine must grant summon');
  command(f,{t:'g.move',uid:token.uid,to:{area:'board',row:tokenCell[0],col:tokenCell[1]},dir:'RIGHT'});
  return {...f,owner:candidate,tokenId};
}

test('already-target layout is an exact no-op',t=>{
  const f=fixture(t);operator(f);
  const before=stateFingerprint(f.match,f.ps),r=executeLayout(f.match,f.ps,plan(f));
  assert.equal(r.status,'complete');assert.equal(r.steps,0);assert.equal(r.finalFingerprint,before);
});
test('full hand: same-name instances swap, equipment stays on its original UID',t=>{
  const f=fixture(t),a=operator(f),b=operator(f);
  const itemId=Object.keys(data.items).find(id=>data.items[id].itemType==='EQUIP'&&!data.items[id].isGolden);
  const item=give(f,'item',itemId);
  command(f,{t:'g.equip',itemUid:item.uid,targetUid:a.uid});
  fillHand(f);
  const gear=structuredClone(a.items);
  const p=plan(f,x=>{const [a,b]=x.operators;[a.row,b.row]=[b.row,a.row];[a.col,b.col]=[b.col,a.col];return x;});
  const r=executeLayout(f.match,f.ps,p);
  assert.equal(r.status,'complete',JSON.stringify(r));assert.equal(r.steps,1);
  assert.deepEqual(f.ps.find(a.uid).piece.items,gear);assert.equal(f.ps.find(b.uid).piece.items.length,0);
  assert.ok(f.ps.hand.every(Boolean));assert.ok(r.trace.every(x=>x.action.to.area==='board'));
});
test('three-piece cycle with normal and elite copies preserves every instance',t=>{
  const f=fixture(t);operator(f);operator(f,'chess_char_1_19_b');operator(f);
  fillHand(f);
  const p=plan(f,x=>{const cells=x.operators.map(p=>[p.row,p.col]);x.operators.forEach((p,i)=>{[p.row,p.col]=cells[(i+1)%3];p.dir='DOWN';});return x;});
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.status,'complete',JSON.stringify(r));assert.ok(r.steps<=4);
});
test('duplicate target squares are refused before any mutation',t=>{
  const f=fixture(t);operator(f);operator(f);
  const p=plan(f,x=>{Object.assign(x.operators[1],{row:x.operators[0].row,col:x.operators[0].col});return x;});
  const before=stateFingerprint(f.match,f.ps),r=executeLayout(f.match,f.ps,p);
  assert.equal(r.reason,'DUPLICATE_TARGET');assert.equal(r.steps,0);assert.equal(r.finalFingerprint,before);
});
test('a newly attached item invalidates the old plan',t=>{
  const f=fixture(t),a=operator(f),p=plan(f);
  const id=Object.keys(data.items).find(id=>data.items[id].itemType==='EQUIP'&&!data.items[id].isGolden);
  const item=give(f,'item',id);command(f,{t:'g.equip',itemUid:item.uid,targetUid:a.uid});
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.reason,'STALE_PLAN');assert.equal(r.steps,0);
});
test('summon legality uses the final owner direction and range',t=>{
  const f=summonFixture(t);
  const p=plan(f,x=>{
    const owner=x.operators[0];
    const ref={piece:f.owner,key:`${owner.row},${owner.col}`,dir:owner.dir};
    const token=[...f.ps.board.values()].find(p=>p.kind==='token');
    const bad=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>`${r},${c}`!==ref.key&&!f.ps._legal(token,r,c,ref));
    assert.ok(bad);[x.summons[0].row,x.summons[0].col]=bad;return x;
  });
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.reason,'ILLEGAL_SUMMON_TARGET');assert.equal(r.steps,0);
});
test('moving the owner with full hand uses actual temp inventory then replaces its summon',t=>{
  const f=summonFixture(t);fillHand(f);
  // Fill the visible temp row: the owner move must use an overflow slot beyond it.
  for(let i=0;i<5;i++)f.ps._putTemp(i,f.ps.newPiece('chess','chess_char_1_19_a'));
  const p=plan(f,x=>{
    const old=x.operators[0],token=[...f.ps.board.values()].find(p=>p.kind==='token');
    for(const key of f.ps.deployMap().keys()) {
      const [r,c]=parseKey(key);if(key===`${old.row},${old.col}`||f.ps.board.has(key)||!f.ps._legal(f.owner,r,c))continue;
      const owner={piece:f.owner,key,dir:'RIGHT'};
      const dest=[...f.ps.deployMap().keys()].map(parseKey).find(([r2,c2])=>`${r2},${c2}`!==key&&f.ps._legal(token,r2,c2,owner));
      if(dest){Object.assign(old,{row:r,col:c});[x.summons[0].row,x.summons[0].col]=dest;return x;}
    }
    throw Error('No relocation fixture');
  });
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.status,'complete',JSON.stringify(r));
  assert.ok(r.trace.some(x=>x.reason==='operator_target'));assert.ok(r.trace.some(x=>x.reason==='summon_target'));
  assert.ok(f.ps.hand.every(Boolean));
});
test('full hand and no stack: impossible summon withdrawal is blocked, never destroyed',t=>{
  const f=summonFixture(t);fillHand(f);
  const p=plan(f,x=>({...x,summons:[]})),before=stateFingerprint(f.match,f.ps);
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.status,'blocked');assert.equal(r.steps,0);assert.equal(r.finalFingerprint,before);
});
test('withdrawn owner deletes summons in original engine and invalidates its old target',t=>{
  const f=summonFixture(t),p=plan(f);
  const slot=f.ps.hand.findIndex(x=>!x);assert.ok(slot>=0);
  command(f,{t:'g.move',uid:f.owner.uid,to:{area:'hand',idx:slot}});
  assert.ok(![...f.ps.board.values(),...f.ps.hand,...f.ps.temp].some(x=>x?.kind==='token'&&x.ownerUid===f.owner.uid));
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.reason,'STALE_PLAN');assert.equal(r.steps,0);
});
test('execution step limit reports incomplete instead of claiming target completion',t=>{
  const f=fixture(t);operator(f);operator(f);operator(f);
  const p=plan(f,x=>{const cells=x.operators.map(p=>[p.row,p.col]);x.operators.forEach((p,i)=>{[p.row,p.col]=cells[(i+1)%3];});return x;});
  const r=executeLayout(f.match,f.ps,p,{maxSteps:1});assert.equal(r.status,'blocked');assert.equal(r.reason,'STEP_BUDGET');assert.equal(r.steps,1);
});
test('summons merged into a stack and split again are rebound after their UIDs change',t=>{
  const f=fixture(t),owner=operator(f,'chess_char_4_22_a');
  for(let i=0;i<2;i++) {
    const token=[...f.ps.hand,...f.ps.temp].find(p=>p?.kind==='token'&&p.ownerUid===owner.uid);
    assert.ok(token);
    const [row,col]=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>!f.ps.board.has(`${r},${c}`)&&f.ps._legal(token,r,c));
    command(f,{t:'g.move',uid:token.uid,to:{area:'board',row,col},dir:'RIGHT'});
  }
  const oldIds=[...f.ps.board.values()].filter(p=>p.kind==='token').map(p=>p.uid).sort();
  const p=plan(f,x=>{
    const [row,col]=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>!f.ps.board.has(`${r},${c}`)&&f.ps._legal(owner,r,c));
    Object.assign(x.operators[0],{row,col});return x;
  });
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.status,'complete',JSON.stringify(r));
  const newIds=[...f.ps.board.values()].filter(p=>p.kind==='token').map(p=>p.uid).sort();
  assert.notDeepEqual(newIds,oldIds,'must actually exercise engine UID replacement');
  assert.equal(newIds.length,2);
});
test('same-name summoners retain distinct owner identities when their summons exchange positions',t=>{
  const f=fixture(t),owners=[operator(f,'chess_char_4_22_a'),operator(f,'chess_char_4_22_a')];
  for(const owner of owners) {
    const token=[...f.ps.hand,...f.ps.temp].find(p=>p?.kind==='token'&&p.ownerUid===owner.uid);
    const [row,col]=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>!f.ps.board.has(`${r},${c}`)&&f.ps._legal(token,r,c));
    command(f,{t:'g.move',uid:token.uid,to:{area:'board',row,col},dir:'RIGHT'});
  }
  const p=plan(f,x=>{const [a,b]=x.summons;[a.row,b.row]=[b.row,a.row];[a.col,b.col]=[b.col,a.col];return x;});
  const r=executeLayout(f.match,f.ps,p);assert.equal(r.status,'complete',JSON.stringify(r));
  for(const t of p.summons)assert.equal(f.ps.board.get(`${t.row},${t.col}`).ownerUid,t.ownerUid);
});

test('target-layout/2 deploys from hand, stashes from board, and swaps when full',t=>{
  const f=fixture(t,2);
  const onBoard=operator(f,'chess_char_1_19_a'),onBoard2=operator(f,'chess_char_1_19_a');
  const fromHand=give(f,'chess','chess_char_1_19_b');
  const [tr,tc]=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>!f.ps.board.has(`${r},${c}`)&&f.ps._legal(fromHand,r,c));
  // Swap roster while empty hand slots exist: withdraw onBoard & onBoard2, deploy fromHand.
  const p1=makePlan(f.match,f.ps,[{uid:fromHand.uid,row:tr,col:tc,dir:'DOWN'}],[]);
  const r1=executeLayout(f.match,f.ps,p1);
  assert.equal(r1.status,'complete',JSON.stringify(r1));
  assert.equal(f.ps.find(fromHand.uid).area,'board');
  assert.equal(f.ps.find(onBoard.uid).area,'hand');
  assert.equal(f.ps.find(onBoard2.uid).area,'hand');
  // Full hand at deploy cap: swap hand operator directly with unwanted board operator.
  const keepBoard=give(f,'chess','chess_char_1_19_a');
  const [kr,kc]=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>!f.ps.board.has(`${r},${c}`)&&f.ps._legal(keepBoard,r,c));
  command(f,{t:'g.move',uid:keepBoard.uid,to:{area:'board',row:kr,col:kc},dir:'RIGHT'});
  fillHand(f);
  const p2=makePlan(f.match,f.ps,[{uid:onBoard.uid,row:tr,col:tc,dir:'LEFT'},{uid:keepBoard.uid,row:kr,col:kc,dir:'UP'}],[]);
  const r2=executeLayout(f.match,f.ps,p2);
  assert.equal(r2.status,'complete',JSON.stringify(r2));
  assert.equal(f.ps.find(onBoard.uid).area,'board');
  assert.equal(f.ps.find(fromHand.uid).area,'hand');
  assert.ok(f.ps.hand.every(Boolean));
});

test('target-layout/2 deploys hand summoner and places its newly granted summon',t=>{
  const f=fixture(t,2);
  const summoner=give(f,'chess','chess_char_3_14_a');
  const tokenId='token_10028_vigil_wolf',proto={kind:'token',id:tokenId,ownerUid:summoner.uid};
  let start,tokenCell;
  for(const key of f.ps.deployMap().keys()) {
    const [row,col]=parseKey(key);
    if(!f.ps._legal(summoner,row,col))continue;
    const found=[...f.ps.deployMap().keys()].map(parseKey).find(([r,c])=>`${r},${c}`!==key&&f.ps._legal(proto,r,c,{piece:summoner,key,dir:'RIGHT'}));
    if(found){start=[row,col];tokenCell=found;break;}
  }
  assert.ok(start&&tokenCell);
  const p=makePlan(f.match,f.ps,[{uid:summoner.uid,row:start[0],col:start[1],dir:'RIGHT'}],[{ownerUid:summoner.uid,tokenId,row:tokenCell[0],col:tokenCell[1],dir:'UP'}]);
  const r=executeLayout(f.match,f.ps,p);
  assert.equal(r.status,'complete',JSON.stringify(r));
  assert.equal(f.ps.board.get(`${start[0]},${start[1]}`)?.uid,summoner.uid);
  assert.equal(f.ps.board.get(`${tokenCell[0]},${tokenCell[1]}`)?.ownerUid,summoner.uid);
});
