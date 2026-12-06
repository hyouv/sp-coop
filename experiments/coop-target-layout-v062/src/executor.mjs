// SPDX-License-Identifier: GPL-3.0-or-later
// Deterministic target realization, not a combat/placement evaluator.
import { createHash } from 'node:crypto';
import { actionsFor, pieceDir, tileKey, parseKey, inField } from './bindings.mjs';

const order = (v) => Array.isArray(v) ? v.map(order) : v && typeof v === 'object'
  ? Object.fromEntries(Object.keys(v).sort().map(k => [k, order(v[k])])) : v;
const canonical = v => JSON.stringify(order(v));
const hash = v => createHash('sha256').update(canonical(v)).digest('hex');
const group = p => `${p.ownerUid}:${p.tokenId ?? p.id}`;
const targetKey = p => tileKey(p.row, p.col);
const sameLocation = (loc, t) => loc?.area === 'board' && loc.key === targetKey(t);
const atTarget = (loc, t) => sameLocation(loc, t) && pieceDir(loc.piece) === t.dir;
const directions = new Set(['RIGHT', 'UP', 'LEFT', 'DOWN']);

function locations(ps) {
  return [...ps.board].map(([key, piece]) => ({area:'board', key, piece}))
    .concat(ps.hand.map((piece, idx) => ({area:'hand', idx, piece})),
      ps.temp.map((piece, idx) => ({area:'temp', idx, piece}))).filter(x => x.piece);
}

function stock(ps) {
  const counts = {};
  for (const {piece:p} of locations(ps)) if (p.kind === 'token') counts[group(p)] = (counts[group(p)] || 0) + (p.count || 1);
  return counts;
}

function inventory(ps) {
  // Position/facing may change. Everything else on non-token instances must survive,
  // including equipment UID/order, elite identity, progress and attached metadata.
  return locations(ps).filter(x => x.piece.kind !== 'token').map(({piece:p}) => {
    const {dir, ...identity} = p;
    return identity;
  }).sort((a,b) => a.uid-b.uid);
}

export function stateFingerprint(match, ps) {
  return hash({round:match.round, phase:match.phase, playerId:ps.playerId,
    stage:match.stageId, ready:ps.ready, deployCap:ps.deployCap,
    board:[...ps.board].sort(([a],[b])=>a.localeCompare(b)), hand:ps.hand, temp:ps.temp,
    map:[...ps.deployMap()].sort(([a],[b])=>a.localeCompare(b)),
    loadout:ps.loadout, ops:ps.ops, standIns:ps.standIns, bandId:ps.bandId,
    deployField:ps.deployField, commandMarks:ps.commandMarks});
}

export function makePlan(match, ps, operators, summons=[]) {
  return {schema:'target-layout/2', playerId:ps.playerId, round:match.round,
    basedOn:stateFingerprint(match, ps), operators:structuredClone(operators), summons:structuredClone(summons)};
}

export function currentTargets(ps) {
  const operators=[], summons=[];
  for (const [key,p] of ps.board) {
    const [row,col]=parseKey(key), target={row,col,dir:pieceDir(p)};
    if (p.kind==='chess') operators.push({uid:p.uid,...target});
    else if (p.kind==='token') summons.push({ownerUid:p.ownerUid,tokenId:p.id,...target});
  }
  return {operators:operators.sort((a,b)=>a.uid-b.uid),summons};
}

function expectedStock(ps, planOperators) {
  const counts={};
  for (const {piece:p} of locations(ps)) {
    if (p.kind==='token' && planOperators.some(o=>o.uid===p.ownerUid)) counts[group(p)]=(counts[group(p)]||0)+(p.count||1);
  }
  for (const t of planOperators) {
    const loc=ps.find(t.uid);
    if (loc?.area!=='hand') continue;
    const rec=ps.gd.chess(loc.piece.id);
    if (!rec || ps.fieldsStandIn(rec)) continue;
    for (const {tokenId,count} of ps.gd.placeableTokens(loc.piece.id, ps.loadoutFor(rec))) {
      const k=`${t.uid}:${tokenId}`;
      if (!(k in counts)) counts[k]=count;
    }
  }
  return counts;
}

export function validatePlan(match, ps, plan) {
  if (plan?.schema!=='target-layout/2' || plan.playerId!==ps.playerId || plan.round!==match.round) return 'WRONG_PLAN_SCOPE';
  if (match.phase!=='PREP' || !ps.alive || ps.ready) return 'NOT_EDITABLE_PREP';
  if (plan.basedOn!==stateFingerprint(match,ps)) return 'STALE_PLAN';
  if (!Array.isArray(plan.operators) || !Array.isArray(plan.summons)) return 'BAD_SCHEMA';
  if (plan.operators.some(p=>!p || !Number.isSafeInteger(p.uid)) ||
      plan.summons.some(p=>!p || !Number.isSafeInteger(p.ownerUid) || typeof p.tokenId!=='string')) return 'BAD_SCHEMA';
  const allChess=[...ps.board.values(), ...ps.hand.filter(Boolean)].filter(p=>p.kind==='chess');
  const byUid=new Map(allChess.map(p=>[p.uid,p]));
  const ids=plan.operators.map(p=>p.uid);
  if (new Set(ids).size!==ids.length || ids.some(id=>!byUid.has(id))) return 'ROSTER_CHANGED';
  if (plan.operators.length>ps.deployCap) return 'DEPLOY_CAP_EXCEEDED';
  const nonChessInHand=ps.hand.filter(p=>p && p.kind!=='chess').length;
  if (allChess.length-plan.operators.length>ps.hand.length-nonChessInHand) return 'HAND_FULL';
  const occupied=new Set(), available=expectedStock(ps, plan.operators), wanted={};
  for (const t of [...plan.operators,...plan.summons]) {
    if (!inField(t.row,t.col) || !directions.has(t.dir)) return 'BAD_COORDINATE_OR_DIRECTION';
    const k=targetKey(t); if (occupied.has(k)) return 'DUPLICATE_TARGET'; occupied.add(k);
  }
  for (const t of plan.operators) {
    const p=byUid.get(t.uid);
    if (!p || !ps._legal(p,t.row,t.col)) return 'ILLEGAL_OPERATOR_TILE';
  }
  for (const t of plan.summons) {
    const owner=plan.operators.find(p=>p.uid===t.ownerUid);
    if (!owner) return 'MISSING_SUMMON_OR_OWNER';
    wanted[group(t)]=(wanted[group(t)]||0)+1;
    if (wanted[group(t)]>(available[group(t)]||0)) return 'INSUFFICIENT_SUMMONS';
    const instance=locations(ps).find(x=>x.piece.kind==='token' && group(x.piece)===group(t))?.piece
      || {kind:'token', id:t.tokenId, ownerUid:t.ownerUid, count:1};
    // Ask the original rule method using the owner's FINAL position and facing.
    const ownerAfter={piece:byUid.get(owner.uid),key:targetKey(owner),dir:owner.dir};
    if (!ps._legal(instance,t.row,t.col,ownerAfter)) return 'ILLEGAL_SUMMON_TARGET';
  }
  return null;
}

function moves(match,ps) {
  const own=ps.privateView();
  // The UI's visible temp row is not the entire engine inventory. Preserve all slots.
  own.temp=ps.temp;
  return actionsFor(match,ps,match.publicView(),own).filter(a=>a.t==='g.move');
}

function matchesAction(a,t) {
  return a.to?.area==='board' && a.to.row===t.row && a.to.col===t.col && a.dir===t.dir;
}

function placedSummons(ps,targets) {
  const locked=new Set(), missing=[];
  for (const t of targets) {
    const p=ps.board.get(targetKey(t));
    if (p?.kind==='token' && group(p)===group(t) && pieceDir(p)===t.dir) locked.add(p.uid);
    else missing.push(t);
  }
  return {locked,missing};
}

function nextMove(match,ps,plan,usedBuffers) {
  const legal=moves(match,ps);
  const wantIds=new Set(plan.operators.map(t=>t.uid));
  const unwanted=[...ps.board.values()].filter(p=>p.kind==='chess' && !wantIds.has(p.uid));
  const toDeploy=plan.operators.filter(t=>ps.find(t.uid)?.area==='hand');
  if (unwanted.length || toDeploy.length) {
    if (unwanted.length) {
      for (const u of unwanted) {
        const a=legal.find(a=>a.uid===u.uid && a.to?.area==='hand' && ps.hand[a.to.idx]==null);
        if (a) return {action:a,reason:'withdraw_unwanted'};
      }
    }
    if (toDeploy.length && ps.deployCount<ps.deployCap) {
      for (const t of toDeploy) {
        const a=legal.find(a=>a.uid===t.uid && matchesAction(a,t) && !ps.board.has(targetKey(t)));
        if (a) return {action:a,reason:'deploy_target'};
      }
      for (const t of toDeploy) {
        const a=legal.find(a=>a.uid===t.uid && a.to?.area==='board' && !ps.board.has(tileKey(a.to.row,a.to.col)));
        if (a) return {action:a,reason:'deploy_buffer'};
      }
    }
    if (unwanted.length && toDeploy.length) {
      const unwantedIds=new Set(unwanted.map(u=>u.uid));
      for (const t of toDeploy) {
        const a=legal.find(a=>a.uid===t.uid && matchesAction(a,t) && unwantedIds.has(ps.board.get(targetKey(t))?.uid));
        if (a) return {action:a,reason:'swap_deploy_target'};
      }
      for (const t of toDeploy) {
        const a=legal.find(a=>a.uid===t.uid && a.to?.area==='board' && unwantedIds.has(ps.board.get(tileKey(a.to.row,a.to.col))?.uid));
        if (a) return {action:a,reason:'swap_deploy_unwanted'};
      }
      for (const u of unwanted) {
        const a=legal.find(a=>a.uid===u.uid && a.to?.area==='hand' && wantIds.has(ps.hand[a.to.idx]?.uid));
        if (a) return {action:a,reason:'swap_withdraw_unwanted'};
      }
    }
    for (const p of ps.board.values()) if (p.kind==='token') {
      const a=legal.find(a=>a.uid===p.uid && a.to?.area==='hand');
      if (a) return {action:a,reason:'clear_dependent_summon'};
    }
  }
  const incomplete=plan.operators.filter(t=>!atTarget(ps.find(t.uid),t));
  if (incomplete.length) {
    // Final destinations first (for board operators; hand operators wait for deploy above).
    for (const t of incomplete) {
      if (ps.find(t.uid)?.area!=='board') continue;
      const a=legal.find(a=>a.uid===t.uid && matchesAction(a,t));
      if (a) return {action:a,reason:'operator_target'};
    }
    // A summon can obstruct a tile/swap or make a full-hand reorientation impossible.
    // Only engine-enumerated withdrawal/stack merges may clear it.
    const changedOwners=new Set(incomplete.map(t=>t.uid));
    const blockers=new Set(incomplete.map(t=>ps.board.get(targetKey(t))?.uid));
    const tokens=[...ps.board.values()].filter(p=>p.kind==='token' && (changedOwners.has(p.ownerUid)||blockers.has(p.uid)));
    for (const p of tokens) {
      const a=legal.find(a=>a.uid===p.uid && a.to?.area==='hand');
      if (a) return {action:a,reason:'clear_dependent_summon'};
    }
    // A bounded empty-board buffer breaks mixed-terrain permutation cycles.
    // Never withdraw an operator just to create scratch space (summons may be deleted).
    const candidates=[...tokens.map(p=>p.uid),...incomplete.map(t=>ps.board.get(targetKey(t))?.uid),...incomplete.map(t=>t.uid)];
    for (const uid of [...new Set(candidates)]) {
      const loc=ps.find(uid); if (loc?.area!=='board') continue;
      const finished=plan.operators.find(t=>t.uid===uid && atTarget(loc,t)); if (finished) continue;
      for (const a of legal) {
        if (a.uid!==uid || a.to?.area!=='board' || a.dir!==pieceDir(loc.piece)) continue;
        const key=tileKey(a.to.row,a.to.col), signature=`${uid}:${key}`;
        if (ps.board.has(key) || usedBuffers.has(signature)) continue;
        usedBuffers.add(signature);
        return {action:a,reason:'empty_board_buffer'};
      }
    }
    return null;
  }
  // All owners are fixed before any final summon placement. Token UIDs can merge or
  // be recreated by stack splits, so re-bind (owner UID, token type) every step.
  const {locked,missing}=placedSummons(ps,plan.summons);
  for (const t of missing) {
    for (const loc of locations(ps)) {
      const p=loc.piece;
      if (p.kind!=='token' || group(p)!==group(t) || locked.has(p.uid)) continue;
      const a=legal.find(a=>a.uid===p.uid && matchesAction(a,t));
      // Never displace a finalized operator or a finalized summon.
      const occupant=ps.board.get(targetKey(t));
      if (a && (!occupant || (occupant.kind==='token' && !locked.has(occupant.uid)))) return {action:a,reason:'summon_target'};
    }
  }
  // Remove surplus deployed summons only by legal return-to-hand/stack moves.
  for (const p of ps.board.values()) if (p.kind==='token' && !locked.has(p.uid)) {
    const a=legal.find(a=>a.uid===p.uid && a.to?.area==='hand');
    if (a) return {action:a,reason:'summon_return'};
  }
  return null;
}

function complete(ps,plan) {
  const want=new Set(plan.operators.map(t=>t.uid));
  if ([...ps.board.values()].some(p=>p.kind==='chess' && !want.has(p.uid))) return false;
  if (plan.operators.some(t=>!atTarget(ps.find(t.uid),t))) return false;
  const {locked,missing}=placedSummons(ps,plan.summons);
  return !missing.length && [...ps.board.values()].every(p=>p.kind==='chess'||locked.has(p.uid));
}

export function executeLayout(match, ps, input, {maxSteps=128}={}) {
  const plan=structuredClone(input), trace=[];
  if (!Number.isInteger(maxSteps)||maxSteps<1||maxSteps>512) throw new RangeError('maxSteps must be 1..512');
  const finish=(status,reason)=>({status,reason,steps:trace.length,trace,finalFingerprint:stateFingerprint(match,ps),actual:currentTargets(ps)});
  const invalid=validatePlan(match,ps,plan);
  if (invalid) return finish('invalid',invalid);
  const identities=canonical(inventory(ps));
  const seen=new Set(), buffers=new Set();
  for (let step=0;step<=maxSteps;step++) {
    if (match.round!==plan.round||match.phase!=='PREP'||!ps.alive||ps.ready) return finish('stale','PREP_CHANGED');
    if (canonical(inventory(ps))!==identities) return finish('stale','INVENTORY_OR_IDENTITY_CHANGED');
    if (complete(ps,plan)) return finish('complete',null);
    if (step===maxSteps) return finish('blocked','STEP_BUDGET');
    const state=stateFingerprint(match,ps);
    if (seen.has(state)) return finish('blocked','REPEATED_STATE'); seen.add(state);
    const choice=nextMove(match,ps,plan,buffers);
    if (!choice) return finish('blocked','NO_SAFE_MOVE');
    // The sole mutation boundary. No direct board writes, rule simulation or READY.
    const result=match.handle(ps.playerId,choice.action);
    trace.push({step,reason:choice.reason,action:structuredClone(choice.action),result:structuredClone(result)});
    if (!result?.ok) return finish('rejected',result?.error||result?.code||'ENGINE_REJECTED');
  }
}
