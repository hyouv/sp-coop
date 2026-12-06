import { RoomSession, SOURCE, pieceDir, parseKey, tileKey,actionsFor } from './bindings.mjs';
import {fullOwn} from './inventory_view.mjs';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
import { executeLayout, currentTargets, stateFingerprint } from './executor.mjs';
const {compactOwn}=await import(pathToFileURL(path.join(SOURCE,'coop_local/adapter/session.mjs')).href);
const {attachBattleAudit}=await import(pathToFileURL(path.join(SOURCE,'coop_local/battle_audit.mjs')).href);
export const PREP_MOVE_CAP=16;
const DIRS=['RIGHT','UP','LEFT','DOWN'];
const cells=Array.from({length:36},(_,i)=>[9+Math.floor(i/9),2+i%9]);

export function layoutSpec(match,ps) {
  const operators=[...ps.board].filter(([,p])=>p.kind==='chess').sort((a,b)=>a[1].uid-b[1].uid)
    .map(([key,p])=>({uid:p.uid,id:p.id,source:12+(parseKey(key)[0]-9)*9+parseKey(key)[1]-2,
      tiles:cells.map(([r,c])=>Number(ps._legal(p,r,c)))}));
  const groups=new Map();
  for(const [area, pieces] of [['board',[...ps.board.values()]],['hand',ps.hand],['temp',ps.temp]]) {
    for(const p of pieces)if(p?.kind==='token'&&operators.some(o=>o.uid===p.ownerUid)) {
      const key=`${p.ownerUid}:${p.id}`;
      const g=groups.get(key)||{ownerUid:p.ownerUid,id:p.id,count:0,boardCount:0,piece:p};
      g.count+=p.count||1;if(area==='board')g.boardCount+=p.count||1;groups.set(key,g);
    }
  }
  const summons=[...groups.values()].sort((a,b)=>a.ownerUid-b.ownerUid||a.id.localeCompare(b.id)).map(g=>{
    const ownerIndex=operators.findIndex(o=>o.uid===g.ownerUid),owner=ps.find(g.ownerUid).piece;
    const legal=operators[ownerIndex].tiles.flatMap((allowed,i)=>DIRS.map(dir=>allowed
      ?cells.map(([r,c])=>Number(ps._legal(g.piece,r,c,{piece:owner,key:tileKey(...cells[i]),dir})))
      :Array(36).fill(0)));
    return {ownerUid:g.ownerUid,id:g.id,count:g.count,required:g.boardCount,ownerIndex,legal};
  });
  const units=operators.length+summons.reduce((n,g)=>n+g.count,0);
  if(units>256)throw Error(`Unexpected layout cardinality ${units}`);
  return {schema:'layout-mask/1',playerId:ps.playerId,round:match.round,basedOn:stateFingerprint(match,ps),operators,summons};
}

export class LayoutSession extends RoomSession {
  reset(...args) {
    this.pending=null;this.layoutFailures=new Map();
    this.prepMoves=new Map();this._pendingMoveKey=null;
    this.layoutStats={attempts:0,complete:0,blocked:0,fallbacks:0,engine_moves:0,empty_ready:0};
    return super.reset(...args);
  }
  _next(previous=null) {
    const frame=super._next(previous),m=this.match;
    if(this._pendingMoveKey&&previous?.accepted) {
      this.prepMoves.set(this._pendingMoveKey,(this.prepMoves.get(this._pendingMoveKey)||0)+1);
    }
    this._pendingMoveKey=null;
    if(process.env.STRONG_BATTLE_AUDIT==='1'&&this.auditedMatch!==m) {
      this.audit?.detach();this.audit=attachBattleAudit(m);this.auditedMatch=m;
    }
    if(this.audit&&this.auditedMatch===m) {
      frame.battleAudit=this.audit.drain();
      if(frame.terminal)frame.battleAuditSummary=this.audit.summary();
    }
    if(frame.terminal) {
      frame.layout_stats=this.layoutStats;
      frame.reward_public={round:m.round,players:m.publicView().players.map(p=>({seat:p.seat,lp:p.lp}))};
      frame.settlement=this.summary;frame.bossId=m.bossId;
      frame.hiddenReached=m.round>=m.gd.hiddenRound;frame.hiddenCleared=frame.roundsPassed>=m.gd.hiddenRound;
      return frame;
    }
    const pub=m.publicView(),ps=m.order[frame.seat];
    const own=fullOwn(ps);
    this.frame.own=own;
    this.frame.actions=actionsFor(m,ps,pub,own).filter(a=>!this.rejected.has(JSON.stringify(a)));
    frame.own=this.compact?compactOwn(own):own;
    delete frame.cactions;
    frame.actions=this.frame.actions;
    frame.inventory_schema='full-engine-inventory/1';
    frame.pub.players=pub.players;frame.pub.bossPairs=pub.bossPairs;frame.pub.teamLp=pub.teamLp;
    frame.pub.draft=pub.draft?{order:pub.draft.order,turn:pub.draft.turn,picks:pub.draft.picks,skipsLeft:pub.draft.skipsLeft}:null;
    if(pub.sp&&frame.pub.sp)Object.assign(frame.pub.sp,{order:pub.sp.order,turn:pub.sp.turn,picks:pub.sp.picks});
    frame.team=m.order.map(p=>({seat:p.seat,own:compactOwn(fullOwn(p))}));
    frame.teamMeta=m.order.map(p=>({seat:p.seat,ready:!!p.ready,bossMate:m.bossMateView(p)}));
    frame.previous=previous;frame.layout_stats={...this.layoutStats};
    if(this.pending) {
      if(ps.playerId!==this.pending.playerId)throw Error('Layout seat changed');
      frame.layout_spec=this.pending;
      this.frame.actions=[{t:'g.ready',ready:true}];
      if(frame.cactions)frame.cactions=[[0]];else frame.actions=this.frame.actions;
    } else if(frame.phase==='PREP') {
      const atMoveCap=(this.prepMoves.get(`${m.round}:${ps.seat}`)||0)>=PREP_MOVE_CAP;
      const underCap=ps.deployCount<ps.deployCap;
      const hasEmptyBoardTarget=new Set();
      if(underCap) {
        for(const a of this.frame.actions) {
          if(a.t!=='g.move'||a.to?.area!=='board')continue;
          const loc=ps.find(a.uid);
          if((loc?.area==='hand'||loc?.area==='temp')&&!ps.board.has(tileKey(a.to.row,a.to.col))) {
            hasEmptyBoardTarget.add(a.uid);
          }
        }
      }
      const keep=this.frame.actions.map((a,i)=>({a,i})).filter(({a})=>{
        if(a.t!=='g.move')return true;
        const loc=ps.find(a.uid);
        // Economy chooses roster and inventory; in-board positioning belongs to layout.
        if(loc?.area==='board'&&a.to?.area==='board')return false;
        if(atMoveCap&&loc?.area!=='temp') {
          if(!(ps.deployCount===0&&loc?.area==='hand'&&a.to?.area==='board'&&!ps.board.has(tileKey(a.to.row,a.to.col))))return false;
        }
        if(underCap&&(loc?.area==='hand'||loc?.area==='temp')&&a.to?.area==='board'
           &&ps.board.has(tileKey(a.to.row,a.to.col))&&hasEmptyBoardTarget.has(a.uid))return false;
        return true;
      });
      this.frame.actions=keep.map(x=>x.a);
      if(frame.cactions)frame.cactions=keep.map(x=>frame.cactions[x.i]);else frame.actions=this.frame.actions;
      if(!keep.length)throw Error('No economy action');
    }
    return frame;
  }
  step(msg) {
    if(this.pending)throw Error('Pending layout requires a layout request');
    const action=this.frame?.actions[msg.action_key];
    if(this.frame?.phase==='PREP'&&action?.t==='g.ready'&&action.ready) {
      this._validate(msg);
      const ps=this.match.order[this.frame.seat],key=`${this.match.round}:${ps.seat}`;
      if((this.layoutFailures.get(key)||0)>=2) {
        this.layoutStats.fallbacks++;
        return this._ready(ps,{status:'fallback',reason:'TWO_BLOCKED_PLANS',steps:0},msg);
      }
      this.pending=layoutSpec(this.match,ps);this.cursor=ps.seat;this.decision++;
      return this._next({seat:ps.seat,action:{t:'finish_prep'},accepted:true});
    }
    const isCountedMove=this.frame?.phase==='PREP'&&action?.t==='g.move'
      &&this.match.order[this.frame.seat]?.find(action.uid)?.area!=='temp';
    this._pendingMoveKey=isCountedMove?`${this.match.round}:${this.frame.seat}`:null;
    try {
      return super.step(msg);
    } finally {
      this._pendingMoveKey=null;
    }
  }
  _validate(msg) {
    if(!this.frame||msg.decision_id!==this.frame.decision_id||(msg.policy_version??null)!==this.policyVersion)throw Error('Stale layout decision or policy');
  }
  layout(msg) {
    this._validate(msg);if(!this.pending)throw Error('No pending target');
    const ps=this.match.order[this.frame.seat],scope=this.pending;
    const plan={schema:'target-layout/1',playerId:scope.playerId,round:scope.round,basedOn:scope.basedOn,
      operators:msg.operators,summons:msg.summons};
    const result=executeLayout(this.match,ps,plan);
    this.layoutStats.attempts++;this.layoutStats.engine_moves+=result.steps;
    this.actionsBySeat[ps.seat]+=result.trace.filter(t=>t.result?.ok).length;
    this.pending=null;
    if(result.status==='invalid'||result.status==='stale'||result.status==='rejected')throw Error(`Layout correctness failure: ${JSON.stringify(result)}`);
    if(result.status==='complete'&&ps.privateView().canReady) {
      this.layoutStats.complete++;
      return this._ready(ps,result,msg);
    }
    if(result.status==='complete'){result.status='blocked';result.reason='TEMP_OR_CHOICE_REMAINS';}
    this.layoutStats.blocked++;
    const key=`${this.match.round}:${ps.seat}`;this.layoutFailures.set(key,(this.layoutFailures.get(key)||0)+1);
    this.cursor=ps.seat;this.decision++;this.rejected.clear();
    const frame=this._next({seat:ps.seat,action:{t:'target_layout'},accepted:true});
    frame.layout_execution=result;return frame;
  }
  _ready(ps,layoutResult,msg) {
    layoutResult.actual=currentTargets(ps);
    if(ps.deployCount===0)this.layoutStats.empty_ready++;
    const result=this.match.handle(ps.playerId,{t:'g.ready',ready:true});
    if(!result?.ok)throw Error(`Ready after layout refused ${JSON.stringify(result)}`);
    this.actionsBySeat[ps.seat]++;this.cursor=(ps.seat+1)%4;this.decision++;this.rejected.clear();
    const frame=this._next({seat:ps.seat,action:{t:'target_layout'},accepted:true});
    frame.layout_execution=layoutResult;return frame;
  }
}
