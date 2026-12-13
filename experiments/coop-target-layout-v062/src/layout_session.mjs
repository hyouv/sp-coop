import { RoomSession, SOURCE, pieceDir, parseKey, tileKey,actionsFor,commandSkill,commandPlan } from './bindings.mjs';
import {fullOwn} from './inventory_view.mjs';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
import { executeLayout, currentTargets, stateFingerprint } from './executor.mjs';
const {compactOwn}=await import(pathToFileURL(path.join(SOURCE,'coop_local/adapter/session.mjs')).href);
const {attachBattleAudit}=await import(pathToFileURL(path.join(SOURCE,'coop_local/battle_audit.mjs')).href);
const DIRS=['RIGHT','UP','LEFT','DOWN'];
const DIR_TO_IDX={RIGHT:0,UP:1,LEFT:2,DOWN:3};
const LOCAL_PREP_ACTIONS=new Set(['g.buy','g.sell','g.refresh','g.freeze','g.levelUp','g.equip','g.destroy','g.move']);
const cells=Array.from({length:36},(_,i)=>[9+Math.floor(i/9),2+i%9]);
function parseEnvSet(name) {
  const raw=(process.env[name]||'').trim();
  return new Set(raw?raw.split(',').map(s=>s.trim()).filter(Boolean):[]);
}
function cardHasBannedBond(ps,card,bannedBonds) {
  if(!card||!bannedBonds.size)return false;
  const cid=card.chessId||card.id;
  if(!cid)return false;
  if(card.kind&&card.kind!=='chess')return false;
  const rec=ps.gd.chess(cid);
  return Array.isArray(rec?.bonds)&&rec.bonds.some(b=>bannedBonds.has(b));
}
// Only this command plan is deterministic and needs no random draws or payment.
export function feasibleAction(m,ps,action) {
  if(action.t==='g.bandSkip')return !m.isSolo && m.draft.order.length-m.draft.idx>1;
  if(action.t==='g.command') {
    const skill=commandSkill(ps);
    if(skill?.buffs[0]?.key==='skill_drop_hp_to_low_gain_coin')
      return !!commandPlan(ps,skill,action.target||{},{});
  }
  return true;
}

function applyActionBans(m,ps,own,phase,actions,forceBand=null) {
  if(phase==='BAND_DRAFT'&&process.env.ARK_ALLOWED_BANDS) {
    const allowed=parseEnvSet('ARK_ALLOWED_BANDS');
    actions=actions.filter(a=>a.t==='g.bandSkip'||(a.t==='g.band'&&allowed.has(a.bandId)));
    if(!actions.some(a=>a.t==='g.band'))throw new Error('No legal band in allowed_bands');
  }
  const bannedBands=parseEnvSet('ARK_BAN_BANDS');
  const bannedBonds=parseEnvSet('ARK_BAN_BONDS');
  if(!forceBand&&!bannedBands.size&&!bannedBonds.size)return actions;
  let out=actions;
  if(phase==='BAND_DRAFT'&&forceBand) {
    const forced=out.filter(a=>a.t==='g.band'&&a.bandId===forceBand);
    if(forced.length)out=forced;
  } else if(phase==='BAND_DRAFT'&&bannedBands.size) {
    const legalBands=out.filter(a=>a.t==='g.band'&&!bannedBands.has(a.bandId));
    if(legalBands.length)out=out.filter(a=>a.t!=='g.band'||!bannedBands.has(a.bandId));
  }
  if(bannedBonds.size) {
    const slots=ps.shop?.slots||[];
    out=out.filter(a=>{
      if(a.t!=='g.buy')return true;
      return !cardHasBannedBond(ps,slots[a.slot],bannedBonds);
    });
    if(phase==='SP_DRAFT'&&Array.isArray(m.sp?.cards)) {
      const legalChoices=out.filter(a=>a.t==='g.choice'&&!cardHasBannedBond(ps,m.sp.cards[a.idx],bannedBonds));
      if(legalChoices.length)out=out.filter(a=>a.t!=='g.choice'||!cardHasBannedBond(ps,m.sp.cards[a.idx],bannedBonds));
    } else if(Array.isArray(own?.choice?.options)) {
      const legalChoices=out.filter(a=>a.t==='g.choice'&&!cardHasBannedBond(ps,own.choice.options[a.idx],bannedBonds));
      if(legalChoices.length)out=out.filter(a=>a.t!=='g.choice'||!cardHasBannedBond(ps,own.choice.options[a.idx],bannedBonds));
    }
  }
  return out.length?out:actions;
}

function compactActions(actions) {
  const n=actions.length,out=new Array(n);
  for(let i=0;i<n;i++) {
    const a=actions[i],t=a.t;
    if(t==='g.move') {
      const to=a.to;
      out[i]=to.area==='board'?[6,a.uid,to.row,to.col,DIR_TO_IDX[a.dir||'RIGHT']??0]:[19,a.uid,to.idx];
    } else if(t==='g.ready') out[i]=[0];
    else if(t==='g.buy') out[i]=[1,a.slot];
    else if(t==='g.sell') out[i]=[2,a.uid];
    else if(t==='g.refresh') out[i]=[3];
    else if(t==='g.freeze') out[i]=[4];
    else if(t==='g.levelUp') out[i]=[5];
    else if(t==='g.equip') out[i]=[7,a.itemUid,a.targetUid,a.replaceUid==null?-1:a.replaceUid];
    else if(t==='g.destroy') out[i]=[8,a.uid];
    else if(t==='g.reward') out[i]=[9,a.idx];
    else if(t==='g.command') {
      const tgt=a.target;
      if(!tgt||Object.keys(tgt).length===0) out[i]=[10];
      else if('uid' in tgt) out[i]=[11,0,tgt.uid];
      else if('slot' in tgt) out[i]=[11,1,tgt.slot];
      else if('row' in tgt&&'col' in tgt) out[i]=[11,2,tgt.row,tgt.col];
      else throw Error('Unsupported compact g.command target: '+JSON.stringify(tgt));
    } else if(t==='g.commandChoice') out[i]=[12,a.idx];
    else if(t==='g.choice') out[i]=[13,a.idx];
    else if(t==='g.bondGroup') out[i]=[14,a.idx];
    else if(t==='g.infoReady') out[i]=[15];
    else if(t==='g.band') out[i]=[16,a.bandId];
    else if(t==='g.bandSkip') out[i]=[17];
    else if(t==='g.diyBring') out[i]=[18];
    else throw Error('Unsupported compact action type: '+t);
  }
  return out;
}

function compactTeamDetail(m,ps,phase) {
  if(phase!=='PREP'&&phase!=='SP_DRAFT')return null;
  if(!ps?.alive||typeof m._unitStatsOf!=='function')return null;
  const units=m._unitStatsOf(ps);
  if(!Array.isArray(units)||!units.length)return null;
  return {units:units.map(u=>({uid:u.uid,maxHp:u.maxHp,atk:u.atk,def:u.def,res:u.res,interval:u.interval,blockCnt:u.blockCnt,rangeLen:Array.isArray(u.range)?u.range.length:0}))};
}

export function layoutSpec(match,ps) {
  const operators=[];
  for(const [key,p] of ps.board)if(p.kind==='chess') {
    const [r,c]=parseKey(key);
    operators.push({uid:p.uid,id:p.id,source:12+(r-9)*9+c-2,area:'board',
      _golden:p.golden?1:0,_tier:p.tier||ps.gd.chess(p.id)?.tier||0,_items:(p.items||[]).length,
      tiles:cells.map(([rr,cc])=>Number(ps._legal(p,rr,cc)))});
  }
  for(let idx=0;idx<ps.hand.length;idx++) {
    const p=ps.hand[idx];
    if(p?.kind==='chess') {
      operators.push({uid:p.uid,id:p.id,source:48+idx,area:'hand',
        _golden:p.golden?1:0,_tier:p.tier||ps.gd.chess(p.id)?.tier||0,_items:(p.items||[]).length,
        tiles:cells.map(([rr,cc])=>Number(ps._legal(p,rr,cc)))});
    }
  }
  operators.sort((a,b)=>(b._golden-a._golden)||(b._tier-a._tier)||(b._items-a._items)||(a.uid-b.uid));
  for(const o of operators){delete o._golden;delete o._tier;delete o._items;}
  const groups=new Map();
  for(const [area, pieces] of [['board',[...ps.board.values()]],['hand',ps.hand],['temp',ps.temp]]) {
    for(const p of pieces)if(p?.kind==='token'&&operators.some(o=>o.uid===p.ownerUid)) {
      const key=`${p.ownerUid}:${p.id}`;
      const g=groups.get(key)||{ownerUid:p.ownerUid,id:p.id,count:0,boardCount:0,piece:p};
      g.count+=p.count||1;if(area==='board')g.boardCount+=p.count||1;groups.set(key,g);
    }
  }
  for(const o of operators)if(o.area==='hand') {
    const owner=ps.find(o.uid).piece,rec=ps.gd.chess(o.id);
    if(rec&&!ps.fieldsStandIn(rec)) {
      for(const {tokenId,count} of ps.gd.placeableTokens(o.id,ps.loadoutFor(rec))) {
        const key=`${o.uid}:${tokenId}`;
        if(!groups.has(key))groups.set(key,{ownerUid:o.uid,id:tokenId,count,boardCount:0,piece:{kind:'token',id:tokenId,ownerUid:o.uid,count}});
      }
    }
  }
  const summons=[...groups.values()].sort((a,b)=>a.ownerUid-b.ownerUid||a.id.localeCompare(b.id)).map(g=>{
    const ownerIndex=operators.findIndex(o=>o.uid===g.ownerUid),owner=ps.find(g.ownerUid).piece;
    const legal=operators[ownerIndex].tiles.flatMap((allowed,i)=>DIRS.map(dir=>allowed
      ?cells.map(([r,c])=>Number(ps._legal(g.piece,r,c,{piece:owner,key:tileKey(...cells[i]),dir})))
      :Array(36).fill(0)));
    return {ownerUid:g.ownerUid,id:g.id,count:g.count,required:g.boardCount,ownerIndex,legal};
  });
  const nonChessInHand=ps.hand.filter(p=>p&&p.kind!=='chess').length;
  const maxStash=Math.max(0,ps.hand.length-nonChessInHand);
  const units=operators.length+summons.reduce((n,g)=>n+g.count,0);
  if(units>256)throw Error(`Unexpected layout cardinality ${units}`);
  return {schema:'layout-mask/2',playerId:ps.playerId,round:match.round,basedOn:stateFingerprint(match,ps),
    deployCap:ps.deployCap,maxStash,operators,summons};
}

export class LayoutSession extends RoomSession {
  reset(seed,modeId,policyVersion=0,compact=false,forceBand=null) {
    this.forceBand=forceBand||null;
    this.pending=null;this.layoutFailures=new Map();
    this.layoutStats={attempts:0,complete:0,blocked:0,fallbacks:0,engine_moves:0,empty_ready:0};
    this._teamDetailCache=[null,null,null,null];this._teamDetailKey=null;
    this._teamOwnCache=[null,null,null,null];this._teamOwnKey=null;
    return super.reset(seed,modeId,policyVersion,compact);
  }
  _next(previous=null) {
    const frame=super._next(previous),m=this.match;
    if(process.env.STRONG_BATTLE_AUDIT==='1'&&this.auditedMatch!==m) {
      this.audit?.detach();this.audit=attachBattleAudit(m);this.auditedMatch=m;
    }
    if(this.audit&&this.auditedMatch===m) {
      frame.battleAudit=this.audit.drain();
      if(frame.terminal)frame.battleAuditSummary=this.audit.summary();
    }
    if(frame.terminal) {
      frame.layout_stats=this.layoutStats;
      frame.eliminatedRoundsBySeat=m.order.map(p=>p.eliminatedRound);
      frame.bossRound=m.gd.bossRound;
      frame.reward_public={round:m.round,players:m.publicView().players.map(p=>({seat:p.seat,lp:p.lp}))};
      frame.settlement=this.summary;frame.bossId=m.bossId;
      frame.hiddenReached=m.round>=m.gd.hiddenRound;frame.hiddenCleared=frame.roundsPassed>=m.gd.hiddenRound;
      return frame;
    }
    const pub=m.publicView(),ps=m.order[frame.seat];
    const own=fullOwn(ps);
    this.frame.own=own;
    const rawActions=actionsFor(m,ps,pub,own).filter(a=>feasibleAction(m,ps,a));
    const unrejected=this.rejected.size?rawActions.filter(a=>!this.rejected.has(JSON.stringify(a))):rawActions;
    this.frame.actions=applyActionBans(m,ps,own,frame.phase,unrejected,this.forceBand);
    frame.own=this.compact?compactOwn(own):own;
    frame.actions=this.frame.actions;
    frame.inventory_schema='full-engine-inventory/1';
    frame.pub.players=pub.players;frame.pub.bossPairs=pub.bossPairs;frame.pub.teamLp=pub.teamLp;
    frame.pub.draft=pub.draft?{order:pub.draft.order,turn:pub.draft.turn,picks:pub.draft.picks,skipsLeft:pub.draft.skipsLeft}:null;
    if(pub.sp&&frame.pub.sp)Object.assign(frame.pub.sp,{order:pub.sp.order,turn:pub.sp.turn,picks:pub.sp.picks});
    let teamDetails;
    if(frame.phase==='PREP') {
      const dkey=`${m.round}:${frame.phase}`;
      if(this._teamDetailKey!==dkey) {
        this._teamDetailKey=dkey;
        this._teamDetailCache=[null,null,null,null];
        this._teamOwnCache=[null,null,null,null];
      }
      const prevAct=previous?.action?.t;
      if(previous&&(!LOCAL_PREP_ACTIONS.has(prevAct)||previous.seat!==frame.seat)) {
        this._teamOwnCache=[null,null,null,null];
      } else if(previous&&Number.isInteger(previous.seat)&&previous.seat>=0&&previous.seat<4) {
        this._teamOwnCache[previous.seat]=null;
      }
      if(previous&&Number.isInteger(previous.seat)&&previous.seat>=0&&previous.seat<4&&previous.seat!==frame.seat) {
        this._teamDetailCache[previous.seat]=null;
      }
      this._teamDetailCache[frame.seat]=frame.detail||compactTeamDetail(m,m.order[frame.seat],frame.phase);
      teamDetails=m.order.map(p=>{
        if(this._teamDetailCache[p.seat]===null)this._teamDetailCache[p.seat]=compactTeamDetail(m,p,frame.phase);
        return this._teamDetailCache[p.seat];
      });
      if(this.compact)this._teamOwnCache[frame.seat]=frame.own;
      frame.team=m.order.map((p,i)=>{
        let cachedOwn=this._teamOwnCache[p.seat];
        if(cachedOwn===null){cachedOwn=compactOwn(fullOwn(p));this._teamOwnCache[p.seat]=cachedOwn;}
        return {seat:p.seat,own:cachedOwn,detail:teamDetails[i]};
      });
    } else if(frame.phase==='SP_DRAFT') {
      teamDetails=m.order.map(p=>p.seat===frame.seat?(frame.detail||compactTeamDetail(m,p,frame.phase)):compactTeamDetail(m,p,frame.phase));
      frame.team=m.order.map((p,i)=>({seat:p.seat,own:(p.seat===frame.seat&&this.compact)?frame.own:compactOwn(fullOwn(p)),detail:teamDetails[i]}));
    } else {
      teamDetails=m.order.map(()=>null);
      frame.team=m.order.map((p,i)=>({seat:p.seat,own:(p.seat===frame.seat&&this.compact)?frame.own:compactOwn(fullOwn(p)),detail:teamDetails[i]}));
    }
    frame.teamMeta=m.order.map(p=>({seat:p.seat,ready:!!p.ready,bossMate:m.bossMateView(p)}));
    frame.previous=previous;frame.layout_stats={...this.layoutStats};
    if(this.pending) {
      if(ps.playerId!==this.pending.playerId)throw Error('Layout seat changed');
      frame.layout_spec=this.pending;
      this.frame.actions=[{t:'g.ready',ready:true}];
      if(this.compact){frame.cactions=[[0]];delete frame.actions;}else{frame.actions=this.frame.actions;delete frame.cactions;}
    } else if(frame.phase==='PREP') {
      const keep=this.frame.actions.filter(a=>a.t!=='g.move'||ps.find(a.uid)?.area==='temp');
      this.frame.actions=keep;
      if(!keep.length)throw Error('No economy action');
      if(this.compact){frame.cactions=compactActions(keep);delete frame.actions;}else{frame.actions=keep;delete frame.cactions;}
    } else if(this.compact) {
      frame.cactions=compactActions(this.frame.actions);delete frame.actions;
    } else {
      delete frame.cactions;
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
    return super.step(msg);
  }
  _validate(msg) {
    if(!this.frame||msg.decision_id!==this.frame.decision_id||(msg.policy_version??null)!==this.policyVersion)throw Error('Stale layout decision or policy');
  }
  layout(msg) {
    this._validate(msg);if(!this.pending)throw Error('No pending target');
    const ps=this.match.order[this.frame.seat],scope=this.pending;
    const plan={schema:'target-layout/2',playerId:scope.playerId,round:scope.round,basedOn:scope.basedOn,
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
    this.actionsBySeat[ps.seat]++;this.cursor=(ps.seat+1)%this.match.order.length;this.decision++;this.rejected.clear();
    const frame=this._next({seat:ps.seat,action:{t:'target_layout'},accepted:true});
    frame.layout_execution=layoutResult;return frame;
  }
}
