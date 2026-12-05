import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {ENGINE,data} from '../src/bindings.mjs';
import {installPegasusGuard,patchHits} from '../src/engine_damage_guard.mjs';
const load=p=>import(pathToFileURL(path.join(ENGINE,p)).href);
const {Battle}=await load('server/sim/Battle.js');
const {arcaneRider}=await load('server/sim/content/bonds/regulation.js');
const {installItem}=await load('server/sim/content/items/battle.js');

function fixture(pegasus=true,arcane=true) {
  const b=new Battle({data,autoFinish:false,recordEvents:false,logger:{log(){},warn(){},error(){}},
    players:[{playerId:'p0',units:[{uid:1,chessId:'chess_char_5_11_a',row:9,col:2,dir:'RIGHT',items:[]}]}]});
  b.start();const source=b.allyUnits[0];assert.ok(source?.deployed);
  const target=b.spawnEnemy('enemy_1116_liprr_2',{at:[9,3],mods:{hpMul:1000000}});
  assert.ok(target?.alive);
  if(pegasus)installItem(b,source,'chess_item_6_12_e_a');
  if(arcane)b.on('damaged',c=>{if(c.source===source&&c.target===target)arcaneRider(b,c,{atk_base:.2,atk_per_stack:0});});
  const damage=[];b.on('damaged',c=>damage.push({type:c.type,amount:c.amount,tags:[...(c.dmg?.tags||[])],attackType:c.dmg?.attackType}));
  return {b,source,target,damage};
}
test('original real damage pipeline reproduces cross-effect recursion; opt-in correction terminates it',()=>{
  const old=fixture();old.b.dealDamage(old.source,old.target,{type:'phys',amount:10000});
  assert.ok(old.b.errorCount>0,'fixture must reproduce the original hook-depth error');
  const remove=installPegasusGuard(Battle);
  try {
    const fixed=fixture(),before=patchHits();fixed.b.dealDamage(fixed.source,fixed.target,{type:'phys',amount:10000});
    assert.equal(fixed.b.errorCount,0);assert.ok(patchHits()>before);
    const peg=fixed.damage.filter(x=>x.tags.includes('item:pegasus'));
    assert.equal(peg.length,2);assert.ok(peg.every(x=>x.attackType==='ADDITION'));
    assert.equal(fixed.damage.filter(x=>x.tags.includes('bond:arcane')).length,1);
    assert.equal(fixed.damage.length,4);
  }finally{remove();}
});
test('ordinary damage and Pegasus without arcane keep their amounts',()=>{
  for(const pegasus of [false,true]) {
    const original=fixture(pegasus,false);original.b.dealDamage(original.source,original.target,{type:'phys',amount:10000});
    const remove=installPegasusGuard(Battle);
    try {
      const fixed=fixture(pegasus,false);fixed.b.dealDamage(fixed.source,fixed.target,{type:'phys',amount:10000});
      assert.equal(fixed.b.errorCount,0);
      assert.deepEqual(fixed.damage.map(x=>[x.type,x.amount,x.tags]),original.damage.map(x=>[x.type,x.amount,x.tags]));
    }finally{remove();}
  }
});
