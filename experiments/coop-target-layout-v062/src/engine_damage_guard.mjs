// Opt-in correction at the original Battle entry point. Pinned engine files stay unchanged.
// Pegasus is extra damage, but its legacy descriptor lacks ADDITION. The arcane
// rider therefore treats it as a new ordinary hit and recursively re-triggers it.
export const PATCH_ID='pegasus-addition-v1';
let hits=0;
export const patchHits=()=>hits;
export function installPegasusGuard(Battle) {
  const original=Battle.prototype.dealDamage;
  if(original.arkPatch===PATCH_ID)throw new Error('Pegasus guard already installed');
  function guarded(...args) {
    const index=args.length===1?0:2,damage=args[index];
    if(damage?.tags?.includes('item:pegasus')&&damage.attackType!=='ADDITION') {
      args[index]={...damage,attackType:'ADDITION'};hits++;
    }
    return original.apply(this,args);
  }
  guarded.arkPatch=PATCH_ID;Battle.prototype.dealDamage=guarded;
  return ()=>{if(Battle.prototype.dealDamage!==guarded)throw new Error('Guard changed unexpectedly');Battle.prototype.dealDamage=original;};
}
