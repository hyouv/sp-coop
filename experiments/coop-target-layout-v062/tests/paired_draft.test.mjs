import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { LayoutSession } from '../src/layout_session.mjs';

const cfg=JSON.parse(readFileSync(new URL('../config/ppo-coop-v5-m0-ddp2-paired.json',import.meta.url)));
for(const mode of cfg.train_modes) test('four expert bands only: '+mode,t=>{
  const s=new LayoutSession({headless:false});
  const old=process.env.ARK_ALLOWED_BANDS;
  t.after(()=>{
    s.dispose();
    if(old===undefined)delete process.env.ARK_ALLOWED_BANDS;
    else process.env.ARK_ALLOWED_BANDS=old;
  });
  const allowed=new Set(cfg.allowed_bands);
  process.env.ARK_ALLOWED_BANDS=cfg.allowed_bands.join(',');
  for(let seed=0;seed<8;seed++) {
    let f=s.reset(960001000+seed,mode,0,true);
    for(let i=0;f.phase!=='PREP'&&i<80;i++){
      let index=0;
      if(f.phase==='BAND_DRAFT'){
        const actions=s.frame.actions;
        assert.ok(actions.every(a=>a.t==='g.bandSkip'||allowed.has(a.bandId)));
        const skip=actions.findIndex(a=>a.t==='g.bandSkip');
        if(seed%2&&skip>=0)index=skip;
        else index=actions.findIndex(a=>a.t==='g.band');
      }
      f=s.step({decision_id:f.decision_id,policy_version:0,action_key:index});
    }
    assert.equal(f.phase,'PREP');
    assert.deepEqual(new Set(f.pub.players.map(p=>p.bandId)),allowed);
  }
});
