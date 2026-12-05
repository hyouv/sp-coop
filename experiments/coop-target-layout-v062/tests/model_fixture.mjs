import { LayoutSession,layoutSpec } from '../src/layout_session.mjs';
import { parseKey } from '../src/bindings.mjs';
import { executeLayout } from '../src/executor.mjs';
import { readFileSync } from 'node:fs';
const s=new LayoutSession({headless:false});
try {
  let f=s.reset(81000001,'mode_multi_hard',0,true);
  for(let i=0;f.phase!=='PREP'&&i<80;i++)f=s.step({decision_id:f.decision_id,policy_version:0,action_key:0});
  if(f.phase!=='PREP')throw Error('Fixture did not reach prep');
  s.cursor=0;const p=s.match.order[0];p.addFunds(1000,{reason:'test'});
  while(p.deployCap<3){if(!p.levelUp().ok)throw Error('Fixture level failed');}
  for(const id of ['chess_char_1_19_a','chess_char_1_19_b','chess_char_4_22_a']) {
    const piece=p.newPiece('chess',id);p.stow(piece);
    const [row,col]=[...p.deployMap().keys()].map(parseKey).find(([r,c])=>!p.board.has(`${r},${c}`)&&p._legal(piece,r,c));
    if(!s.match.handle(p.playerId,{t:'g.move',uid:piece.uid,to:{area:'board',row,col},dir:'RIGHT'}).ok)throw Error('Fixture deployment failed');
  }
  const economy=s._next();s.pending=layoutSpec(s.match,p);const layout=s._next();
  if(process.argv.includes('--execute')) {
    const chosen=JSON.parse(readFileSync(0,'utf8'));
    const r=executeLayout(s.match,p,{schema:'target-layout/1',playerId:s.pending.playerId,round:s.pending.round,basedOn:s.pending.basedOn,...chosen});
    process.stdout.write(JSON.stringify(r));
  } else process.stdout.write(JSON.stringify({economy,layout}));
  if(s.collected!==0)throw Error('Fixture must not run a battle');
}finally{s.dispose();}
