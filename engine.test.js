import test from 'node:test';
import assert from 'node:assert/strict';
import {START,Agent,whiteMoves,playWhite,blackMoves,playBlack,afterWhite,inCheck,transition} from './engine.js';
function seeded(seed=123) {return ()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32);}

test('rook cannot cross its king; kings cannot touch',()=>{
  assert(!whiteMoves({k:13,r:12,b:0}).some(a=>a.piece==='r'&&a.to===14));
  assert(!whiteMoves({k:10,r:12,b:0}).some(a=>a.piece==='k'&&a.to===5));
});
test('black can capture an unprotected rook but not a protected one',()=>{
  assert(blackMoves({k:15,r:1,b:0}).includes(1));
  assert(!blackMoves({k:6,r:1,b:0}).includes(1));
  assert.equal(playBlack({k:15,r:1,b:0},1).r,-1);
});
test('checkmate differs from stalemate',()=>{
  const mate={k:9,r:3,b:0};
  assert(inCheck(mate));
  assert.equal(afterWhite(mate),'mate');
  assert.equal(afterWhite({k:1,r:4,b:3}),'stalemate');
});
test('a winning action updates Q; evaluation does not change the table',()=>{
  const rng=seeded(); const a=new Agent({rng});
  const baseline=a.evaluate(500).mate/500;
  a.train(10000);
  const count=a.q.size;
  const score=a.evaluate(500).mate/500;
  console.log({baseline,score,entries:count});
  assert.equal(a.q.size,count);
  assert(score>baseline+0.25);
  assert(score>=0.85);
});
test('sampled transitions always keep kings apart',()=>{
  const rng=seeded(42); let s={...START};
  for(let i=0;i<1000;i++){
    const legal=whiteMoves(s);
    const a=legal[Math.floor(rng()*legal.length)];
    const t=transition(s,a,rng);
    const w=playWhite(s,a);
    assert(!blackMoves(w).some(to=>to===w.k));
    assert.notEqual(t.next.k,t.next.b);
    s=t.terminal?{...START}:t.next;
  }
});
