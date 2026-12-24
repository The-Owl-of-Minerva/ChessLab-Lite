// Four-by-four chess endgame: White K+R learns to mate Black K.
// No dependencies. All legal moves are calculated, not hard-coded.
export const SIZE = 4;
export const START = { k: 15, r: 13, b: 0 };
export const LIMIT = 30; // white decisions per episode
export const key = s => s.k + ',' + s.r + ',' + s.b;
const row = i => Math.floor(i / SIZE);
const col = i => i % SIZE;
const adjacent = (a,b) => Math.max(Math.abs(row(a)-row(b)),Math.abs(col(a)-col(b))) <= 1;
const inside = (r,c) => r>=0 && r<SIZE && c>=0 && c<SIZE;
const dirs = [[1,0],[-1,0],[0,1],[0,-1]];
const random = (a,rng) => a[Math.floor(rng()*a.length)];

function neighbors(i) {
  const out=[];
  for(let dr=-1;dr<=1;dr++) for(let dc=-1;dc<=1;dc++) {
    if(!dr && !dc) continue;
    const r=row(i)+dr,c=col(i)+dc;
    if(inside(r,c)) out.push(r*SIZE+c);
  }
  return out;
}

function rookAttacks(r,k,t) {
  if(r<0 || r===t) return false;
  if(row(r)===row(t)) return !(row(k)===row(r) && (col(k)-col(r))*(col(k)-col(t))<0);
  if(col(r)===col(t)) return !(col(k)===col(r) && (row(k)-row(r))*(row(k)-row(t))<0);
  return false;
}

export const inCheck = s => rookAttacks(s.r,s.k,s.b);

export function whiteMoves(s) {
  if(s.r<0) return [];
  const moves=[];
  for(const to of neighbors(s.k))
    if(to!==s.r && !adjacent(to,s.b)) moves.push({piece:'k',to});
  for(const [dr,dc] of dirs) {
    let r=row(s.r)+dr,c=col(s.r)+dc;
    while(inside(r,c)) {
      const to=r*SIZE+c;
      if(to===s.k || to===s.b) break;
      moves.push({piece:'r',to});
      r+=dr;c+=dc;
    }
  }
  return moves;
}
export const playWhite = (s,a) => ({...s,[a.piece]:a.to});

export function blackMoves(s) {
  return neighbors(s.b).filter(to => {
    if(adjacent(to,s.k)) return false;
    if(to===s.r) return true; // undefended rook can be captured
    return !rookAttacks(s.r,s.k,to);
  });
}
export const playBlack = (s,to) => ({...s,b:to,r:to===s.r?-1:s.r});

export function afterWhite(s) {
  if(blackMoves(s).length) return null;
  return inCheck(s)?'mate':'stalemate';
}
export function transition(s,a,rng=Math.random) {
  const w=playWhite(s,a), terminal=afterWhite(w);
  if(terminal) return {next:w,reward:terminal==='mate'?1:0,terminal};
  const next=playBlack(w,random(blackMoves(w),rng));
  return {next,reward:0,terminal:next.r<0?'capture':null};
}
export const actionKey = a => a.piece+a.to;

export class Agent {
  constructor({alpha=0.2,gamma=0.95,rng=Math.random}={}) {
    this.alpha=alpha; this.gamma=gamma;this.rng=rng;this.q=new Map();this.episodes=0;
  }
  value(s,a) {return this.q.get(key(s)+'|'+actionKey(a))??0;}
  choose(s,epsilon=0) {
    const actions=whiteMoves(s);
    if(!actions.length) return null;
    if(this.rng()<epsilon) return random(actions,this.rng);
    const best=Math.max(...actions.map(a=>this.value(s,a)));
    return random(actions.filter(a=>this.value(s,a)===best),this.rng);
  }
  episode({train=true,epsilon=0.1}={}) {
    let s={...START};
    for(let step=0;step<LIMIT;step++) {
      const a=this.choose(s,train?epsilon:0);
      if(!a) return 'stalemate';
      const {next,reward,terminal}=transition(s,a,this.rng);
      if(train) {
        const old=this.value(s,a);
        // Time limit is a rollout truncation, not an environmental terminal.
        const nextActions=terminal?[]:whiteMoves(next);
        const future=nextActions.length?Math.max(...nextActions.map(a=>this.value(next,a))):0;
        this.q.set(key(s)+'|'+actionKey(a),old+this.alpha*(reward+this.gamma*future-old));
      }
      if(terminal) return terminal;
      s=next;
    }
    return 'timeout';
  }
  train(n,epsilon=0.2) {
    let wins=0;
    for(let i=0;i<n;i++) {
      if(this.episode({train:true,epsilon})==='mate') wins++;
      this.episodes++;
    }
    return wins/n;
  }
  evaluate(n=200) {
    const result={mate:0,stalemate:0,capture:0,timeout:0};
    for(let i=0;i<n;i++) result[this.episode({train:false})]++;
    return result;
  }
}
