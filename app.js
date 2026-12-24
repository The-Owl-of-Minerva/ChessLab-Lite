import {START,LIMIT,Agent,whiteMoves,playWhite,blackMoves,playBlack,afterWhite} from './engine.js';
const $=id=>document.getElementById(id);
const name=i=>String.fromCharCode(97+i%4)+(4-Math.floor(i/4));
let agent=new Agent(), s={...START}, turn='white', moves=0, over=false, history=[], training=false;
const messages={mate:'Checkmate — White wins!',stalemate:'Stalemate — draw.',capture:'Black captured the rook — draw.',timeout:'Move limit reached — draw.'};
function end(result){over=true;$('status').textContent=messages[result];}
function drawBoard(){
 const board=$('board'); board.replaceChildren();
 const legal=!over&&turn==='black'&&$('human').checked?blackMoves(s):[];
 for(let i=0;i<16;i++){
   const b=document.createElement('button');
   const p=i===s.k?'♔':i===s.r?'♖':i===s.b?'♚':'';
   b.className='sq '+((Math.floor(i/4)+i%4)%2?'dark':'light')+(i===s.k||i===s.r?' white':i===s.b?' black':'')+(legal.includes(i)?' legal':'');
   b.textContent=p;b.disabled=!legal.includes(i);
   b.setAttribute('aria-label',name(i)+(p?' '+p:'')+(legal.includes(i)?' legal move':''));
   const label=document.createElement('span');label.className='coord';label.textContent=name(i);b.append(label);
   b.onclick=()=>doBlack(i);board.append(b);
 }
 $('move').disabled=over||(turn==='black'&&$('human').checked);
 $('move').textContent=turn==='white'?'AI move':'Random Black move';
 const values=$('values');values.replaceChildren();
 if(!over&&turn==='white'){
   const ranked=whiteMoves(s).map(a=>({a,v:agent.value(s,a)})).sort((a,b)=>b.v-a.v).slice(0,5);
   for(const {a,v} of ranked){
     const li=document.createElement('li');const move=document.createElement('span');const val=document.createElement('strong');
     move.textContent=(a.piece==='k'?'K':'R')+name(s[a.piece])+' → '+name(a.to);val.textContent=v.toFixed(3);
     li.append(move,val);values.append(li);
   }
 }else{const li=document.createElement('li');li.textContent='Available on White’s turn.';values.append(li);}
}
function doBlack(to){
 if(over||turn!=='black'||!blackMoves(s).includes(to))return;
 s=playBlack(s,to);turn='white';
 if(s.r<0)end('capture');else if(moves>=LIMIT)end('timeout');else $('status').textContent='White to move — click AI move.';
 drawBoard();
}
$('move').onclick=()=>{
 if(over)return;
 if(turn==='black'){
   const legal=blackMoves(s);doBlack(legal[Math.floor(Math.random()*legal.length)]);return;
 }
 const a=agent.choose(s);if(!a){end('stalemate');drawBoard();return;}
 const from=name(s[a.piece]);s=playWhite(s,a);moves++;
 const result=afterWhite(s);
 if(result)end(result);
 else {turn='black';$('status').textContent='White: '+(a.piece==='k'?'K':'R')+' '+from+' → '+name(a.to)+'. Black to move.';}
 drawBoard();
};
$('human').onchange=drawBoard;
$('reset').onclick=()=>{s={...START};turn='white';moves=0;over=false;$('status').textContent='White to move — click AI move.';drawBoard();};
$('epsilon').oninput=()=>{$('epsilonValue').textContent=Number($('epsilon').value).toFixed(2);};
function chart(){
 const c=$('chart'),ctx=c.getContext('2d'),w=c.width,h=c.height,l=54,r=w-18,t=15,b=h-36;
 ctx.clearRect(0,0,w,h);ctx.font='13px system-ui';ctx.fillStyle='#64726a';ctx.strokeStyle='#e2e6de';
 for(const p of [0,.25,.5,.75,1]){
   const y=b-p*(b-t);ctx.beginPath();ctx.moveTo(l,y);ctx.lineTo(r,y);ctx.stroke();ctx.fillText(Math.round(p*100)+'%',8,y+4);
 }
 const max=Math.max(1,...history.map(x=>x.n));
 ctx.fillText('0',l,b+20);ctx.textAlign='right';ctx.fillText(String(max)+' episodes',r,b+20);ctx.textAlign='left';
 ctx.strokeStyle='#285d48';ctx.fillStyle='#285d48';ctx.lineWidth=3;ctx.beginPath();
 history.forEach((p,i)=>{const x=l+p.n/max*(r-l),y=b-p.rate*(b-t);i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
 history.forEach(p=>{ctx.beginPath();ctx.arc(l+p.n/max*(r-l),b-p.rate*(b-t),4,0,2*Math.PI);ctx.fill();});
}
function evaluate(){
 const result=agent.evaluate(200),rate=result.mate/200;
 history.push({n:agent.episodes,rate});
 $('episodes').textContent=agent.episodes.toLocaleString();$('entries').textContent=agent.q.size.toLocaleString();
 $('wins').textContent=Math.round(rate*100)+'%';
 chart();drawBoard();return result;
}
$('train').onclick=async()=>{
 if(training)return;training=true;$('train').disabled=true;$('clear').disabled=true;$('epsilon').disabled=true;
 const eps=Number($('epsilon').value);
 try{
   for(let i=0;i<20;i++){
     agent.train(250,eps);
     $('episodes').textContent=agent.episodes.toLocaleString();
     $('progress').textContent='Training: '+(i+1)*5+'%';
     await new Promise(resolve=>setTimeout(resolve,0));
   }
   const r=evaluate();
   $('progress').textContent='200 test games: '+r.mate+' checkmates, '+r.stalemate+' stalemates, '+r.capture+' rook captures, '+r.timeout+' timeouts.';
 }finally{training=false;$('train').disabled=false;$('clear').disabled=false;$('epsilon').disabled=false;}
};
$('clear').onclick=()=>{if(training)return;agent=new Agent();history=[];evaluate();$('progress').textContent='Model reset. Training has not started.';};
evaluate();
