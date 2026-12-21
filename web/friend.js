import { storeItem } from './library.js';
import { Chess } from './vendor/chess-1.0.0/chess.js';
import { createBoard } from './board-view.js';
import { invitation, createRoom, claim, connect } from './friend-link.js';

const $ = id => document.getElementById(id);
const other = c => c === 'w' ? 'b' : 'w';
const name = c => c === 'w' ? 'White' : 'Black';
const show = (id,yes) => { $(id).hidden = !yes; };
const text = (id,value) => { if ($(id).textContent !== value) $(id).textContent=value; };
const note = value => { text('notice',value); show('notice',!!value); };
const board = createBoard($('liveBoard'), {
  Chess, label:'Live chess game', onMove:(from,to,promotion)=>act('move',{uci:from+to+(promotion || '')}),
});
const rapidId=new URLSearchParams(location.search).get('rapid');
let rapid, opponent='Friend';
if (rapidId) {
  document.querySelector('.mode').textContent='Public rapid';
  $('another').href='rapid.html';
  text('another','Back to rapid →');
  document.querySelector('#confirm p').textContent='Resign this game? Your opponent wins.';
  document.querySelector('#incoming p').textContent='Your opponent offers a draw.';
}
let link, game, me='w', online=false, joined=false, ready=false, confirming=false;
let waiting=false, replay=0, record=new Chess(), moves=[], previousFlag=null;

function network(label,kind) {
  text('network',label);
  $('network').dataset.link = kind;
}
function title(heading,detail) {
  text('headline',heading);
  text('status',detail);
  document.title = heading+' · NAGS';
}
function seat(id,color) {
  const row = $(id);
  row.querySelector('img').src = 'pieces/'+color+'K.svg';
  row.querySelector('small').textContent = name(color);
  row.dataset.color = color;
}
function orient(color) {
  me = color;
  seat('topSeat',other(me));
  seat('bottomSeat',me);
  if (board.orientation() !== me) board.setOrientation(me);
}
function showSetup(ticket) {
  document.body.className='lobby';
  $('table').classList.add('idle');
  show('setup',true);
  orient(ticket ? 'b':'w');
  if (ticket) {
    title('Join your friend','You play Black. The clocks start when both players are connected.');
    text('launch','Join game →');
  }
  $('launch').onclick = async () => {
    $('launch').disabled = true;
    note('');
    try {
      if (ticket) claim(ticket);
      else ticket = await createRoom();
      start(ticket);
    } catch (e) {
      note(e.name === 'SecurityError' || e.name === 'QuotaExceededError' ?
        'Allow browser storage so you can return to your seat.' : e.message+' Try again.');
      $('launch').disabled = false;
    }
  };
}
function unavailable(message) {
  ready=false;
  board.setMovable(null);
  document.body.className='lobby';
  for (const id of ['setup','invite','live','finished','objective','history']) show(id,false);
  show('another',true);
  title('Room unavailable',message);
  network('Closed','offline');
}
function start(ticket) {
  show('setup',false);
  $('address').value = location.href;
  network('Connecting','');
  title('Connecting…','Checking your seat.');
  link = connect(ticket,{
    state,
    offline() {
      ready=false;
      network('Reconnecting…','offline');
      board.setMovable(null);
      if (game) controls();
      else title('Reconnecting…','Your seat is saved. Retrying automatically.');
    },
    fatal:unavailable,error:note,
  });
}
function act(type,extra={}) {
  if (!ready || waiting) return;
  note('');
  waiting = link.send({type,round:game.round,ply:game.moves.length,...extra});
  board.setMovable(null);
  if (!waiting) note('Reconnecting. Check the position before trying again.');
  controls();
}

function state(snapshot) {
  ready=true;
  waiting=false;
  online=snapshot.online;
  joined=snapshot.joined;
  const g=snapshot.game;
  rapid=snapshot.rapid;
  if (rapid) {
    opponent=rapid[other(snapshot.you)];
    document.querySelector('#topSeat b').textContent=opponent;
    text('stakes',rapid.rated?'Ranked':'Unrated');
    show('report',!!g.result || g.since!==null);
    text('saveNote', rapid.posted?'Saved to your game library.':'Saving this result…');
  }
  const roundChanged=game?.round!==g.round;
  const changed=roundChanged || game.moves.length!==g.moves.length || (!!game.result !== !!g.result);
  const animate=!roundChanged && !g.result && g.moves.length===game.moves.length+1;
  if (game?.since===null && g.since!==null) note('');
  game=g;
  if (roundChanged) {
    orient(snapshot.you);
    $('contract').checked=false;
    confirming=false;
    record=new Chess();
    moves=[];
    previousFlag=null;
    note('');
  }
  if (changed) {
    for (const uci of g.moves.slice(moves.length)) {
      moves.push(record.move({from:uci.slice(0,2),to:uci.slice(2,4),promotion:uci[4]}));
    }
    replay=moves.length;
    if (animate) board.playMove(g.moves.at(-1));
    else board.setPosition(g.fen,moves.at(-1));
    if (g.result) confirming=false;
    if (g.result && !rapid) {
      const saved=storeItem({id:location.hash.slice(1,33)+"-"+g.round,mode:g.contract?"Clean Sheet":"Private rapid",
        finished_at:Math.floor(g.result.at/1000),moves:g.moves,color:me,opponent:"Friend",
        result:!g.result.winner?"draw":g.result.winner===me?"win":"loss"});
      if (saved) text("saveNote","Saved to your library on this browser.");
    }
    scoresheet();
  }
  const lobby=!g.result && g.since===null;
  document.body.className=lobby?'lobby':g.result?'complete':'playing';
  $('table').classList.toggle('idle',lobby);
  network(online?(rapid?'Online':'Friend online'):joined?(rapid?'Offline':'Friend offline'):'Connected',online || !joined?'online':'offline');
  text('round','Game '+g.round);
  show('invite',!joined);
  show('live',!lobby && !g.result);
  show('finished',g.result);
  show('history',moves.length>0);
  show('objective',g.contract);
  show('another',g.result);
  if (lobby && rapid) title('Match found','Waiting for '+opponent+'. Both players have one minute to connect.');
  else if (lobby) title(joined?'Waiting for your friend':'Invite a friend',joined ?
    'Both clocks are paused until your friend connects.' : 'Send this link to your friend. You play White.');
  else if (g.result) {
    const result = g.result.winner;
    title(!result?'Draw':result===me?'You won':rapid?opponent+' won':'Your friend won',g.result.reason+' · '+score());
    if (g.contract) text('verdict',g.result.contractWinner ?
      (g.result.contractWinner===me?'You completed':'Your friend completed')+' the Contract.' : 'Contract not completed by either player.');
  } else {
    const turn = g.turn===me;
    title(turn?'Your move':opponent+'’s move',(record.inCheck()?'Check. ':'')+
      (online?'You play '+name(me)+'.':(rapid?'Opponent':'Your friend')+' disconnected. The clock is still running.'));
    if (g.contract) text('verdict',g.queenLost[me]?'You lost a queen. You can still win the game.':'Your queen is safe.');
  }
  tick();
  controls();
}
function controls() {
  const g=game;
  const incoming=g.draw===other(me);
  show('regular',!confirming && !incoming);
  show('incoming',!confirming && incoming);
  show('confirm',confirming);
  const proposal=g.rematch;
  show('propose',!rapid && !proposal);
  show('response',proposal);
  if (proposal) {
    const mine=proposal.from===me;
    text('terms',(mine?'You offered':'Your friend offers')+' a rematch. Swap colours'+
      (proposal.contract?' and play Clean Sheet. Win without losing a queen.':'. No Contract.'));
    show('accept',!mine);
    text('cancel',mine?'Withdraw offer':'Decline');
  }
  for (const btn of document.querySelectorAll('#live button,#propose button,#response button')) btn.disabled=!ready || waiting;
  $('offer').disabled ||= !!g.draw;
  text('offer',g.draw===me?'Draw offered':'Offer draw');
  board.setMovable(ready && !waiting && !confirming && !g.result && g.since!==null && g.turn===me ? me:null);
}
function tick() {
  if (!game) return;
  const now=link.now();
  for (const id of ['topSeat','bottomSeat']) {
    const row=$(id), color=row.dataset.color;
    const active=game.since!==null && game.turn===color;
    const remaining=Math.max(0,game.clocks[color] - (active ? Math.max(0,now-game.since) : 0));
    const seconds=Math.ceil(remaining/1000);
    const value=Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
    const time=row.querySelector('time');
    row.classList.toggle('active',active);
    time.classList.toggle('low',remaining<=30000);
    if (time.textContent!==value) time.textContent=value;
    if (active && !remaining && ready && previousFlag!==game.since) {
      previousFlag=game.since;
      link.send({type:'sync'}); // Only the server may declare a timeout.
    }
  }
}
setInterval(tick,100);
$('offer').onclick=()=>act('offer');
$('agree').onclick=()=>act('agree',{offer:game.serial});
$('decline').onclick=()=>act('decline',{offer:game.serial});
$('resign').onclick=()=>{ confirming=true; controls(); $('keep').focus(); };
$('keep').onclick=()=>{ confirming=false; controls(); };
$('confirmResign').onclick=()=>act('resign');
$('rematch').onclick=()=>act('rematch',{contract:$('contract').checked});
$('accept').onclick=()=>act('accept',{offer:game.rematch.id,contract:game.rematch.contract});
$('cancel').onclick=()=>act('cancel',{offer:game.rematch.id});

function score() { return game.result.winner==='w'?'1-0':game.result.winner==='b'?'0-1':'1/2-1/2'; }
function scoresheet() {
  const list=$('scoresheet');
  list.replaceChildren();
  text('scoreLabel',game.result?'Replay':'Moves');
  show('replay',game.result);
  moves.forEach((m,i)=>{
    if (i%2===0) {
      const index=document.createElement('small');
      index.textContent=(i/2+1)+'.';
      list.append(index);
    }
    const tag=document.createElement(game.result?'button':'span');
    tag.textContent=m.san;
    if (game.result) tag.onclick=()=>seek(i+1);
    list.append(tag);
  });
  progress();
  list.scrollTop=list.scrollHeight;
}
function progress() {
  text('ply',replay+' / '+moves.length);
  $('first').disabled=$('prev').disabled=!replay;
  $('last').disabled=$('next').disabled=replay===moves.length;
  $('scoresheet').querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-current',String(i+1===replay)));
}
function seek(index) {
  if (!game.result || index<0 || index>moves.length) return;
  replay=index;
  board.setPosition(index?moves[index-1].after:moves[0].before,moves[index-1]);
  progress();
}
$('first').onclick=()=>seek(0);
$('prev').onclick=()=>seek(replay-1);
$('next').onclick=()=>seek(replay+1);
$('last').onclick=()=>seek(moves.length);
$('pgn').onclick=()=>{
  const date = new Date(game.result.at).toISOString().slice(0,10).replaceAll('-','.');
  record.header('Event',rapid?'NAGS Public Rapid':'NAGS Private Rapid','Site','NAGS','Date',date,'Round',String(game.round),
    'White',rapid?.w || (me==='w'?'You':'Friend'),'Black',rapid?.b || (me==='b'?'You':'Friend'),'Result',score(),'TimeControl','600');
  const a=document.createElement('a');
  a.download='nags-friend-'+date+'-'+game.round+'.pgn';
  a.href=URL.createObjectURL(new Blob([record.pgn()],{type:'application/x-chess-pgn'}));
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
};
async function clipboard(value,success) {
  try { await navigator.clipboard.writeText(value); note(success); }
  catch { prompt('Copy this text',value); }
}
$('copy').onclick=()=>clipboard($('address').value,'Invitation copied.');
$('address').onclick=()=> $('address').select();
show('share',!!navigator.share);
$('share').onclick=async ()=>{
  try { await navigator.share({title:'NAGS',text:'Play a 10-minute game with me on NAGS.',url:$('address').value}); }
  catch (e) { if (e.name!=='AbortError') $('copy').click(); }
};
$('shareResult').onclick=()=>clipboard('NAGS · 10 + 0 · '+$('headline').textContent+' · '+score()+
  ' · '+game.result.reason+(game.contract?' · Clean Sheet: '+$('verdict').textContent:''),'Result copied.');
$('skip').onclick=event=>{ event.preventDefault(); $('controls').focus(); };
// Following another invitation can be a fragment-only navigation.
addEventListener('hashchange',()=>location.reload());

$('submitReport').onclick=async ()=>{
  $('submitReport').disabled=true;
  try {
    const {request}=await import('./platform.js');
    await request('rapid',{action:'report',id:rapidId,category:$('reason').value});
    text('reportStatus','Reported and blocked. You won’t be paired again.');
  } catch (error) { text('reportStatus',error.message); $('submitReport').disabled=false; }
};

try {
  if (rapidId) {
    const player=JSON.parse(localStorage.getItem('nags.player'));
    if (!player?.member || !/^[a-f0-9]{32}$/.test(rapidId)) unavailable('Sign in and return through the rapid queue.');
    else start({room:rapidId,key:player.key,rapid:true});
    addEventListener('storage',e=>{ if (e.key==='nags.player') location.reload(); });
  } else {
    const ticket=invitation();
    if (ticket?.key) start(ticket);
    else if (ticket || !location.hash || location.hash==='#new') {
      showSetup(ticket);
      if (location.hash==='#new') $('launch').click();
    } else unavailable('This link is incomplete. Ask your friend for the full invitation.');
  }
} catch { unavailable('Allow browser storage so your seat survives a refresh.'); }
