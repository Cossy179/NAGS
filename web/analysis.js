import { Chess, DEFAULT_POSITION, validateFen } from './vendor/chess-1.0.0/chess.js';
import { createBoard } from './board-view.js';
import { viewer, request, randomId } from './platform.js';
import { labEngine } from './lab-engine.js';
import { items, storeItem, removeItem } from './library.js';

const $ = id => document.getElementById(id);
const text = (id,value) => { $(id).textContent=value; };
const say = message => text('feedback',message);
const stamp = () => Math.floor(Date.now()/1000);
const player = viewer();
const sideName = color => color==='w'?'White':'Black';
const uci = move => ({from:move.slice(0,2),to:move.slice(2,4),promotion:move[4]});
const board = createBoard($('board'),{Chess,label:'Analysis board',onMove:play});
let line=[], initial=DEFAULT_POSITION, ply=0, position=new Chess(), headers={}, source;
let engine, puzzle, returnTo, busy=false, generation=0;

function checked(fen) {
  const validation=validateFen(fen);
  if (!validation.ok) throw new Error(validation.error);
  const game=new Chess(fen);
  const pieces=game.board().flat().filter(Boolean);
  const previousKing=pieces.find(p=>p.type==='k' && p.color!==game.turn());
  if (game.isAttacked(previousKing.square,game.turn())) throw new Error('The side that just moved is in check.');
  for (const color of ['w','b']) {
    const army=pieces.filter(p=>p.color===color);
    if (army.length>16 || army.filter(p=>p.type==='p').length>8) throw new Error('Too many pieces for one side.');
  }
  const [,turn,rights,ep]=fen.split(/\s+/);
  for (const right of rights.replace('-','')) {
    const white=right===right.toUpperCase(), color=white?'w':'b', rank=white?'1':'8';
    const king=game.get('e'+rank), rook=game.get((right.toLowerCase()==='k'?'h':'a')+rank);
    if (king?.type!=='k' || king.color!==color || rook?.type!=='r' || rook.color!==color)
      throw new Error('Castling rights do not match this board.');
  }
  if (ep!=='-') {
    const pawn=game.get(ep[0]+(turn==='w'?'5':'4'));
    if (pawn?.type!=='p' || pawn.color===turn || game.get(ep)) throw new Error('Invalid en passant target.');
  }
  return game;
}
function stop() {
  generation++;
  engine?.stop();
  engine=null;
  busy=false;
}
function load(game,label,index=0) {
  const history=game.history({verbose:true});
  const start=history[0]?.before || game.fen();
  checked(start);
  stop();
  line=history;
  initial=start;
  headers={...game.getHeaders()};
  source=label;
  puzzle=returnTo=null;
  board.setOrientation(initial.split(' ')[1]);
  seek(index);
}
function seek(index) {
  stop();
  ply=Math.max(0,Math.min(line.length,index));
  position=new Chess(ply?line[ply-1].after:initial);
  board.setPosition(position.fen(),line[ply-1]);
  board.setHint([]);
  say('');
  render();
}
function render() {
  const end=position.isGameOver();
  const side=sideName(position.turn());
  $('side').dataset.turn=position.turn();
  text('side',position.isCheckmate()?'Checkmate':end?'Draw':side+' to move'+(position.inCheck()?' · Check':''));
  text('source',source);
  $('fen').value=position.fen();
  board.setMovable(end?null:position.turn());
  text('ply',ply+' / '+line.length);
  $('prev').disabled=$('start').disabled=!ply || !!puzzle;
  $('next').disabled=$('last').disabled=ply===line.length || !!puzzle;
  for (const id of ['actions','importer','line','analyse','puzzle']) $(id).hidden=!!puzzle;
  $('exit').hidden=$('reveal').hidden=!puzzle;
  $('analyse').disabled=$('puzzle').disabled=end || busy;
  text('engineLabel',puzzle?'Practice / Your positions':'Engine / NAGS');
  text('evaluation',puzzle?'Find the move NAGS chose for '+side+'.':end?'Game over. Step back to analyse.':'Select Analyse for a score and best move.');
  const list=$('line');
  list.replaceChildren();
  if (puzzle) return;
  line.forEach((m,i)=>{
    const b=document.createElement('button');
    const number=m.before.split(' ')[5];
    b.textContent=(m.color==='w'?number+'. ':i===0?number+'… ':'')+m.san;
    b.setAttribute('aria-current',String(i+1===ply));
    b.onclick=()=>seek(i+1);
    list.append(b);
  });
  const current=list.children[ply-1];
  if (current) list.scrollTop=current.offsetTop-list.firstChild.offsetTop;
  else list.scrollTop=0;
}
function play(from,to,promotion) {
  const move=position.move({from,to,promotion});
  if (puzzle) {
    if (move.lan!==puzzle.answer && !position.isCheckmate()) {
      position.undo();
      board.setPosition(position.fen());
      text('evaluation','That’s a different line. Try another move.');
      return;
    }
    board.setPosition(position.fen(),move);
    board.setMovable(null);
    text('side','Solved');
    text('evaluation','Solved · '+move.san);
    $('reveal').hidden=true;
    storeItem({...puzzle,solved:true});
    refresh();
    return;
  }
  if (line[ply]?.lan===move.lan) return seek(ply+1);
  line.splice(ply,line.length,move);
  headers.Result=position.isCheckmate()?(move.color==='w'?'1-0':'0-1'):position.isDraw()?'1/2-1/2':'*';
  seek(ply+1);
}

function record() {
  const game=new Chess(initial);
  const tags={Event:'NAGS Analysis',Site:'NAGS',Date:new Date().toISOString().slice(0,10).replaceAll('-','.'),
    Round:'-',White:'White',Black:'Black',Result:'*',...headers};
  for (const [key,value] of Object.entries(tags)) game.setHeader(key,String(value));
  for (const m of line) game.move(uci(m.lan));
  return game;
}
function saveGame(game) {
  const tags=game.getHeaders();
  const row={id:randomId(),finished_at:stamp(),pgn:game.pgn(),mode:'Study',
    opponent:(tags.White || 'White')+' vs '+(tags.Black || 'Black'),result:tags.Result || '*'};
  if (!storeItem(row)) throw new Error('Browser storage is full or unavailable. Export PGN to keep this game.');
  say('Saved to your library.');
  refresh();
}
function imported(input) {
  if (input.length>250000 || !input.trim()) throw new Error('Choose a single PGN game up to 250 KB.');
  if ((input.match(/^\[Event\s/gm)||[]).length>1) throw new Error('Import one game at a time.');
  const game=new Chess();
  game.loadPgn(input.trim());
  const tags=game.getHeaders();
  if (!game.history().length && !tags.FEN) throw new Error('No moves in this PGN.');
  load(game,(tags.White || 'White')+' vs '+(tags.Black || 'Black'));
  saveGame(game);
  $('importer').open=false;
  focusBoard();
}
function focusBoard() { $('position').scrollIntoView({block:'start'}); }
$('loadFen').onclick=()=>{
  try {
    load(checked($('fen').value.trim()),'Custom position');
    $('importer').open=false;
    focusBoard();
  } catch (e) { say(e.message); }
};
$('copyFen').onclick=async()=>{
  try { await navigator.clipboard.writeText(position.fen()); say('FEN copied.'); }
  catch { $('fen').value=position.fen(); $('fen').select(); }
};
$('file').onchange=async()=>{
  try {
    const file=$('file').files[0];
    if (!file) return;
    if (file.size>250000) throw new Error('Choose a PGN up to 250 KB.');
    $('pgn').value=await file.text();
    imported($('pgn').value);
  } catch (e) { say(e.message); }
  finally { $('file').value=''; }
};
$('loadPgn').onclick=()=>{try { imported($('pgn').value); } catch (e) { say(e.message); }};
$('save').onclick=()=>{try { saveGame(record()); } catch(e) { say(e.message); }};
$('download').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([record().pgn()],{type:'application/x-chess-pgn'}));
  a.download='nags-analysis.pgn';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),10000);
};
$('reset').onclick=()=>load(new Chess(),'Play either side or load a position.');
$('flip').onclick=()=>board.setOrientation(board.orientation()==='w'?'b':'w');
$('start').onclick=()=>seek(0);
$('prev').onclick=()=>seek(ply-1);
$('next').onclick=()=>seek(ply+1);
$('last').onclick=()=>seek(line.length);

async function analyse(practice) {
  if (busy || puzzle || position.isGameOver()) return;
  const version=++generation;
  busy=true;
  $('analyse').disabled=$('puzzle').disabled=true;
  text('evaluation','NAGS is searching…');
  try {
    checked(position.fen());
    if (player?.member) {
      // The engine runs in this browser. If the service can't say whether a
      // public game is in progress (offline or down), analyse anyway, as for a guest.
      const info=await request('rapid').catch(()=>null);
      if (version!==generation) return;
      if (info?.match) throw new Error('Finish your public game before using the engine.');
    }
    engine=labEngine();
    const result=await engine.analyse(position);
    if (version!==generation) return;
    const best=position.moves({verbose:true}).find(m=>m.lan===result.move);
    if (!best) throw new Error('No legal suggestion.');
    if (practice) {
      const row={id:randomId(),finished_at:stamp(),mode:'Puzzle',opponent:source,fen:position.fen(),answer:best.lan};
      const saved=storeItem(row);
      train(row);
      say(saved?'Puzzle saved.':'Practice only. Browser storage is unavailable.');
      refresh();
    } else {
      const score=result.eval?.mate!=null?'Mate '+result.eval.mate:
        result.eval?.cp!=null?(result.eval.cp>=0?'+':'')+(result.eval.cp/100).toFixed(2):'—';
      text('evaluation',best.san+'  ·  '+score+' for White');
      board.setHint([best.from,best.to]);
    }
  } catch (e) {
    if (version===generation) text('evaluation','Analysis unavailable. '+e.message);
  } finally {
    if (version===generation) {
      stop();
      $('analyse').disabled=$('puzzle').disabled=false;
    }
  }
}
function train(row) {
  const prior=returnTo || {game:record(),source,ply};
  load(checked(row.fen),row.opponent);
  returnTo=prior;
  puzzle=row;
  render();
  focusBoard();
}
$('analyse').onclick=()=>analyse(false);
$('puzzle').onclick=()=>analyse(true);
$('reveal').onclick=()=>{
  const best=position.moves({verbose:true}).find(m=>m.lan===puzzle.answer);
  board.setHint([best.from,best.to]);
  text('evaluation','NAGS chose '+best.san+'.');
};
$('exit').onclick=()=>load(returnTo.game,returnTo.source,returnTo.ply);

let remote=[], page=0, more=false, refreshId=0, timer;
function openItem(row) {
  try {
    if (row.answer) return train(row);
    const game=new Chess();
    if (row.pgn) game.loadPgn(row.pgn);
    else {
      for (const m of Array.isArray(row.moves)?row.moves:(row.moves || '').split(' ').filter(Boolean)) game.move(uci(m));
      const win=(row.result==='win')===(row.color==='w');
      game.header('Event','NAGS '+row.mode,'White',row.color==='w'?'You':row.opponent,
        'Black',row.color==='b'?'You':row.opponent,'Result',row.result==='draw'?'1/2-1/2':win?'1-0':'0-1',
        'Date',new Date(row.finished_at*1000).toISOString().slice(0,10).replaceAll('-','.'));
    }
    load(game,row.opponent+' · '+row.mode);
    if (row.color) board.setOrientation(row.color);
    focusBoard();
  } catch (e) { text('libraryStatus','Could not open game. '+e.message); }
}
function display() {
  const q=$('search').value.trim().toLowerCase();
  const type=$('type').value;
  const list=$('results');
  list.replaceChildren();
  const local=items().filter(row=>{
    const date=new Date(row.finished_at*1000).toISOString().slice(0,10);
    const key=[row.mode,row.opponent,row.result,date,row.pgn,row.moves?.join(' ')].join(' ').toLowerCase();
    return key.includes(q);
  }).map(row=>({...row,local:true}));
  const rows=[...local,...remote].sort((a,b)=>b.finished_at-a.finished_at);
  for (const row of rows) {
    if (type!=='all' && !!row.answer!==(type==='puzzles')) continue;
    const entry=document.createElement('div');
    entry.className='entry';
    const open=document.createElement('button'), meta=document.createElement('small');
    open.textContent=row.opponent;
    meta.textContent=[new Date(row.finished_at*1000).toISOString().slice(0,10),row.mode,
      row.answer?(row.solved?'Solved':'Practise'):row.result].join(' · ');
    open.append(meta);
    open.onclick=()=>openItem(row);
    entry.append(open);
    if (row.local) {
      const remove=document.createElement('button');
      remove.textContent='×';
      remove.setAttribute('aria-label','Remove '+row.opponent);
      remove.onclick=()=>{ if (confirm('Delete this local item?')) { removeItem(row.id); display(); } };
      entry.append(remove);
    }
    list.append(entry);
  }
  text('libraryStatus',list.children.length?'':'No matching items yet.');
  $('more').hidden=!more;
}
async function refresh(append=false) {
  const version=++refreshId;
  if (!append) { page=0; remote=[]; more=false; }
  display();
  if (!player?.member || $('type').value==='puzzles') return;
  $('more').disabled=true;
  try {
    const result=await request('library?page='+page+'&q='+encodeURIComponent($('search').value.trim()));
    if (version!==refreshId) return;
    remote.push(...result.games);
    page++;
    more=result.more;
    display();
  } catch (e) {
    if (version===refreshId) text('libraryStatus','Account games unavailable. '+e.message);
  } finally { if (version===refreshId) $('more').disabled=false; }
}
$('more').onclick=()=>refresh(true);
$('search').oninput=()=>{ ++refreshId; clearTimeout(timer); timer=setTimeout(()=>refresh(),220); };
$('type').onchange=()=>refresh();
text('privacy',player?.member?'Account games appear alongside private games, studies and puzzles saved in this browser.':'Guest games, studies and practice puzzles stay in this browser.');
$('reset').click();
refresh();
