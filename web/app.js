// NAGS play page. The engine (nags.wasm) runs in engine-worker.js and speaks
// UCI; chess.js keeps the game record and move legality on this side.
import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.0.0/dist/esm/chess.js';
import * as lb from './leaderboard.js';

const $ = (id) => document.getElementById(id);
const FILES = 'abcdefgh';
const PIECE_NAMES = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const VALUE = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const pieceImg = (c, t) => `pieces/${c}${t.toUpperCase()}.svg`;

const store = {
  get(k, d) { try { return localStorage.getItem('nags.' + k) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('nags.' + k, v); } catch { /* private mode */ } },
};

// ---------------------------------------------------------------- state
const game = new Chess();
let human = 'w';
let flipped = false;
let selected = null;
let ready = false;
let engineFailed = false;
let moveMs = +store.get('ms', 500);   // the chosen strength (applies from the next game)
let gameMs = moveMs;                  // the strength of the game in progress
let gameRated = false;                // this game counts on the leaderboard
let gameId = 0;                       // invalidates callbacks from a previous board
let resigned = false;
let soundOn = store.get('sound', '1') === '1';
let evalHistory = []; // { ply, cp } from White's point of view
let lastEval = null;  // { cp } or { mate }
let pending = [];     // searches sent to the engine, oldest first: { kind, fen, stale }
let drag = null;
let reviewing = false;

const engineColor = () => (human === 'w' ? 'b' : 'w');
const activeMoveSearch = () => pending.some((p) => !p.stale && p.kind === 'move');
const levelName = (ms) => document.querySelector(`#levels button[data-ms="${ms}"]`)?.dataset.name ?? 'Club';
const levelKey = (ms) => levelName(ms).toLowerCase();
const gameOver = () => resigned || game.isGameOver();
const ratedUnderway = () => gameRated && lb.ratedInProgress();
const uciMoves = () => game.history({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''));
// A rated game is registered with the server once play starts, so opening the
// page or pressing New game without moving never costs a loss.
function beginRated() {
  if (!gameRated) return;
  const id = gameId;
  lb.startRated(levelKey(gameMs), human, (error) => {
    if (id !== gameId) return;
    gameRated = false;
    lb.toast(`Couldn't start a rated game: ${error.message}. This game is now casual.`);
    refresh();
  });
}

// ---------------------------------------------------------------- engine
let engine;
let startupTimer;
const send = (cmd) => { if (engine && !engineFailed) engine.postMessage(cmd); };

function engineUnavailable() {
  if (engineFailed) return;
  engineFailed = true;
  ready = false;
  clearTimeout(startupTimer);
  engine?.terminate();
  pending = [];
  $('loader').classList.add('gone');
  $('enginePill').classList.remove('ready');
  $('enginePillText').textContent = 'Engine unavailable';
  clearArrows();
  refresh();
}

function bootEngine() {
  try {
    engine = new Worker('engine-worker.js');
    engine.onmessage = ({ data }) => {
      if (engineFailed) return;
      if (data?.type === 'engine-error') engineUnavailable();
      else if (typeof data === 'string') onEngineLine(data);
    };
    engine.onerror = engine.onmessageerror = engineUnavailable;
    startupTimer = setTimeout(engineUnavailable, 45000);
    send('uci');
    send('setoption name Hash value 64');
    send('isready');
  } catch {
    engineUnavailable();
  }
}

function startSearch(kind, ms) {
  pending.push({ kind, fen: game.fen(), stale: false });
  const moves = uciMoves().join(' ');
  send(`position startpos${moves ? ' moves ' + moves : ''}`);
  send(`go movetime ${ms}`);
}

function abandonSearches() {
  pending.forEach((p) => (p.stale = true));
  clearArrows();
}

function onEngineLine(line) {
  if (line === 'readyok' && !ready) {
    clearTimeout(startupTimer);
    ready = true;
    $('loader').classList.add('gone');
    $('enginePill').classList.add('ready');
    $('enginePillText').textContent = 'Engine ready';
    refresh();
    maybeEngineMove();
    return;
  }
  const head = pending[0];
  if (line.startsWith('info depth') && head && !head.stale) {
    const m = line.match(/depth (\d+).*?score (cp|mate) (-?\d+).*?nodes (\d+).*?nps (\d+).*? pv (.*)$/);
    if (m) onInfo(head, +m[1], m[2], +m[3], +m[4], +m[5], m[6].split(' '));
  } else if (line.startsWith('bestmove')) {
    const search = pending.shift();
    const uci = line.split(' ')[1];
    if (!search || search.stale || !uci || uci === '(none)') {
      refresh();
      maybeEngineMove();
      return;
    }
    if (search.kind === 'hint') {
      drawArrow(uci.slice(0, 2), uci.slice(2, 4), 'hint');
      select(uci.slice(0, 2));
      refresh();
    } else {
      clearArrows();
      if (lastEval) evalHistory.push({ ply: game.history().length + 1, cp: evalToCp(lastEval) });
      const move = game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
      afterMove(move, false);
    }
  }
}

function onInfo(search, depth, kind, score, nodes, nps, pv) {
  // Scores are for the side to move in the searched position.
  const stm = search.fen.split(' ')[1];
  const sign = stm === 'w' ? 1 : -1;
  if (search.kind === 'move') {
    lastEval = kind === 'mate' ? { mate: score * sign } : { cp: score * sign };
    showEval(lastEval);
    if (pv[0]) drawArrow(pv[0].slice(0, 2), pv[0].slice(2, 4), 'engine');
  }
  $('anDepth').textContent = depth;
  $('anNodes').textContent = fmtNum(nodes);
  $('nps').textContent = `${fmtNum(nps)} n/s`;
  const pvBox = $('pv');
  const san = pvToSan(search.fen, pv.slice(0, 10));
  const stmNo = +search.fen.split(' ')[5];
  let html = '', n = stmNo, white = stm === 'w';
  san.forEach((s, i) => {
    const prefix = white ? `${n}.` : i === 0 ? `${n}…` : '';
    html += `<span>${prefix}${s}</span>`;
    if (!white) n++;
    white = !white;
  });
  pvBox.innerHTML = html;
}

function pvToSan(fen, pv) {
  const c = new Chess(fen);
  const out = [];
  for (const u of pv) {
    try { out.push(c.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }).san); } catch { break; }
  }
  return out;
}

const fmtNum = (n) => (n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e3 ? (n / 1e3).toFixed(0) + 'k' : String(n));
const evalToCp = (e) => ('mate' in e ? Math.sign(e.mate) * 2000 : e.cp);
const evalFrac = (e) => ('mate' in e ? (e.mate > 0 ? 1 : 0) : 1 / (1 + Math.exp(-e.cp / 280)));

function showEval(e) {
  const txt = 'mate' in e ? `M${Math.abs(e.mate)}` : (Math.abs(e.cp) / 100).toFixed(1);
  const sc = $('anScore');
  sc.textContent = 'mate' in e ? `${e.mate > 0 ? '+' : '−'}M${Math.abs(e.mate)}` : `${e.cp >= 0 ? '+' : '−'}${(Math.abs(e.cp) / 100).toFixed(2)}`;
  sc.className = 'an-score ' + (evalToCp(e) >= 0 ? 'pos' : 'neg');
  const frac = evalFrac(e);
  $('evalfill').style.height = `${frac * 100}%`;
  const et = $('evaltxt');
  et.textContent = txt;
  // The number sits on the side that is ahead.
  const whiteAhead = frac >= 0.5;
  et.classList.toggle('top', whiteAhead === flipped);
}

// ---------------------------------------------------------------- board
const squaresEl = $('squares');
const piecesEl = $('pieces');
const arrowsEl = $('arrows');
let pieceEls = new Map(); // square -> element
const squareEls = new Map();
let keyboardSquare = null;

function sqToXY(sq) {
  const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
  return flipped ? { x: 7 - f, y: r } : { x: f, y: 7 - r };
}
function xyToSq(x, y) {
  return flipped ? FILES[7 - x] + (y + 1) : FILES[x] + (8 - y);
}
function place(el, sq) {
  const { x, y } = sqToXY(sq);
  el.style.transform = `translate(${x * 100}%, ${y * 100}%)`;
}

function buildSquares() {
  const restoreFocus = squaresEl.contains(document.activeElement);
  keyboardSquare ??= human === 'w' ? 'e2' : 'e7';
  squareEls.clear();
  squaresEl.innerHTML = '';
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const sq = xyToSq(x, y);
      const el = document.createElement('button');
      el.type = 'button';
      el.tabIndex = sq === keyboardSquare ? 0 : -1;
      squareEls.set(sq, el);
      const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
      el.className = 'sq' + ((f + r) % 2 === 0 ? ' d' : '');
      el.dataset.sq = sq;
      if (y === 7) el.insertAdjacentHTML('beforeend', `<span class="coord f">${sq[0]}</span>`);
      if (x === 0) el.insertAdjacentHTML('beforeend', `<span class="coord r">${sq[1]}</span>`);
      squaresEl.append(el);
    }
  }
  if (restoreFocus) squareEls.get(keyboardSquare).focus({ preventScroll: true });
}

function focusSquare(sq, moveFocus = true) {
  const next = squareEls.get(sq);
  if (!next) return;
  if (keyboardSquare && keyboardSquare !== sq) squareEls.get(keyboardSquare).tabIndex = -1;
  keyboardSquare = sq;
  next.tabIndex = 0;
  if (moveFocus) next.focus({ preventScroll: true });
}

function makePiece(c, t, sq) {
  const el = document.createElement('div');
  el.className = 'pc nomove';
  el.style.backgroundImage = `url(${pieceImg(c, t)})`;
  el.dataset.p = c + t;
  place(el, sq);
  piecesEl.append(el);
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.remove('nomove')));
  return el;
}

// Rebuilds the piece layer from the game (new game, undo).
function rebuildPieces(fade) {
  piecesEl.innerHTML = '';
  pieceEls = new Map();
  piecesEl.classList.toggle('fadein', !!fade);
  let i = 0;
  for (const row of game.board()) {
    for (const p of row) {
      if (!p) continue;
      const el = makePiece(p.color, p.type, p.square);
      if (fade) el.style.animationDelay = `${(i++ % 16) * 18}ms`;
      pieceEls.set(p.square, el);
    }
  }
  if (fade) setTimeout(() => piecesEl.classList.remove('fadein'), 900);
}

// Animates one move on the piece layer.
function animateMove(move, instant) {
  const el = pieceEls.get(move.from);
  if (!el) return rebuildPieces();
  const capSq = move.flags.includes('e') ? move.to[0] + move.from[1] : move.to;
  const victim = move.captured ? pieceEls.get(capSq) : null;
  if (victim) {
    pieceEls.delete(capSq);
    victim.classList.add('dying');
    setTimeout(() => victim.remove(), 300);
  }
  pieceEls.delete(move.from);
  pieceEls.set(move.to, el);
  if (instant) el.classList.add('nomove');
  place(el, move.to);
  el.style.zIndex = 3;
  setTimeout(() => { el.style.zIndex = ''; el.classList.remove('nomove'); }, 280);
  if (move.flags.includes('k') || move.flags.includes('q')) {
    const r = move.from[1];
    const [rf, rt] = move.flags.includes('k') ? ['h' + r, 'f' + r] : ['a' + r, 'd' + r];
    const rook = pieceEls.get(rf);
    if (rook) { pieceEls.delete(rf); pieceEls.set(rt, rook); place(rook, rt); }
  }
  if (move.promotion) {
    setTimeout(() => {
      el.style.backgroundImage = `url(${pieceImg(move.color, move.promotion)})`;
      el.classList.add('born');
    }, instant ? 0 : 200);
  }
}

function decorate() {
  const last = game.history({ verbose: true }).at(-1);
  const targets = selected ? game.moves({ square: selected, verbose: true }) : [];
  for (const el of squaresEl.children) {
    const sq = el.dataset.sq;
    const p = game.get(sq);
    el.classList.toggle('last', !!last && (sq === last.from || sq === last.to));
    el.classList.toggle('sel', sq === selected);
    const t = targets.find((m) => m.to === sq);
    const contents = p ? `${p.color === 'w' ? 'white' : 'black'} ${PIECE_NAMES[p.type]}` : 'empty';
    const label = `${sq}, ${contents}${sq === selected ? ', selected' : t ? ', legal destination' : ''}`;
    if (el.getAttribute('aria-label') !== label) el.setAttribute('aria-label', label);
    el.classList.toggle('tgt', !!t);
    el.classList.toggle('cap', !!t && (!!p || t.flags.includes('e')));
    el.classList.toggle('check', !!p && p.type === 'k' && p.color === game.turn() && game.inCheck());
  }
}

// ---------------------------------------------------------------- arrows
function clearArrows(kind) {
  arrowsEl.querySelectorAll(kind ? `polygon.${kind}` : 'polygon').forEach((n) => n.remove());
}
function drawArrow(from, to, kind) {
  clearArrows(kind);
  const a = sqToXY(from), b = sqToXY(to);
  const x1 = a.x * 100 + 50, y1 = a.y * 100 + 50, x2 = b.x * 100 + 50, y2 = b.y * 100 + 50;
  const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy);
  const ux = dx / len, uy = dy / len, nx = -uy, ny = ux;
  const tipX = x2 - ux * 14, tipY = y2 - uy * 14;
  const hx = tipX - ux * 38, hy = tipY - uy * 38;
  const sx = x1 + ux * 22, sy = y1 + uy * 22;
  const w = 9, hw = 25;
  const pts = [
    [sx + nx * w, sy + ny * w], [hx + nx * w, hy + ny * w], [hx + nx * hw, hy + ny * hw], [tipX, tipY],
    [hx - nx * hw, hy - ny * hw], [hx - nx * w, hy - ny * w], [sx - nx * w, sy - ny * w],
  ];
  const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
  poly.setAttribute('points', pts.map((p) => p.join(',')).join(' '));
  poly.setAttribute('class', kind);
  arrowsEl.append(poly);
}

// ---------------------------------------------------------------- input
const boardEl = $('board');
const ghost = $('ghost');

function squareAt(ev) {
  const r = boardEl.getBoundingClientRect();
  const x = Math.floor(((ev.clientX - r.left) / r.width) * 8);
  const y = Math.floor(((ev.clientY - r.top) / r.height) * 8);
  if (x < 0 || x > 7 || y < 0 || y > 7) return null;
  return xyToSq(x, y);
}
const canMove = () => ready && !reviewing && $('promo').hidden && !gameOver() && game.turn() === human && !activeMoveSearch();
const isTarget = (from, to) => !!from && game.moves({ square: from, verbose: true }).some((m) => m.to === to);

function select(sq) {
  selected = sq;
  decorate();
}

// Roving Tab stop: only one square is in the page's Tab order.
const KEY_DIRECTIONS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
squaresEl.addEventListener('focusin', (ev) => {
  const sq = ev.target.dataset.sq;
  if (sq) focusSquare(sq, false);
});
squaresEl.addEventListener('keydown', (ev) => {
  const sq = ev.target.dataset.sq;
  if (!sq || ev.altKey || ev.ctrlKey || ev.metaKey) return;
  const delta = Object.hasOwn(KEY_DIRECTIONS, ev.key) ? KEY_DIRECTIONS[ev.key] : null;
  if (delta) {
    ev.preventDefault();
    const { x, y } = sqToXY(sq);
    focusSquare(xyToSq(Math.min(7, Math.max(0, x + delta[0])), Math.min(7, Math.max(0, y + delta[1]))));
  } else if (ev.key === 'Escape' && selected) {
    ev.preventDefault();
    select(null);
  }
});
// Native button activation covers Enter, Space and assistive tech. Pointer
// clicks have already been handled by the tap/drag path below.
squaresEl.addEventListener('click', (ev) => {
  const sq = ev.target.closest('.sq')?.dataset.sq;
  // Touch can synthesize a click with detail=0 after pointer capture.
  if (ev.pointerType || ev.detail !== 0 || !sq || drag || !canMove()) return;
  unlockAudio();
  if (selected && isTarget(selected, sq)) tryMove(selected, sq, false);
  else select(selected !== sq && game.get(sq)?.color === human ? sq : null);
});

boardEl.addEventListener('pointerdown', (ev) => {
  if (drag || ev.isPrimary === false) return;
  unlockAudio();
  if (!canMove()) return;
  const sq = squareAt(ev);
  if (!sq) return;
  if (selected && isTarget(selected, sq)) {
    tryMove(selected, sq, false);
    return;
  }
  const p = game.get(sq);
  if (p && p.color === human) {
    const wasSelected = selected === sq;
    select(sq);
    const el = pieceEls.get(sq);
    drag = { pointerId: ev.pointerId, from: sq, el, wasSelected, moved: false, startX: ev.clientX, startY: ev.clientY };
    boardEl.setPointerCapture(ev.pointerId);
    ev.preventDefault();
  } else {
    select(null);
  }
});

boardEl.addEventListener('pointermove', (ev) => {
  if (!drag || ev.pointerId !== drag.pointerId) return;
  if (!drag.moved && Math.hypot(ev.clientX - drag.startX, ev.clientY - drag.startY) < 4) return;
  if (!drag.moved) {
    drag.moved = true;
    ghost.style.backgroundImage = drag.el.style.backgroundImage;
    ghost.style.display = 'block';
    drag.el.classList.add('dragging');
  }
  const r = boardEl.getBoundingClientRect();
  ghost.style.left = `${ev.clientX - r.left}px`;
  ghost.style.top = `${ev.clientY - r.top}px`;
  const sq = squareAt(ev);
  for (const el of squaresEl.children) el.classList.toggle('hover', el.dataset.sq === sq && isTarget(drag.from, sq));
});

function endDrag(ev, cancelled) {
  if (!drag || ev.pointerId !== drag.pointerId) return;
  const d = drag;
  drag = null;
  ghost.style.display = 'none';
  d.el.classList.remove('dragging');
  for (const el of squaresEl.children) el.classList.remove('hover');
  if (cancelled || !d.moved) {
    if (!d.moved && d.wasSelected) select(null); // second tap on the same piece deselects
    return;
  }
  const to = squareAt(ev);
  if (to && isTarget(d.from, to)) tryMove(d.from, to, true);
}
boardEl.addEventListener('pointerup', (ev) => endDrag(ev, false));
boardEl.addEventListener('pointercancel', (ev) => endDrag(ev, true));

async function tryMove(from, to, instant) {
  const opts = game.moves({ square: from, verbose: true }).filter((m) => m.to === to);
  if (!opts.length) return;
  let promotion;
  if (opts[0].promotion) {
    promotion = await askPromotion();
    if (!promotion) return;
  }
  clearArrows();
  const move = game.move({ from, to, promotion });
  afterMove(move, instant);
}

function askPromotion() {
  return new Promise((resolve) => {
    const dialog = $('promo');
    const row = $('promoRow');
    const previousFocus = document.activeElement;
    const close = (piece) => {
      dialog.hidden = true;
      if (squaresEl.contains(previousFocus)) previousFocus.focus({ preventScroll: true });
      else if (previousFocus && previousFocus !== document.body) previousFocus.focus({ preventScroll: true });
      else focusSquare(keyboardSquare);
      resolve(piece);
    };
    row.innerHTML = '';
    for (const t of ['q', 'r', 'b', 'n']) {
      const b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('aria-label', `Promote to ${PIECE_NAMES[t]}`);
      b.innerHTML = `<img src="${pieceImg(human, t)}" alt="">`;
      b.onclick = () => close(t);
      row.append(b);
    }
    dialog.onclick = (ev) => { if (ev.target === dialog) close(null); };
    dialog.onkeydown = (ev) => {
      if (ev.key === 'Escape') {
        ev.preventDefault();
        close(null);
      } else if (ev.key === 'Tab') {
        const first = row.firstElementChild, last = row.lastElementChild;
        if (ev.shiftKey && document.activeElement === first) { ev.preventDefault(); last.focus(); }
        else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
      }
    };
    dialog.hidden = false;
    row.firstElementChild.focus();
  });
}

function afterMove(move, instant) {
  selected = null;
  if (move.color === human) beginRated();
  animateMove(move, instant);
  playSound(move);
  refresh();
  if (game.isGameOver()) {
    const id = gameId;
    const result = gameRated ? lb.finishRated(uciMoves()) : null;
    setTimeout(() => { if (id === gameId && gameOver()) showGameOver(id, result); }, 450);
  } else maybeEngineMove();
}

function maybeEngineMove() {
  if (!ready || reviewing || gameOver() || game.turn() === human || activeMoveSearch()) return;
  beginRated();
  startSearch('move', gameMs);
  refresh();
}

// ---------------------------------------------------------------- panels
function refresh() {
  decorate();
  const thinking = activeMoveSearch();
  $('thinking').classList.toggle('on', thinking);
  $('topPlayer').classList.toggle('turn', ready && !gameOver() && game.turn() === engineColor());
  $('bottomPlayer').classList.toggle('turn', ready && !gameOver() && game.turn() === human);
  $('levelBadge').textContent = levelName(gameMs) + (gameRated ? ' · Rated' : '');
  document.querySelector('.play').classList.toggle('swapped', flipped !== (human === 'b'));
  $('evalbar').classList.toggle('flipped', flipped);
  if (lastEval) showEval(lastEval);

  let s, sub;
  if (engineFailed) { s = 'Engine unavailable'; sub = 'Reload the page to try again'; }
  else if (!ready) { s = 'Loading engine…'; sub = 'Downloading the 1.9 MB WebAssembly engine'; }
  else if (resigned) { s = 'You resigned'; sub = 'Start a new game to play again'; }
  else if (game.isCheckmate()) { s = game.turn() === human ? 'Checkmate. NAGS wins.' : 'Checkmate. You win!'; sub = 'Start a new game to play again'; }
  else if (game.isGameOver()) { s = 'Draw'; sub = drawReason(); }
  else if (thinking) { s = 'NAGS is thinking'; sub = `Searching for ${(gameMs / 1000).toFixed(1)} s`; }
  else {
    s = game.inCheck() ? 'Check! Your move' : 'Your move';
    sub = `You play ${human === 'w' ? 'White' : 'Black'}` + (gameRated ? ` · rated ${levelName(gameMs)} game` : ' · drag, tap or use the keyboard');
  }
  if (moveMs !== gameMs && game.history().length) sub += ` · ${levelName(moveMs)} from next game`;
  const st = $('status');
  if (st.textContent !== s) { st.textContent = s; st.classList.remove('flash'); void st.offsetWidth; st.classList.add('flash'); }
  $('substatus').textContent = sub;

  $('undoBtn').disabled = !ready || gameRated || resigned || game.history().length === 0;
  $('hintBtn').disabled = gameRated || !canMove();
  $('resignBtn').disabled = !ready || gameOver() || game.history().length < 1;
  $('undoBtn').title = gameRated ? 'No take-backs in rated games' : 'Take back';
  $('hintBtn').title = gameRated ? 'No hints in rated games' : 'Hint';

  renderMoves();
  renderCaptures();
  renderGraph();
}

function drawReason() {
  if (game.isStalemate()) return 'Stalemate';
  if (game.isThreefoldRepetition()) return 'Threefold repetition';
  if (game.isInsufficientMaterial()) return 'Insufficient material';
  return 'Fifty-move rule';
}

function renderMoves() {
  const hist = game.history();
  const ol = $('moves');
  let html = '';
  for (let i = 0; i < hist.length; i += 2) {
    const cur = (j) => (j === hist.length - 1 ? ' cur' : '');
    html += `<li><span class="n">${i / 2 + 1}.</span><span class="m${cur(i)}">${hist[i]}</span><span class="m${cur(i + 1)}">${hist[i + 1] ?? ''}</span></li>`;
  }
  ol.innerHTML = html;
  ol.scrollTop = ol.scrollHeight;
  $('opening').textContent = hist.length ? `${hist.length} ply` : '';
}

function renderCaptures() {
  const count = { w: {}, b: {} };
  for (const row of game.board()) for (const p of row) if (p) count[p.color][p.type] = (count[p.color][p.type] ?? 0) + 1;
  const material = (c) => Object.entries(count[c]).reduce((s, [t, n]) => s + VALUE[t] * n, 0);
  const captures = { w: {}, b: {} };
  for (const { color, captured } of game.history({ verbose: true })) {
    if (captured) captures[color][captured] = (captures[color][captured] ?? 0) + 1;
  }
  const capsOf = (c) => { // pieces that colour `c` has taken
    const opp = c === 'w' ? 'b' : 'w';
    let html = '', first = true;
    for (const t of ['q', 'r', 'b', 'n', 'p']) {
      for (let i = 0; i < (captures[c][t] ?? 0); i++) {
        html += `<img src="${pieceImg(opp, t)}" alt=""${i === 0 && !first ? ' class="gap"' : ''}>`;
        first = false;
      }
    }
    const diff = material(c) - material(opp);
    if (diff > 0) html += `<span class="adv">+${diff}</span>`;
    return html;
  };
  const setCaps = (el, html) => { if (el.dataset.h !== html) { el.innerHTML = html; el.dataset.h = html; } };
  setCaps($('topCaps'), capsOf(engineColor()));
  setCaps($('botCaps'), capsOf(human));
}

function renderGraph() {
  const g = $('graph');
  const W = 300, H = 80;
  const plies = Math.max(20, game.history().length);
  const pts = [{ ply: 0, cp: 20 }, ...evalHistory.filter((p) => p.ply <= game.history().length)];
  const y = (cp) => H * (1 - 1 / (1 + Math.exp(-cp / 280)));
  const x = (ply) => (ply / plies) * W;
  let d = `M0 ${H}`;
  for (const p of pts) d += ` L${x(p.ply).toFixed(1)} ${y(p.cp).toFixed(1)}`;
  d += ` L${x(pts.at(-1).ply).toFixed(1)} ${H} Z`;
  const last = pts.at(-1);
  g.innerHTML = `<line class="zero" x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}"/><path class="area" d="${d}"/>` +
    (pts.length > 1 ? `<circle class="dot" cx="${x(last.ply)}" cy="${y(last.cp)}" r="3"/>` : '');
}

// ---------------------------------------------------------------- sound
let actx = null;
function unlockAudio() {
  if (!actx) { try { actx = new (window.AudioContext || window.webkitAudioContext)(); } catch { /* no audio */ } }
  if (actx?.state === 'suspended') actx.resume();
}
function tone(freq, t0, dur, vol, type = 'triangle') {
  const o = actx.createOscillator(), g = actx.createGain();
  o.type = type;
  o.frequency.setValueAtTime(freq, actx.currentTime + t0);
  o.frequency.exponentialRampToValueAtTime(freq * 0.6, actx.currentTime + t0 + dur);
  g.gain.setValueAtTime(vol, actx.currentTime + t0);
  g.gain.exponentialRampToValueAtTime(0.0001, actx.currentTime + t0 + dur);
  o.connect(g).connect(actx.destination);
  o.start(actx.currentTime + t0);
  o.stop(actx.currentTime + t0 + dur + 0.02);
}
function playSound(move) {
  if (!soundOn || !actx) return;
  if (game.isCheckmate()) { tone(523, 0, .18, .2); tone(659, .12, .18, .2); tone(784, .24, .35, .22); }
  else if (game.inCheck()) { tone(880, 0, .12, .16, 'square'); tone(660, .08, .14, .12, 'square'); }
  else if (move.captured) { tone(240, 0, .09, .35); tone(170, .05, .12, .3); }
  else tone(310, 0, .08, .3);
}

// ---------------------------------------------------------------- game over
async function showGameOver(id, ratedResult = null) {
  if (id !== gameId) return;
  const won = game.isCheckmate() && game.turn() !== human;
  const lost = resigned || (game.isCheckmate() && game.turn() === human);
  $('overIcon').innerHTML = won ? `<img src="${pieceImg(human, 'k')}" alt="">`
    : lost ? `<img src="${pieceImg(engineColor(), 'n')}" alt="">`
    : `<img src="pieces/wK.svg" alt="" style="width:44px"><img src="pieces/bK.svg" alt="" style="width:44px;margin-left:-14px">`;
  $('overTitle').textContent = won ? 'You won!' : lost ? 'NAGS wins' : 'Draw';
  $('overText').textContent = won ? `Checkmate in ${Math.ceil(game.history().length / 2)} moves. Try a stronger level.`
    : resigned ? 'You resigned. Take another shot, or drop the strength a level.'
    : lost ? 'Checkmate. Take another shot, or drop the strength a level.' : drawReason();
  const rated = ratedResult !== null;
  $('overRated').textContent = rated ? 'Saving result…' : '';
  $('over').hidden = false;
  if (won) confetti();
  if (!rated) return;
  if (resigned) {
    const recorded = await ratedResult;
    if (id !== gameId) return;
    $('overRated').textContent = recorded ? 'Recorded on the leaderboard' : 'Could not confirm the result was recorded.';
  } else {
    const r = await ratedResult;
    if (id !== gameId) return;
    $('overRated').textContent = !r ? 'Could not confirm the result was recorded.'
      : r.points ? `+${r.points} leaderboard point${r.points === 1 ? '' : 's'}` : 'Recorded on the leaderboard';
  }
}
$('againBtn').onclick = () => { $('over').hidden = true; newGame(); };
$('reviewBtn').onclick = () => { $('over').hidden = true; };

function confetti() {
  const cv = $('confetti'), ctx = cv.getContext('2d');
  const dpr = devicePixelRatio || 1;
  cv.width = innerWidth * dpr; cv.height = innerHeight * dpr;
  ctx.scale(dpr, dpr);
  const colors = ['#d5fa80', '#ffffff', '#8fc24a', '#ffb347', '#6fd3ff'];
  const parts = Array.from({ length: 160 }, () => ({
    x: innerWidth / 2, y: innerHeight / 2 - 60, vx: (Math.random() - .5) * 16, vy: -Math.random() * 15 - 4,
    w: 6 + Math.random() * 6, h: 3 + Math.random() * 4, r: Math.random() * 6, vr: (Math.random() - .5) * .4,
    c: colors[(Math.random() * colors.length) | 0],
  }));
  const t0 = performance.now();
  (function frame(t) {
    ctx.clearRect(0, 0, innerWidth, innerHeight);
    for (const p of parts) {
      p.vy += .35; p.vx *= .99; p.x += p.vx; p.y += p.vy; p.r += p.vr;
      ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.r); ctx.fillStyle = p.c;
      ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h); ctx.restore();
    }
    if (t - t0 < 3500) requestAnimationFrame(frame); else ctx.clearRect(0, 0, innerWidth, innerHeight);
  })(t0);
}

// ---------------------------------------------------------------- controls
function newGame() {
  gameId++;
  $('over').hidden = true;
  abandonSearches();
  if (ratedUnderway() && !gameOver()) lb.resignRated();
  gameMs = moveMs;
  gameRated = lb.ratedOn();
  resigned = false;
  const choice = document.querySelector('#colors .on').dataset.c;
  human = choice === 'r' ? (Math.random() < .5 ? 'w' : 'b') : choice;
  flipped = human === 'b';
  keyboardSquare = human === 'w' ? 'e2' : 'e7';
  game.reset();
  selected = null; lastEval = null; evalHistory = []; reviewing = false;
  send('ucinewgame');
  $('anScore').textContent = '—'; $('anScore').className = 'an-score';
  $('anDepth').textContent = '–'; $('anNodes').textContent = '–'; $('nps').textContent = ''; $('pv').innerHTML = '';
  $('evalfill').style.height = '50%'; $('evaltxt').textContent = '0.0';
  buildSquares();
  rebuildPieces(true);
  refresh();
  maybeEngineMove();
}

$('newBtn').onclick = () => {
  unlockAudio();
  if (ratedUnderway() && !gameOver() && game.history().length &&
      !confirm('This rated game is still going. Starting a new one counts it as a loss. Continue?')) return;
  newGame();
};
$('resignBtn').onclick = () => {
  if (gameOver() || !game.history().length) return;
  if (!confirm(gameRated ? 'Resign this rated game? It counts as a loss.' : 'Resign this game?')) return;
  abandonSearches();
  resigned = true;
  const resignation = gameRated ? lb.resignRated() : null;
  refresh();
  showGameOver(gameId, resignation);
};
addEventListener('beforeunload', (e) => {
  if (ratedUnderway() && !gameOver() && game.history().length) e.preventDefault();
});
$('flipBtn').onclick = () => {
  flipped = !flipped;
  buildSquares();
  for (const [sq, el] of pieceEls) place(el, sq);
  clearArrows();
  refresh();
};
$('undoBtn').onclick = () => {
  if (activeMoveSearch()) {
    abandonSearches();
    game.undo();
  } else {
    abandonSearches();
    game.undo();
    if (game.turn() !== human && game.history().length) game.undo();
  }
  const n = game.history().length;
  evalHistory = evalHistory.filter((p) => p.ply <= n);
  lastEval = evalHistory.length ? { cp: evalHistory.at(-1).cp } : null;
  selected = null;
  rebuildPieces(false);
  refresh();
  maybeEngineMove();
};
$('hintBtn').onclick = () => {
  if (!canMove() || pending.some((p) => !p.stale)) return;
  $('substatus').textContent = 'Looking for a good move…';
  startSearch('hint', Math.min(Math.max(moveMs, 500), 1500));
};
$('soundBtn').onclick = () => {
  soundOn = !soundOn;
  store.set('sound', soundOn ? '1' : '0');
  $('soundBtn').classList.toggle('muted', !soundOn);
  unlockAudio();
};

function segment(id, onPick) {
  const box = $(id);
  box.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    box.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
    onPick(b);
  });
}
segment('levels', (b) => {
  moveMs = +b.dataset.ms;
  store.set('ms', moveMs);
  // Before the first move the new strength applies at once.
  if (!game.history().length && !activeMoveSearch()) gameMs = moveMs;
  refresh();
});
segment('colors', () => {});
segment('themes', (b) => { document.documentElement.dataset.theme = b.dataset.t; store.set('theme', b.dataset.t); });

// Restore preferences.
for (const b of document.querySelectorAll('#levels button')) {
  const on = +b.dataset.ms === moveMs;
  b.classList.toggle('on', on);
}
const theme = store.get('theme', 'sage');
document.documentElement.dataset.theme = theme;
document.querySelectorAll('#themes button').forEach((b) => b.classList.toggle('on', b.dataset.t === theme));
$('soundBtn').classList.toggle('muted', !soundOn);

lb.init(() => {
  // Signing up or toggling Rated takes effect at once if no move has been played.
  if (!game.history().length && !activeMoveSearch()) gameRated = lb.ratedOn();
  refresh();
});
gameRated = lb.ratedOn();
buildSquares();
rebuildPieces(true);
refresh();
bootEngine();
