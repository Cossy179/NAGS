// NAGS play page. The engine (nags.wasm) runs in engine-worker.js and speaks
// UCI; chess.js keeps the game record and move legality on this side.
import { createBanter } from './banter.js';
import { telemetry } from './vault.js';
import { Chess } from './vendor/chess-1.0.0/chess.js';
import { track, viewer, storageForPlay } from './platform.js';
import { recap, saveAccuracy } from './recap.js';
import * as lb from './leaderboard.js';
import * as rv from './review.js';
import * as bots from './bots.js';
import { ABADDON, initSecrets } from './secrets.js';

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
const params = new URLSearchParams(location.search);
// Casual bot presets (bots.js). Rated games keep the fixed-time levels above.
let botId = bots.botById(params.get('bot'))?.id ?? bots.botById(store.get('bot', ''))?.id ?? bots.DEFAULT_BOT;
let gameBot = null;                   // the preset frozen for the game in progress (null: rated level)
let gameRng = Math.random;            // seeded per game so a preset's choices are reproducible
// NAGS Contracts: ?contract=<id> or ?contract=daily. Contract games are always casual.
const contractParam = params.get('contract');
const challenge = !contractParam && params.get('challenge') === '1';
let countedStart = false;
let contractUi = null;                // { update, showResult } from contract-ui.js
let gameId = 0;                       // invalidates callbacks from a previous board
let resigned = false;
let soundOn = store.get('sound', '1') === '1';
let evalHistory = []; // { ply, cp } from White's point of view
let lastEval = null;  // { cp } or { mate }
let pending = [];     // searches sent to the engine, oldest first: { kind, fen, stale }
let drag = null;
let reviewing = false;
let plyTimes = [];    // ms spent on each ply (sent with rated results for anti-cheat)
let plyStart = performance.now();
let blurs = 0;        // times the tab lost focus on the player's turn
let review = null;     // post-game review: { fens, moves, evals, best, results, idx, done }
let view = null;       // the position shown while reviewing (a Chess instance)
const shown = () => (reviewing && view ? view : game);

const engineColor = () => (human === 'w' ? 'b' : 'w');
const activeMoveSearch = () => pending.some((p) => !p.stale && p.kind === 'move');
const levelName = (ms) => document.querySelector(`#levels button[data-ms="${ms}"]`)?.dataset.name ?? 'Club';
const opponentName = () => (gameBot ? `${gameBot.name} · ${gameBot.label}` : levelName(gameMs));
const ratedAllowed = () => !secrets.active && !contractParam && !challenge && lb.ratedOn();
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
  // Only casual engine moves are weakened; hints and rated moves always search at full strength.
  const bot = kind === 'move' && !gameRated ? gameBot : null;
  const plan = bot ? bots.searchPlan(bot) : null;
  pending.push({ kind, fen: game.fen(), stale: false, bot, lines: [] });
  const moves = uciMoves().join(' ');
  if (plan) plan.setoptions.forEach(send);
  else send('setoption name MultiPV value 1');
  send(`position startpos${moves ? ' moves ' + moves : ''}`);
  send(plan ? plan.go : `go movetime ${ms}`);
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
    if (head.kind === 'review') {
      const r = line.match(/score (cp|mate) (-?\d+).*? pv (.*)$/);
      if (r) head.info = { kind: r[1], score: +r[2], pv: r[3].split(' ') };
      return;
    }
    const rank = +(line.match(/ multipv (\d+)/)?.[1] ?? 1);
    if (head.bot) {
      const l = line.match(/score (cp|mate) (-?\d+).*? pv (\S+)/);
      if (l) head.lines[rank - 1] = { rank, move: l[3], [l[1]]: +l[2] };
    }
    if (rank !== 1) return;
    const m = line.match(/depth (\d+).*?score (cp|mate) (-?\d+).*?nodes (\d+).*?nps (\d+).*? pv (.*)$/);
    if (m) onInfo(head, +m[1], m[2], +m[3], +m[4], +m[5], m[6].split(' '));
  } else if (line.startsWith('bestmove')) {
    const search = pending.shift();
    let uci = line.split(' ')[1];
    if (search?.kind === 'review' && !search.stale) return onReviewResult(search, uci && uci !== '(none)' ? uci : null);
    if (!search || search.stale || !uci || uci === '(none)') {
      refresh();
      maybeEngineMove();
      return;
    }
    // Full-strength searches use the engine's final bestmove, even without a PV.
    if (search.bot && search.bot.select.temperature > 0 && search.fen === game.fen()) {
      const verbose = game.moves({ verbose: true });
      const legal = verbose.map((m) => m.from + m.to + (m.promotion ?? ''));
      const captures = new Set(verbose.filter((m) => m.captured).map((m) => m.from + m.to));
      const lines = search.lines.filter(Boolean).map((l) => ({ ...l, capture: captures.has(l.move.slice(0, 4)) }));
      uci = bots.pickMove(search.bot, lines, legal, gameRng) ?? uci;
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
  telemetry(`DEPTH ${depth} · ${nodes} nodes · ${nps} n/s · ${gameRated ? 'rated' : kind + ' ' + score * sign}`);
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
  $('evaltxt').textContent = txt;
  setEvalSide(frac >= 0.5);
}

// The number sits on the side that is ahead, and takes that side's colour.
function setEvalSide(whiteAhead) {
  const et = $('evaltxt');
  et.classList.toggle('top', whiteAhead === flipped);
  et.classList.toggle('on-dark', !whiteAhead);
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
      // Coordinates are printed on the mat around the board, on all four sides.
      if (y === 7) el.insertAdjacentHTML('beforeend', `<span class="coord f" aria-hidden="true">${sq[0]}</span>`);
      if (y === 0) el.insertAdjacentHTML('beforeend', `<span class="coord f t" aria-hidden="true">${sq[0]}</span>`);
      if (x === 0) el.insertAdjacentHTML('beforeend', `<span class="coord r" aria-hidden="true">${sq[1]}</span>`);
      if (x === 7) el.insertAdjacentHTML('beforeend', `<span class="coord r e" aria-hidden="true">${sq[1]}</span>`);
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
  for (const row of shown().board()) {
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
      el.dataset.p = move.color + move.promotion;
      el.style.backgroundImage = `url(${pieceImg(move.color, move.promotion)})`;
      el.classList.add('born');
    }, instant ? 0 : 200);
  }
}

function decorate() {
  const pos = shown();
  const last = reviewing && review ? review.moves[review.idx - 1] : game.history({ verbose: true }).at(-1);
  const targets = selected && !reviewing ? game.moves({ square: selected, verbose: true }) : [];
  for (const el of squaresEl.children) {
    const sq = el.dataset.sq;
    const p = pos.get(sq);
    el.classList.toggle('last', !!last && (sq === last.from || sq === last.to));
    el.classList.toggle('sel', sq === selected);
    const t = targets.find((m) => m.to === sq);
    const contents = p ? `${p.color === 'w' ? 'white' : 'black'} ${PIECE_NAMES[p.type]}` : 'empty';
    const label = `${sq}, ${contents}${sq === selected ? ', selected' : t ? ', legal destination' : ''}`;
    if (el.getAttribute('aria-label') !== label) el.setAttribute('aria-label', label);
    el.classList.toggle('tgt', !!t);
    el.classList.toggle('cap', !!t && (!!p || t.flags.includes('e')));
    el.classList.toggle('check', !!p && p.type === 'k' && p.color === pos.turn() && pos.inCheck());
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
  const t = performance.now();
  if (!countedStart) { track('play'); countedStart=true; }
  plyTimes.push(Math.round(t - plyStart));
  plyStart = t;
  selected = null;
  if (move.color === human) beginRated();
  animateMove(move, instant);
  playSound(move);
  refresh();
  secrets.move(move, move.color === human, plyTimes.length);
  if (!secrets.active && !gameRated && !challenge && !contractParam) banter.move(move,human);
  if (game.isGameOver()) {
    const id = gameId;
    const result = gameRated ? lb.finishRated(uciMoves(), plyTimes.slice(), blurs) : null;
    recordResult(result);
    setTimeout(() => { if (id === gameId && gameOver()) showGameOver(id, result); }, 450);
  } else maybeEngineMove();
}

// Persist before the delayed result dialog. An immediate rematch must not lose a finished game.
function recordResult(ratedResult) {
  const rated = ratedResult !== null;
  const won = game.isCheckmate() && game.turn() !== human;
  const lost = resigned || (game.isCheckmate() && game.turn() === human);
  banter.finish(human, gameBot?.id, won, lost);
  recap({
    color:human, moves:uciMoves(), resigned, opponent:gameBot?.name || levelName(gameMs),
    bot:gameBot?.id, mode:rated?'rated':challenge?'challenge':contractParam?'contract':'practice',
    result:won?'win':lost?'loss':'draw',
  },ratedResult);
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
  $('levelBadge').textContent = opponentName() + (gameRated ? ' · Rated' : '');
  document.querySelector('.play').classList.toggle('swapped', flipped !== (human === 'b'));
  $('evalbar').classList.toggle('flipped', flipped);
  if (reviewing && review) showEval(review.evals[review.idx] ?? { cp: 0 });
  else if (lastEval) showEval(lastEval);
  else setEvalSide(true);
  document.body.classList.toggle('reviewing', reviewing);
  $('reviewGameBtn').hidden = !gameOver() || !game.history().length;
  $('reviewGameBtn').disabled = !ready || reviewing;

  let s, sub;
  if (reviewing && review) {
    s = 'Game review';
    sub = engineFailed && !review.done ? 'Analysis stopped: engine unavailable. Reload the page to try again.'
      : review.done ? `Move ${Math.ceil(review.idx / 2)} of ${Math.ceil(review.moves.length / 2)} · use ← → to step through`
      : `Analysing position ${Math.min(review.next + 1, review.fens.length)} of ${review.fens.length}…`;
  } else if (engineFailed) { s = 'Engine unavailable'; sub = 'Reload the page to try again'; }
  else if (!ready) { s = 'Loading engine…'; sub = 'Downloading the 1.9 MB WebAssembly engine'; }
  else if (resigned) { s = 'You resigned'; sub = 'Start a new game to play again'; }
  else if (game.isCheckmate()) { s = game.turn() === human ? 'Checkmate. NAGS wins.' : 'Checkmate. You win!'; sub = 'Start a new game to play again'; }
  else if (game.isGameOver()) { s = 'Draw'; sub = drawReason(); }
  else if (thinking && secrets.active) { s = 'Abaddon is thinking'; sub = 'Searching for up to 6.66 seconds'; }
  else if (thinking) { s = 'NAGS is thinking'; sub = gameBot ? `Playing as ${gameBot.name}` : `Searching for ${(gameMs / 1000).toFixed(1)} s`; }
  else {
    s = game.inCheck() ? 'Check! Your move' : 'Your move';
    sub = `You play ${human === 'w' ? 'White' : 'Black'}` + (gameRated ? ` · rated ${levelName(gameMs)} game` : ' · drag, tap or use the keyboard');
  }
  if (!secrets.active && game.history().length && (gameBot ? !ratedAllowed() && botId !== gameBot.id : moveMs !== gameMs))
    sub += ` · ${ratedAllowed() ? levelName(moveMs) : bots.botById(botId).name} from next game`;
  $('levels').hidden = !ratedAllowed();
  $('bots').hidden = secrets.active || ratedAllowed();
  $('strengthLabel').hidden = secrets.active;
  contractUi?.update(contractState());
  const st = $('status');
  if (st.textContent !== s) { st.textContent = s; st.classList.remove('flash'); void st.offsetWidth; st.classList.add('flash'); }
  $('substatus').textContent = sub;

  $('undoBtn').disabled = challenge || !ready || reviewing || gameRated || resigned || game.history().length === 0;
  $('hintBtn').disabled = challenge || gameRated || !canMove();
  $('resignBtn').disabled = !ready || gameOver() || game.history().length < 1;
  $('undoBtn').title = challenge ? 'No take-backs in the challenge' : gameRated ? 'No take-backs in rated games' : 'Take back';
  $('hintBtn').title = challenge ? 'No hints in the challenge' : gameRated ? 'No hints in rated games' : 'Hint';

  renderMoves();
  renderCaptures(shown(), reviewing && review ? review.moves.slice(0, review.idx) : undefined);
  renderGraph();
  if (reviewing && review) renderReview();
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
  const curPly = reviewing && review ? review.idx - 1 : hist.length - 1;
  const cell = (j) => {
    if (j >= hist.length) return '<span class="m"></span>';
    const r = reviewing && review?.results[j];
    const c = r ? rv.CLASS[r.key] : null;
    const tag = c && !['best', 'excellent', 'good', 'forced'].includes(r.key)
      ? `<i class="cls" style="--c:${c.color}" title="${c.label}">${c.sym}</i>` : '';
    return `<span class="m${j === curPly ? ' cur' : ''}${reviewing ? ' jump' : ''}" data-ply="${j + 1}">${hist[j]}${tag}</span>`;
  };
  let html = '';
  for (let i = 0; i < hist.length; i += 2) html += `<li><span class="n">${i / 2 + 1}.</span>${cell(i)}${cell(i + 1)}</li>`;
  ol.innerHTML = html;
  const cur = ol.querySelector('.cur');
  if (reviewing && cur) cur.scrollIntoView({ block: 'nearest' });
  else ol.scrollTop = ol.scrollHeight;
  $('opening').textContent = hist.length ? `${hist.length} ply` : '';
}

function renderCaptures(src = game, moves = src.history({ verbose: true })) {
  const count = { w: {}, b: {} };
  for (const row of src.board()) for (const p of row) if (p) count[p.color][p.type] = (count[p.color][p.type] ?? 0) + 1;
  const material = (c) => Object.entries(count[c]).reduce((s, [t, n]) => s + VALUE[t] * n, 0);
  const captures = { w: {}, b: {} };
  for (const { color, captured } of moves) {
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
  // Nothing to chart until the engine has scored at least one move.
  g.toggleAttribute('hidden', pts.length < 2);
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
function playSound(move, pos = game) {
  if (!soundOn || !actx) return;
  if (pos.isCheckmate()) { tone(523, 0, .18, .2); tone(659, .12, .18, .2); tone(784, .24, .35, .22); }
  else if (pos.inCheck()) { tone(880, 0, .12, .16, 'square'); tone(660, .08, .14, .12, 'square'); }
  else if (move.captured) { tone(240, 0, .09, .35); tone(170, .05, .12, .3); }
  else tone(310, 0, .08, .3);
}

// ---------------------------------------------------------------- game over
// The contract sees only the real move record and position, never the UI.
function contractState() {
  const over = gameOver();
  const won = game.isCheckmate() && game.turn() !== human;
  const lost = resigned || (game.isCheckmate() && game.turn() === human);
  return { moves: game.history({ verbose: true }), human, fen: game.fen(), result: !over ? null : won ? 'win' : lost ? 'loss' : 'draw' };
}

async function showGameOver(id, ratedResult = null) {
  if (id !== gameId) return;
  const won = game.isCheckmate() && game.turn() !== human;
  const lost = resigned || (game.isCheckmate() && game.turn() === human);
  secrets.clear();
  $('overIcon').innerHTML = won ? `<img src="${pieceImg(human, 'k')}" alt="">`
    : lost ? `<img src="${pieceImg(engineColor(), 'n')}" alt="">`
    : `<img src="pieces/wK.svg" alt="" style="width:44px"><img src="pieces/bK.svg" alt="" style="width:44px;margin-left:-14px">`;
  $('overTitle').textContent = won ? 'You won!' : lost ? 'NAGS wins' : 'Draw';
  $('overText').textContent = won ? `Checkmate in ${Math.ceil(game.history().length / 2)} moves. Try a stronger level.`
    : resigned ? 'You resigned. Take another shot, or drop the strength a level.'
    : lost ? 'Checkmate. Take another shot, or drop the strength a level.' : drawReason();
  if (secrets.active) {
    $('overTitle').textContent = won ? 'Abaddon falls' : lost ? 'Abaddon wins' : 'Draw';
    $('overText').textContent = won ? '“At last. The gate is closed.”' : lost ? '“The last light goes out.”' : '“The circle has no end.”';
  }
  const rated = ratedResult !== null;
  if (banter.message) $('overText').textContent += ' ' + banter.message;
  $('overRated').textContent = rated ? 'Saving result…' : '';
  $('overContract').innerHTML = contractUi ? contractUi.showResult(contractState()).html : '';
  $('overContract').hidden = !contractUi;
  $('over').hidden = false;
  if (!rated) return;
  if (resigned) {
    const r = await ratedResult;
    if (id !== gameId) return;
    $('overRated').textContent = !r ? 'Could not confirm the result was recorded.'
      : r.elo != null ? `Rating ${Math.round(r.elo)} (${lb.fmtDelta(r.elo_delta)})` : 'Recorded on the leaderboard';
  } else {
    const r = await ratedResult;
    if (id !== gameId) return;
    const elo = r?.elo != null ? `Rating ${Math.round(r.elo)} (${lb.fmtDelta(r.elo_delta)})` : '';
    const pts = r?.points ? `+${r.points} point${r.points === 1 ? '' : 's'}` : '';
    $('overRated').textContent = !r ? 'Could not confirm the result was recorded.'
      : [elo, pts].filter(Boolean).join(' · ') || 'Recorded on the leaderboard';
  }
}
$('againBtn').onclick = () => { $('over').hidden = true; newGame(); };
$('reviewBtn').onclick = () => { $('over').hidden = true; };

// ---------------------------------------------------------------- review
// Chess.com-style game review: every position is searched once, then each
// move is graded by how much winning chance it gave away.
const REVIEW_MS = 300;

function startReview() {
  if (!ready || engineFailed || !gameOver() || !game.history().length) return;
  abandonSearches();
  $('over').hidden = true;
  const moves = game.history({ verbose: true });
  const replay = new Chess();
  const fens = [replay.fen()];
  for (const m of moves) { replay.move(m.san); fens.push(replay.fen()); }
  review = { fens, moves, evals: [], best: [], lines: [], results: [], idx: 0, next: 0, done: false };
  // A finished position needs no search.
  if (replay.isCheckmate()) review.evals[moves.length] = { mate: replay.turn() === 'w' ? -1 : 1, over: true };
  else if (replay.isGameOver()) review.evals[moves.length] = { cp: 0, over: true };
  reviewing = true;
  selected = null;
  $('review').hidden = false;
  setReviewPly(0, true);
  analyseNext();
}

function analyseNext() {
  if (!review) return;
  while (review.next < review.fens.length && review.evals[review.next]) review.next++;
  if (review.next >= review.fens.length) return finishReview();
  const fen = review.fens[review.next];
  pending.push({ kind: 'review', fen, ply: review.next, stale: false, info: null });
  send('setoption name MultiPV value 1');
  send(`position fen ${fen}`);
  send(`go movetime ${REVIEW_MS}`);
  refresh();
}

function onReviewResult(search, uci) {
  if (!review) return;
  const sign = search.fen.split(' ')[1] === 'w' ? 1 : -1;
  const info = search.info;
  review.evals[search.ply] = !info ? { cp: 0 }
    : info.kind === 'mate' ? { mate: info.score * sign } : { cp: info.score * sign };
  review.best[search.ply] = uci;
  review.lines[search.ply] = info?.pv ?? (uci ? [uci] : []);
  analyseNext();
}

function finishReview() {
  const { fens, moves, evals, best } = review;
  review.results = moves.map((m, i) => {
    const played = m.from + m.to + (m.promotion ?? '');
    const legal = new Chess(fens[i]).moves().length;
    const r = rv.classify({ before: evals[i], after: evals[i + 1], color: m.color, played, best: best[i], legal });
    const bestSan = best[i] && best[i] !== played ? pvToSan(fens[i], [best[i]])[0] : null;
    return { ...r, san: m.san, color: m.color, bestSan, after: evals[i + 1], comment: '' };
  });
  for (const r of review.results) r.comment = rv.comment({ ...r, cls: r.key });
  review.done = true;
  setReviewPly(review.idx || 1, true);
}

function exitReview() {
  abandonSearches();
  reviewing = false;
  review = null;
  view = null;
  $('review').hidden = true;
  $('marker').hidden = true;
  rebuildPieces(false);
  refresh();
}

function setReviewPly(k, rebuild) {
  if (!review) return;
  k = Math.max(0, Math.min(review.moves.length, k));
  const step = k === review.idx + 1 && !rebuild;
  review.idx = k;
  view = new Chess(review.fens[k]);
  clearArrows();
  if (step) {
    animateMove(review.moves[k - 1], false);
    playSound(review.moves[k - 1], view);
  } else rebuildPieces(false);
  const r = review.results[k - 1];
  const marker = $('marker');
  if (r) {
    const c = rv.CLASS[r.key];
    const m = review.moves[k - 1];
    const { x, y } = sqToXY(m.to);
    marker.style.left = `${(x + 1) * 12.5}%`;
    marker.style.top = `${y * 12.5}%`;
    marker.style.setProperty('--c', c.color);
    marker.textContent = c.sym;
    marker.title = c.label;
    marker.hidden = false;
    const b = review.best[k - 1];
    if (b && !['best', 'forced'].includes(r.key)) drawArrow(b.slice(0, 2), b.slice(2, 4), 'best');
  } else marker.hidden = true;
  refresh();
}

function renderReview() {
  const { fens, evals, results, idx, done } = review;
  const analysed = evals.filter(Boolean).length;
  const pct = Math.round((analysed / fens.length) * 100);
  const interrupted = engineFailed && !done;
  $('rvProgress').hidden = done || interrupted;
  $('rvProgressFill').style.width = `${pct}%`;
  $('rvProgressTxt').textContent = done ? '' : `${pct}%`;

  const name = (c) => (c === human ? 'You' : 'NAGS');
  if (done) {
    const acc = (c) => rv.gameAccuracy(results.filter((r) => r.color === c).map((r) => r.accuracy));
    saveAccuracy(acc(human)).catch(()=>lb.toast('Could not sync review accuracy.'));
    const tile = (c) => {
      const a = acc(c);
      return `<div class="rv-player${c === human ? ' me' : ''}"><img src="${pieceImg(c, 'k')}" alt=""><div><div class="dim">${name(c)}</div>`
        + `<b>${a === null ? '–' : a.toFixed(1)}</b></div></div>`;
    };
    $('rvAcc').innerHTML = `<div class="dim lbl">Accuracy</div>${tile('w')}${tile('b')}`;
    let rows = `<tr><th></th><th>${name('w')}</th><th>${name('b')}</th></tr>`;
    for (const c of rv.CLASSES) {
      const n = (col) => results.filter((r) => r.key === c.key && r.color === col).length;
      rows += `<tr><td><i class="cls" style="--c:${c.color}">${c.sym}</i>${c.label}</td><td>${n('w')}</td><td>${n('b')}</td></tr>`;
    }
    $('rvTable').innerHTML = rows;
  } else {
    $('rvAcc').innerHTML = '';
    $('rvTable').innerHTML = '';
  }

  const r = results[idx - 1];
  const coach = $('rvCoach');
  if (interrupted) coach.textContent = 'Analysis interrupted. You can still replay the moves.';
  else if (!done) coach.innerHTML = '<span class="dim">NAGS is reviewing your game…</span>';
  else if (!r) coach.innerHTML = '<span class="dim">Starting position. Step forward with → to see each move graded.</span>';
  else {
    const c = rv.CLASS[r.key];
    const line = review.lines[idx - 1]?.length && !['best', 'forced'].includes(r.key)
      ? `<div class="rv-line mono">${pvToSan(fens[idx - 1], review.lines[idx - 1].slice(0, 6)).join(' ')}</div>` : '';
    coach.innerHTML = `<div class="rv-head"><i class="cls" style="--c:${c.color}">${c.sym}</i><b>${c.label}</b>`
      + `<span class="mono dim">${rv.fmtEval(evals[idx])}</span></div><p>${r.comment}</p>${line}`;
  }
  renderReviewGraph();
  $('rvFirst').disabled = $('rvPrev').disabled = idx === 0;
  $('rvNext').disabled = $('rvLast').disabled = idx === review.moves.length;
}

function renderReviewGraph() {
  const { evals, results, idx, moves } = review;
  const W = 300, H = 80, n = Math.max(1, moves.length);
  const x = (ply) => (ply / n) * W;
  const y = (e) => H * (1 - rv.winPercent(e) / 100);
  const pts = evals.map((e, i) => (e ? [i, e] : null)).filter(Boolean);
  let svg = `<line class="zero" x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}"/>`;
  if (pts.length) {
    let d = `M0 ${H}`;
    for (const [i, e] of pts) d += ` L${x(i).toFixed(1)} ${y(e).toFixed(1)}`;
    d += ` L${x(pts.at(-1)[0]).toFixed(1)} ${H} Z`;
    svg += `<path class="area" d="${d}"/>`;
  }
  svg += `<line class="cursor" x1="${x(idx)}" x2="${x(idx)}" y1="0" y2="${H}"/>`;
  results.forEach((r, i) => {
    if (!['inaccuracy', 'mistake', 'miss', 'blunder'].includes(r.key)) return;
    svg += `<circle cx="${x(i + 1)}" cy="${y(evals[i + 1])}" r="3.2" fill="${rv.CLASS[r.key].color}"/>`;
  });
  $('rvGraph').innerHTML = svg;
}

$('rvGraph').addEventListener('click', (e) => {
  if (!review) return;
  const r = e.currentTarget.getBoundingClientRect();
  setReviewPly(Math.round(((e.clientX - r.left) / r.width) * review.moves.length));
});
$('moves').addEventListener('click', (e) => {
  const m = e.target.closest('.m.jump');
  if (m && review) setReviewPly(+m.dataset.ply);
});
$('rvFirst').onclick = () => setReviewPly(0);
$('rvPrev').onclick = () => setReviewPly(review.idx - 1);
$('rvNext').onclick = () => setReviewPly(review.idx + 1);
$('rvLast').onclick = () => setReviewPly(review.moves.length);
$('rvExit').onclick = exitReview;
$('overReviewBtn').onclick = startReview;
$('reviewGameBtn').onclick = startReview;
addEventListener('keydown', (e) => {
  if (e.defaultPrevented || !reviewing || !review || e.target.closest?.('input, textarea, select')) return;
  const to = { ArrowLeft: review.idx - 1, ArrowRight: review.idx + 1, Home: 0, End: review.moves.length }[e.key];
  if (to === undefined) return;
  e.preventDefault();
  setReviewPly(to);
});

// ---------------------------------------------------------------- controls
function newGame() {
  gameId++;
  banter.reset();
  secrets.reset();
  countedStart=false;
  $('over').hidden = true;
  abandonSearches();
  if (ratedUnderway() && !gameOver()) lb.resignRated(uciMoves(), plyTimes.slice(), blurs);
  gameMs = moveMs;
  gameRated = ratedAllowed();
  freezeBot();
  resigned = false;
  const choice = document.querySelector('#colors .on').dataset.c;
  human = choice === 'r' ? (Math.random() < .5 ? 'w' : 'b') : choice;
  flipped = human === 'b';
  keyboardSquare = human === 'w' ? 'e2' : 'e7';
  game.reset();
  plyTimes = []; plyStart = performance.now(); blurs = 0;
  selected = null; lastEval = null; evalHistory = []; reviewing = false; review = null; view = null;
  $('review').hidden = true; $('marker').hidden = true;
  send('ucinewgame');
  $('anScore').textContent = 'No evaluation yet'; $('anScore').className = 'an-score idle';
  $('anDepth').textContent = '–'; $('anNodes').textContent = '–'; $('nps').textContent = ''; $('pv').innerHTML = '';
  $('evalfill').style.height = '50%'; $('evaltxt').textContent = '0.0';
  buildSquares();
  rebuildPieces(true);
  refresh();
  maybeEngineMove();
}

function freezeBot() {
  gameBot = gameRated ? null : secrets.active ? ABADDON : bots.botById(botId);
  gameRng = bots.makeRng((Date.now() ^ (gameId * 0x9e3779b1)) >>> 0);
}

// Leaving the tab on your own turn in a rated game is noted (anti-cheat signal).
const noteBlur = () => { if (gameRated && !gameOver() && game.turn() === human && game.history().length) blurs++; };
let away = false;
const leave = () => { if (!away) { away = true; noteBlur(); } };
addEventListener('blur', leave);
addEventListener('focus', () => { away = false; });
document.addEventListener('visibilitychange', () => { if (document.hidden) leave(); else away = false; });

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
  const resignation = gameRated ? lb.resignRated(uciMoves(), plyTimes.slice(), blurs) : null;
  refresh();
  recordResult(resignation);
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
  if (reviewing && review) setReviewPly(review.idx, true);
  else refresh();
};
$('undoBtn').onclick = () => {
  banter.undo();
  secrets.clear();
  if (activeMoveSearch()) {
    abandonSearches();
    game.undo();
  } else {
    abandonSearches();
    game.undo();
    if (game.turn() !== human && game.history().length) game.undo();
  }
  const n = game.history().length;
  plyTimes.length = n; plyStart = performance.now();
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
segment('bots', (b) => {
  botId = b.dataset.bot;
  store.set('bot', botId);
  if (!game.history().length && !activeMoveSearch()) freezeBot();
  refresh();
});
segment('colors', () => {});
segment('themes', (b) => { document.documentElement.dataset.theme = b.dataset.t; store.set('theme', b.dataset.t); });

// Restore preferences.
for (const b of document.querySelectorAll('#levels button')) {
  const on = +b.dataset.ms === moveMs;
  b.classList.toggle('on', on);
}
$('challengeNote').hidden=!challenge;
if (challenge) $('colors').hidden = $('colorLabel').hidden = true;
const founder = viewer()?.member<=100;
$('neon').hidden=!founder;
const preferred=store.get('theme', 'club');
const theme = preferred==='neon' && !founder ? 'club' : preferred;
document.documentElement.dataset.theme = theme;
document.querySelectorAll('#themes button').forEach((b) => b.classList.toggle('on', b.dataset.t === theme));
$('soundBtn').classList.toggle('muted', !soundOn);

$('bots').innerHTML = bots.BOTS.map((b) => `<button data-bot="${b.id}"${b.id === botId ? ' class="on"' : ''}`
  + ` title="${b.name}: ${b.label}${b.elo ? ' — an estimate, not yet measured' : ''}"><span class="bn">${b.name}</span> <small>${b.label}</small></button>`).join('');

if (challenge) {
  for (const b of $('bots').querySelectorAll('button')) b.disabled=true;
  $('strengthLabel').textContent='Machine challenge · No hints or take-backs';
}
const banter = createBanter(game, () => !plyTimes.length && !reviewing && !gameRated && !challenge && !contractParam);
const secrets = initSecrets({
  canStart: () => !secrets.active && !challenge && !contractParam && !reviewing && !drag &&
    !plyTimes.length && !gameOver() && !activeMoveSearch() && !ratedUnderway() && !engineFailed,
  start(side) {
    document.querySelector('#colors [data-c="' + side + '"]').click();
    newGame();
    window.scrollTo(0, 0);
  },
  leave: () => gameOver() || !game.history().length || confirm('Leave Abaddon and discard this unrated game?'),
  sound() {
    if (!soundOn) return;
    unlockAudio();
    if (actx) { tone(110, 0, 1.4, .1); tone(164.81, .13, 1.1, .07); tone(220, .27, .8, .04); }
  },
});

lb.init(() => {
  // Signing up or toggling Rated takes effect at once if no move has been played.
  if (!game.history().length && !activeMoveSearch()) { gameRated = ratedAllowed(); freezeBot(); }
  refresh();
});
gameRated = ratedAllowed();
freezeBot();
if (contractParam) {
  // Loaded only for contract games, so normal play never pays for it.
  import('./contract-ui.js').then(async (ui) => {
    const { contractById, dailyContract } = await import('./contracts.js');
    const contract = contractParam === 'daily' ? dailyContract() : contractById(contractParam);
    if (!contract) { $('contract').textContent = 'Unknown contract. Playing a normal casual game.'; $('contract').hidden = false; return; }
    $('contract').hidden = false;
    contractUi = ui.mountContract($('contract'), contract, { daily: contractParam === 'daily', storage: storageForPlay() });
    refresh();
  });
}
buildSquares();
rebuildPieces(true);
refresh();
bootEngine();
