// Reusable chessboard view: renders the same .board/.squares/.sq/.pc markup as the
// play board, with tap, drag and keyboard input and a promotion picker.
// It does not import app.js or chess.js: pass the chess.js `Chess` class in.
//
//   const board = createBoard(el, { Chess, orientation: 'w', onMove(from, to, promotion) {} });
//   board.setPosition(fen, lastMove)      // redraw instantly; lastMove = {from, to} | null
//   board.playMove(uciOrMove)             // animate one legal move from the current position
//   board.setOrientation('w' | 'b')
//   board.setMovable(color | null)        // which side the user may move (null = none)
//   board.setHint(squares[])              // extra highlight (e.g. puzzle hints)
//   board.flash(squares[], kind)          // brief 'good' | 'bad' square flash
//   board.fen(), board.focus(), board.destroy()
// onMove is called for legal moves of the movable side only. The board does not
// change position by itself: the caller calls playMove / setPosition.

const FILES = 'abcdefgh';
const NAMES = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const DIRS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };

export function pieceUrl(color, type, base = 'pieces/') {
  return `${base}${color}${type.toUpperCase()}.svg`;
}

export function createBoard(root, opts = {}) {
  const { Chess } = opts;
  if (!Chess) throw new Error('createBoard needs opts.Chess');
  const base = opts.pieceBase ?? 'pieces/';
  let orientation = opts.orientation === 'b' ? 'b' : 'w';
  let movable = opts.movable ?? null;
  let onMove = opts.onMove ?? (() => {});
  let game = new Chess(opts.fen);
  let lastMove = null;
  let selected = null;
  let hint = [];
  let focusSq = null;
  let drag = null;
  let promoOpen = null;
  const squareEls = new Map();
  let pieceEls = new Map();

  root.innerHTML = '';
  const boardEl = el('div', 'board');
  const squaresEl = el('div', 'squares');
  squaresEl.setAttribute('role', 'grid');
  squaresEl.setAttribute('aria-label', opts.label ?? 'Chessboard');
  const piecesEl = el('div', 'pieces');
  const ghost = el('div', 'ghost');
  const promoEl = el('div', 'bv-promo');
  promoEl.hidden = true;
  promoEl.setAttribute('role', 'dialog');
  promoEl.setAttribute('aria-label', 'Choose promotion piece');
  boardEl.append(squaresEl, piecesEl, ghost, promoEl);
  root.append(boardEl);

  function el(tag, cls) { const n = document.createElement(tag); n.className = cls; return n; }
  const xyToSq = (x, y) => (orientation === 'w' ? FILES[x] + (8 - y) : FILES[7 - x] + (y + 1));
  const sqToXY = (sq) => {
    const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
    return orientation === 'w' ? { x: f, y: 7 - r } : { x: 7 - f, y: r };
  };
  const place = (n, sq) => { const { x, y } = sqToXY(sq); n.style.transform = `translate(${x * 100}%, ${y * 100}%)`; };
  const canMove = () => !!movable && game.turn() === movable && !promoOpen && !game.isGameOver();
  const movesFrom = (sq) => {
    const legal = game.moves({ square: sq, verbose: true });
    return opts.allow ? legal.filter(opts.allow) : legal;
  };
  const isTarget = (from, to) => !!from && movesFrom(from).some((m) => m.to === to);

  function buildSquares() {
    const hadFocus = squaresEl.contains(document.activeElement);
    focusSq ??= movable === 'b' || (!movable && orientation === 'b') ? 'e7' : 'e2';
    squareEls.clear();
    squaresEl.innerHTML = '';
    for (let y = 0; y < 8; y++) {
      const row = el('div', 'bv-row');
      row.setAttribute('role', 'row');
      row.style.display = 'contents';
      for (let x = 0; x < 8; x++) {
        const sq = xyToSq(x, y);
        const b = document.createElement('button');
        b.type = 'button';
        b.setAttribute('role', 'gridcell');
        b.tabIndex = sq === focusSq ? 0 : -1;
        const f = FILES.indexOf(sq[0]), r = +sq[1] - 1;
        b.className = 'sq' + ((f + r) % 2 === 0 ? ' d' : '');
        b.dataset.sq = sq;
        // Coordinates are printed on the mat around the board, on all four sides.
        if (y === 7) b.insertAdjacentHTML('beforeend', `<span class="coord f" aria-hidden="true">${sq[0]}</span>`);
        if (y === 0) b.insertAdjacentHTML('beforeend', `<span class="coord f t" aria-hidden="true">${sq[0]}</span>`);
        if (x === 0) b.insertAdjacentHTML('beforeend', `<span class="coord r" aria-hidden="true">${sq[1]}</span>`);
        if (x === 7) b.insertAdjacentHTML('beforeend', `<span class="coord r e" aria-hidden="true">${sq[1]}</span>`);
        squareEls.set(sq, b);
        row.append(b);
      }
      squaresEl.append(row);
    }
    if (hadFocus) squareEls.get(focusSq).focus({ preventScroll: true });
  }

  function makePiece(c, t, sq) {
    const n = el('div', 'pc nomove');
    n.style.backgroundImage = `url(${pieceUrl(c, t, base)})`;
    n.dataset.p = c + t;
    place(n, sq);
    piecesEl.append(n);
    requestAnimationFrame(() => requestAnimationFrame(() => n.classList.remove('nomove')));
    return n;
  }

  function rebuildPieces() {
    piecesEl.innerHTML = '';
    pieceEls = new Map();
    for (const row of game.board()) for (const p of row) if (p) pieceEls.set(p.square, makePiece(p.color, p.type, p.square));
  }

  function decorate() {
    const targets = selected && canMove() ? movesFrom(selected) : [];
    for (const [sq, b] of squareEls) {
      const p = game.get(sq);
      const masked = opts.mask?.(sq);
      if (opts.mask) {
        b.classList.toggle('masked', !!masked);
        const piece = pieceEls.get(sq);
        if (piece) piece.hidden = !!masked;
      }
      const t = !masked && targets.find((m) => m.to === sq);
      b.classList.toggle('last', !!lastMove && (sq === lastMove.from || sq === lastMove.to));
      b.classList.toggle('sel', sq === selected);
      b.classList.toggle('tgt', !!t);
      b.classList.toggle('cap', !!t && (!!p || t.flags.includes('e')));
      b.classList.toggle('hint', hint.includes(sq));
      b.classList.toggle('check', !!p && p.type === 'k' && p.color === game.turn() && game.inCheck());
      const what = masked ? 'hidden' : p ? `${p.color === 'w' ? 'white' : 'black'} ${NAMES[p.type]}` : 'empty';
      const label = `${sq}, ${what}${sq === selected ? ', selected' : t ? ', legal destination' : ''}${hint.includes(sq) ? ', hint' : ''}`;
      if (b.getAttribute('aria-label') !== label) b.setAttribute('aria-label', label);
    }
  }

  function setFocus(sq, move = true) {
    const n = squareEls.get(sq);
    if (!n) return;
    if (focusSq && focusSq !== sq) squareEls.get(focusSq).tabIndex = -1;
    focusSq = sq;
    n.tabIndex = 0;
    if (move) n.focus({ preventScroll: true });
  }

  function select(sq) { selected = sq; decorate(); }

  function animate(move) {
    const n = pieceEls.get(move.from);
    if (!n) return rebuildPieces();
    const capSq = move.flags.includes('e') ? move.to[0] + move.from[1] : move.to;
    const victim = move.captured ? pieceEls.get(capSq) : null;
    if (victim) { pieceEls.delete(capSq); victim.classList.add('dying'); setTimeout(() => victim.remove(), 300); }
    pieceEls.delete(move.from);
    pieceEls.set(move.to, n);
    place(n, move.to);
    n.style.zIndex = 3;
    setTimeout(() => { n.style.zIndex = ''; }, 280);
    if (move.flags.includes('k') || move.flags.includes('q')) {
      const r = move.from[1];
      const [rf, rt] = move.flags.includes('k') ? ['h' + r, 'f' + r] : ['a' + r, 'd' + r];
      const rook = pieceEls.get(rf);
      if (rook) { pieceEls.delete(rf); pieceEls.set(rt, rook); place(rook, rt); }
    }
    if (move.promotion) setTimeout(() => { n.dataset.p = move.color + move.promotion; n.style.backgroundImage = `url(${pieceUrl(move.color, move.promotion, base)})`; n.classList.add('born'); }, 200);
  }

  function askPromotion(color) {
    return new Promise((resolve) => {
      const prev = document.activeElement;
      const close = (piece) => {
        promoEl.hidden = true;
        promoOpen = null;
        decorate();
        if (prev && squaresEl.contains(prev)) prev.focus({ preventScroll: true });
        resolve(piece);
      };
      promoOpen = close;
      promoEl.innerHTML = '';
      const row = el('div', 'bv-promo-row');
      for (const t of ['q', 'r', 'b', 'n']) {
        const b = document.createElement('button');
        b.type = 'button';
        b.dataset.piece = t;
        b.setAttribute('aria-label', `Promote to ${NAMES[t]}`);
        b.innerHTML = `<img src="${pieceUrl(color, t, base)}" alt="">`;
        b.onclick = (ev) => { ev.stopPropagation(); close(t); };
        row.append(b);
      }
      promoEl.append(row);
      // Backdrop closes on a fresh pointerdown (not click: the tap that opened
      // the picker would otherwise land its click on the backdrop).
      promoEl.onpointerdown = (ev) => { ev.stopPropagation(); if (ev.target === promoEl) close(null); };
      promoEl.onclick = (ev) => ev.stopPropagation();
      promoEl.onkeydown = (ev) => {
        if (ev.key === 'Escape') { ev.preventDefault(); ev.stopPropagation(); close(null); }
        else if (ev.key === 'Tab') {
          const first = row.firstElementChild, last = row.lastElementChild;
          if (ev.shiftKey && document.activeElement === first) { ev.preventDefault(); last.focus(); }
          else if (!ev.shiftKey && document.activeElement === last) { ev.preventDefault(); first.focus(); }
        } else if (DIRS[ev.key]) {
          ev.preventDefault();
          const btns = [...row.children], i = btns.indexOf(document.activeElement);
          btns[(i + (DIRS[ev.key][0] || DIRS[ev.key][1]) + 4) % 4].focus();
        }
      };
      promoEl.hidden = false;
      row.firstElementChild.focus();
    });
  }

  async function attempt(from, to) {
    const opts2 = movesFrom(from).filter((m) => m.to === to);
    if (!opts2.length) return;
    let promotion;
    if (opts2[0].promotion) {
      promotion = await askPromotion(opts2[0].color);
      if (!promotion) { select(null); return; }
    }
    selected = null;
    decorate();
    onMove(from, to, promotion);
  }

  function squareAt(ev) {
    const r = boardEl.getBoundingClientRect();
    const x = Math.floor(((ev.clientX - r.left) / r.width) * 8);
    const y = Math.floor(((ev.clientY - r.top) / r.height) * 8);
    return x < 0 || x > 7 || y < 0 || y > 7 ? null : xyToSq(x, y);
  }

  // Keyboard: roving tab stop, arrows move focus, Enter/Space (native click) act.
  squaresEl.addEventListener('focusin', (ev) => { const sq = ev.target.dataset?.sq; if (sq) setFocus(sq, false); });
  squaresEl.addEventListener('keydown', (ev) => {
    const sq = ev.target.dataset?.sq;
    if (!sq || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    if (DIRS[ev.key]) {
      ev.preventDefault();
      const { x, y } = sqToXY(sq), d = DIRS[ev.key];
      setFocus(xyToSq(Math.min(7, Math.max(0, x + d[0])), Math.min(7, Math.max(0, y + d[1]))));
    } else if (ev.key === 'Escape' && selected) {
      ev.preventDefault();
      select(null);
    }
  });
  squaresEl.addEventListener('click', (ev) => {
    const sq = ev.target.closest?.('.sq')?.dataset.sq;
    // Pointer clicks are handled via pointer events; only keyboard/AT clicks (detail 0) here.
    if (ev.pointerType || ev.detail !== 0 || !sq || drag || !canMove()) return;
    if (selected && isTarget(selected, sq)) attempt(selected, sq);
    else select(selected !== sq && game.get(sq)?.color === movable ? sq : null);
  });

  // Pointer: tap-tap or drag.
  boardEl.addEventListener('pointerdown', (ev) => {
    if (drag || ev.isPrimary === false || !canMove()) return;
    const sq = squareAt(ev);
    if (!sq) return;
    if (selected && isTarget(selected, sq)) { ev.preventDefault(); attempt(selected, sq); return; }
    const p = game.get(sq);
    if (p && p.color === movable) {
      const wasSelected = selected === sq;
      select(sq);
      drag = { id: ev.pointerId, from: sq, el: pieceEls.get(sq), wasSelected, moved: false, x: ev.clientX, y: ev.clientY };
      try { boardEl.setPointerCapture(ev.pointerId); } catch { /* synthetic events */ }
      ev.preventDefault();
    } else select(null);
  });
  boardEl.addEventListener('pointermove', (ev) => {
    if (!drag || ev.pointerId !== drag.id || !drag.el) return;
    if (!drag.moved && Math.hypot(ev.clientX - drag.x, ev.clientY - drag.y) < 4) return;
    if (!drag.moved) {
      drag.moved = true;
      ghost.style.backgroundImage = drag.el.style.backgroundImage;
      ghost.style.display = drag.el.hidden ? 'none' : 'block';
      drag.el.classList.add('dragging');
    }
    const r = boardEl.getBoundingClientRect();
    ghost.style.left = `${ev.clientX - r.left}px`;
    ghost.style.top = `${ev.clientY - r.top}px`;
    const sq = squareAt(ev);
    for (const [s, b] of squareEls) b.classList.toggle('hover', s === sq && isTarget(drag.from, sq));
  });
  function endDrag(ev, cancelled) {
    if (!drag || ev.pointerId !== drag.id) return;
    const d = drag;
    drag = null;
    ghost.style.display = 'none';
    d.el?.classList.remove('dragging');
    for (const b of squareEls.values()) b.classList.remove('hover');
    if (cancelled || !d.moved) { if (!d.moved && d.wasSelected) select(null); return; }
    const to = squareAt(ev);
    if (to && isTarget(d.from, to)) attempt(d.from, to);
  }
  boardEl.addEventListener('pointerup', (ev) => endDrag(ev, false));
  boardEl.addEventListener('pointercancel', (ev) => endDrag(ev, true));

  buildSquares();
  rebuildPieces();
  decorate();

  return {
    get element() { return boardEl; },
    fen: () => game.fen(),
    turn: () => game.turn(),
    setPosition(fen, last = null) {
      if (promoOpen) promoOpen(null);
      game = new Chess(fen);
      lastMove = last ? { from: last.from ?? last.slice(0, 2), to: last.to ?? last.slice(2, 4) } : null;
      selected = null;
      rebuildPieces();
      decorate();
    },
    playMove(mv) {
      const m = typeof mv === 'string' ? { from: mv.slice(0, 2), to: mv.slice(2, 4), promotion: mv[4] } : mv;
      const move = game.move(m); // throws if illegal (chess.js 1.0)
      lastMove = { from: move.from, to: move.to };
      selected = null;
      animate(move);
      decorate();
      return move;
    },
    setOrientation(c) {
      orientation = c === 'b' ? 'b' : 'w';
      buildSquares();
      rebuildPieces();
      decorate();
    },
    orientation: () => orientation,
    setMovable(c) { movable = c === 'w' || c === 'b' ? c : null; if (!movable) selected = null; decorate(); },
    setHint(squares) { hint = squares ? [...squares] : []; decorate(); },
    flash(squares, kind) {
      for (const sq of squares) {
        const b = squareEls.get(sq);
        if (!b) continue;
        b.classList.remove('flash-good', 'flash-bad');
        void b.offsetWidth;
        b.classList.add(`flash-${kind}`);
        setTimeout(() => b.classList.remove(`flash-${kind}`), 700);
      }
    },
    setOnMove(fn) { onMove = fn; },
    focus() { setFocus(focusSq); },
    focusSquare(sq) { setFocus(sq); },
    destroy() { root.innerHTML = ''; },
  };
}
