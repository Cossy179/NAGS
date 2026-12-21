// Puzzle page. The top half is pure logic (no DOM, chess.js injected) so it can
// be tested in Node; the bottom half wires it to puzzles.html.
// Never touches rated state: only localStorage keys under `nags.puzzles.`.

export const CHESS_URL = './vendor/chess-1.0.0/chess.js';
export const DIFFICULTIES = ['easy', 'medium', 'hard', 'expert'];
export const STORAGE_KEY = 'nags.puzzles.progress';

const uciOf = (m) => m.from + m.to + (m.promotion ?? '');
const parseUci = (u) => ({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] || undefined });

// ---------------------------------------------------------------- state machine
// Lichess format: puzzle.fen is before the opponent's move moves[0]; the solver
// plays moves[1], moves[3], ... and the opponent replies with the even ones.
export function createPuzzle(Chess, puzzle) {
  const moves = puzzle.moves;
  let game, ply, status, failed = false, hintLevel = 0;

  function reset() {
    game = new Chess(puzzle.fen);
    ply = 0;
    status = 'intro'; // intro -> solving -> solved
    hintLevel = 0;
  }
  reset();
  const solver = new Chess(puzzle.fen).turn() === 'w' ? 'b' : 'w';

  const api = {
    puzzle,
    solver,
    get status() { return status; },
    get failed() { return failed; },
    get ply() { return ply; },
    fen: () => game.fen(),
    lastMove: () => game.history({ verbose: true }).at(-1) ?? null,
    expected: () => (status === 'solving' ? moves[ply] : null),
    // Applies the opponent's first move. Returns the verbose move.
    start() {
      if (status !== 'intro') return null;
      const m = game.move(parseUci(moves[0]));
      ply = 1;
      status = 'solving';
      return m;
    },
    // Solver attempts a move. Returns { result: 'illegal'|'wrong'|'correct'|'solved', move?, reply? }.
    // On 'wrong' the position is unchanged and the puzzle is marked failed.
    play(uci) {
      if (status !== 'solving') return { result: 'illegal' };
      const want = moves[ply];
      let move;
      try { move = game.move(parseUci(uci)); } catch { move = null; }
      if (!move) return { result: 'illegal' };
      const got = uciOf(move);
      const isLast = ply === moves.length - 1;
      // Lichess rule: any move that mates is accepted where the expected move mates.
      const altMate = got !== want && game.isCheckmate() && (() => {
        const g = new Chess(puzzle.fen);
        for (let i = 0; i <= ply; i++) g.move(parseUci(moves[i]));
        return g.isCheckmate();
      })();
      if (got !== want && !altMate) {
        game.undo();
        failed = true;
        hintLevel = 0;
        return { result: 'wrong', move };
      }
      hintLevel = 0;
      if (isLast || altMate) { ply = moves.length; status = 'solved'; return { result: 'solved', move }; }
      const reply = game.move(parseUci(moves[ply + 1]));
      ply += 2;
      return { result: 'correct', move, reply };
    },
    // Hint: first call returns the from-square, second the target too.
    hint() {
      if (status !== 'solving') return [];
      hintLevel = Math.min(2, hintLevel + 1);
      failed = true; // a hinted solve does not count as clean
      const m = moves[ply];
      return hintLevel === 1 ? [m.slice(0, 2)] : [m.slice(0, 2), m.slice(2, 4)];
    },
    // Remaining solution moves from the current position (solver and replies).
    solution: () => moves.slice(Math.max(ply, 1)),
    // Plays out the rest of the solution; marks failed.
    reveal() {
      if (status === 'intro') api.start();
      const played = [];
      while (ply < moves.length) played.push(game.move(parseUci(moves[ply++])));
      status = 'solved';
      failed = true;
      return played;
    },
    // Back to the start (opponent's move not yet played). `failed` sticks.
    reset,
  };
  return api;
}

// ---------------------------------------------------------------- selection
export function utcDayKey(date = new Date()) {
  return date.toISOString().slice(0, 10);
}

// Same puzzle for everyone on a UTC day. Walks the list with a stride coprime
// to its length so consecutive days differ and all puzzles come round.
export function dailyIndex(count, date = new Date()) {
  if (!count) return -1;
  const day = Math.floor(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()) / 86400000);
  let stride = 37;
  while (gcd(stride, count) !== 1) stride++;
  return ((day * stride) % count + count) % count;
}
function gcd(a, b) { return b ? gcd(b, a % b) : a; }
export function dailyPuzzle(puzzles, date = new Date()) {
  return puzzles[dailyIndex(puzzles.length, date)] ?? null;
}

export function themeList(puzzles) {
  const n = new Map();
  for (const p of puzzles) for (const t of p.themes) n.set(t, (n.get(t) ?? 0) + 1);
  return [...n].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).map(([t, c]) => ({ theme: t, count: c }));
}

export function filterPuzzles(puzzles, { difficulty = '', theme = '' } = {}) {
  return puzzles.filter((p) => (!difficulty || p.difficulty === difficulty) && (!theme || p.themes.includes(theme)));
}

// Next puzzle in the filtered list after `currentId`, preferring unsolved ones.
export function nextPuzzle(list, currentId, progress) {
  if (!list.length) return null;
  const i = list.findIndex((p) => p.id === currentId);
  for (let k = 1; k <= list.length; k++) {
    const p = list[(i + k) % list.length];
    if (!progress?.solved?.[p.id]) return p;
  }
  return list[(i + 1) % list.length];
}

export function themeLabel(t) {
  return t.replace(/([a-z])([A-Z0-9])/g, '$1 $2').replace(/^./, (c) => c.toUpperCase());
}

// ---------------------------------------------------------------- routing
// '#daily' | '#<id>' | '' -> { daily: bool, id: string|null }
export function parseRoute(hash) {
  const h = decodeURIComponent((hash || '').replace(/^#/, ''));
  if (h === 'daily') return { daily: true, id: null };
  return { daily: false, id: /^[A-Za-z0-9_-]{1,40}$/.test(h) ? h : null };
}

// ---------------------------------------------------------------- progress
// { solved: {id: 'clean'|'assisted'}, failed: {id: true}, revealed: {id: true}, streak, best,
//   daily: {dayKey: true} (solved by playing), dailyRevealed: {dayKey: true} }
export function emptyProgress() {
  return { solved: {}, failed: {}, revealed: {}, streak: 0, best: 0, daily: {}, dailyRevealed: {} };
}

export function safeStorage(storage) {
  try {
    const s = storage ?? globalThis.localStorage;
    const k = 'nags.puzzles.probe';
    s.setItem(k, '1');
    s.removeItem(k);
    return s;
  } catch { return null; }
}

export function loadProgress(storage) {
  const p = emptyProgress();
  try {
    const raw = storage?.getItem(STORAGE_KEY);
    if (!raw) return p;
    const v = JSON.parse(raw);
    for (const k of ['solved', 'failed', 'revealed', 'daily', 'dailyRevealed']) if (v[k] && typeof v[k] === 'object') p[k] = v[k];
    p.streak = Number.isFinite(v.streak) ? v.streak : 0;
    p.best = Number.isFinite(v.best) ? v.best : 0;
  } catch { /* corrupt or unavailable */ }
  return p;
}

export function saveProgress(progress, storage) {
  if (!storage) return false;
  try { storage.setItem(STORAGE_KEY, JSON.stringify(progress)); return true; } catch { return false; }
}

// Apply one event to the latest shared record. A tab may have been asleep
// since before another tab solved this puzzle or grew the clean streak.
// A solve is final: a later miss, assisted finish or reveal changes nothing.
export function saveAttempt(storage, fallback, id, event) {
  const latest = storage ? loadProgress(storage) : fallback;
  if (latest.solved[id] && !event.clean) return latest;
  if (event.wrong && latest.failed[id]) return latest;
  const next = event.wrong ? { ...latest, failed:{...latest.failed,[id]:true}, streak:0 }
    : recordResult(latest,id,event);
  saveProgress(next,storage);
  return next;
}

export function updateAttempt(storage, fallback, id, event, done) {
  const apply = () => done(saveAttempt(storage,fallback,id,event));
  if (storage && globalThis.navigator?.locks) {
    navigator.locks.request(STORAGE_KEY, apply).catch(apply);
  } else apply();
}

// Records the end of one puzzle attempt. clean = solved without mistakes/hints.
// revealed = the solution was shown: tracked separately, never counted as a solve.
export function recordResult(progress, id, { clean, revealed = false, dailyKey = null }) {
  const p = { ...emptyProgress(), ...structuredClone(progress) };
  if (revealed) {
    p.revealed[id] = true;
    p.failed[id] = true;
    p.streak = 0;
    if (dailyKey) p.dailyRevealed[dailyKey] = true;
    return p;
  }
  if (clean) {
    if (!p.solved[id]) p.streak += 1;
    p.solved[id] = 'clean';
    delete p.failed[id];
  } else {
    if (p.solved[id] !== 'clean') p.solved[id] = 'assisted';
    p.failed[id] = true;
    p.streak = 0;
  }
  p.best = Math.max(p.best, p.streak);
  if (dailyKey) p.daily[dailyKey] = true;
  return p;
}

// ---------------------------------------------------------------- DOM
if (typeof document !== 'undefined' && document.getElementById('puzzleApp')) {
  init().catch((err) => {
    console.error(err);
    const s = document.getElementById('status');
    if (s) s.textContent = 'Could not load puzzles. Check your connection and reload.';
  });
}

async function init() {
  const $ = (id) => document.getElementById(id);
  const [{ Chess }, { createBoard }, data] = await Promise.all([
    import(CHESS_URL),
    import('./board-view.js'),
    fetch('data/puzzles.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
  ]);
  const all = data.puzzles;
  const byId = new Map(all.map((p) => [p.id, p]));
  const { restoreProgress, track } = await import('./platform.js');
  const storage = safeStorage(await restoreProgress());
  let progress = loadProgress(storage);
  let current = null, state = null, isDaily = false, busy = 0;
  const timers = new Set();
  const later = (fn, ms) => { const t = setTimeout(() => { timers.delete(t); fn(); }, ms); timers.add(t); };
  const clearTimers = () => { for (const t of timers) clearTimeout(t); timers.clear(); };

  if (!storage) $('storageNote').hidden = false;

  const board = createBoard($('board'), { Chess, label: 'Puzzle board', onMove });

  // Filters
  const diffSel = $('difficulty'), themeSel = $('theme');
  for (const { theme, count } of themeList(all)) themeSel.add(new Option(`${themeLabel(theme)} (${count})`, theme));
  const filters = () => ({ difficulty: diffSel.value, theme: themeSel.value });
  const filtered = () => { const l = filterPuzzles(all, filters()); return l.length ? l : all; };
  for (const s of [diffSel, themeSel]) s.addEventListener('change', () => {
    const list = filterPuzzles(all, filters());
    $('filterCount').textContent = list.length ? `${list.length} puzzle${list.length === 1 ? '' : 's'}` : 'No puzzles match: showing all';
    if (current && list.some((p) => p.id === current.id)) return;
    go(nextPuzzle(filtered(), current?.id, progress));
  });
  $('filterCount').textContent = `${all.length} puzzles`;

  function setStatus(text, kind = '') {
    const s = $('status');
    s.textContent = text;
    s.dataset.kind = kind;
  }
  function renderStats() {
    const solved = Object.keys(progress.solved).length;
    $('stats').textContent = `Solved ${solved}/${all.length} · Streak ${progress.streak} · Best ${progress.best}`;
    const today = utcDayKey();
    $('dailyLink').classList.toggle('done', !!progress.daily[today]);
    $('dailyLink').textContent = progress.daily[today] ? 'Daily puzzle · solved'
      : progress.dailyRevealed?.[today] ? 'Daily puzzle (solution seen)' : 'Daily puzzle';
    const seen = Object.keys(progress.revealed ?? {}).filter((id) => !progress.solved[id]).length;
    if (seen) $('stats').textContent += ` · Solutions seen ${seen}`;
  }
  function save(event) {
    updateAttempt(storage,progress,current.id,event, next => { progress = next; renderStats(); });
  }
  window.addEventListener('storage', event => {
    if (storage && event.key?.endsWith('.puzzles.progress')) {
      progress = loadProgress(storage);
      renderStats();
    }
  });

  function buttons() {
    const solving = state?.status === 'solving';
    $('hintBtn').disabled = !solving;
    $('solutionBtn').disabled = !solving;
    $('retryBtn').disabled = !state || state.status === 'intro';
  }

  function go(p) {
    if (!p) return;
    const h = `#${p.id}`;
    if (location.hash !== h) location.hash = h; // hashchange loads it
    else load(p, false);
  }

  function load(p, daily) {
    // Cancelled timers never release their busy count, so reset it with them.
    clearTimers();
    busy = 0;
    current = p;
    isDaily = daily;
    state = createPuzzle(Chess, p);
    board.setMovable(null);
    board.setHint([]);
    board.setOrientation(state.solver);
    board.setPosition(p.fen);
    $('title').textContent = daily ? `Daily puzzle · ${utcDayKey()}` : 'Puzzle';
    $('meta').textContent = `Rating ${p.rating} · ${p.difficulty[0].toUpperCase() + p.difficulty.slice(1)}${p.themes.length ? ' · ' + p.themes.slice(0, 3).map(themeLabel).join(', ') : ''}`;
    const src = $('source');
    if (p.url) { src.href = p.url; src.hidden = false; } else src.hidden = true;
    const prev = progress.solved[p.id];
    const note = prev ? ` · already solved${prev === 'clean' ? '' : ' (with help)'}` : progress.revealed?.[p.id] ? ' · solution seen before' : '';
    setStatus(`You play ${state.solver === 'w' ? 'White' : 'Black'}${note}`);
    $('turn').dataset.color = state.solver;
    buttons();
    later(() => {
      const m = state.start();
      board.playMove(m);
      board.setMovable(state.solver);
      setStatus(`Your move: find the best move for ${state.solver === 'w' ? 'White' : 'Black'}.`);
      buttons();
    }, 600);
  }

  function finish() {
    board.setMovable(null);
    const clean = !state.failed;
    track('puzzle');
    save({ clean, dailyKey: isDaily ? utcDayKey() : null });
    setStatus(clean ? 'Solved! Well played.' : 'Solved (with help).', 'good');
    buttons();
    $('nextBtn').focus({ preventScroll: true });
  }

  function onMove(from, to, promotion) {
    if (!state || state.status !== 'solving' || busy) return;
    const uci = from + to + (promotion ?? '');
    const before = state.fen();
    const r = state.play(uci);
    if (r.result === 'illegal') return;
    board.setHint([]);
    if (r.result === 'wrong') {
      busy++;
      board.setMovable(null);
      board.playMove(r.move);
      board.flash([r.move.to], 'bad');
      setStatus('Not quite. Try again.', 'bad');
      save({ wrong:true });
      later(() => {
        busy--;
        board.setPosition(before, state.lastMove());
        board.setMovable(state.solver);
        buttons();
      }, 650);
      return;
    }
    board.playMove(r.move);
    board.flash([r.move.to], 'good');
    if (r.result === 'solved') return finish();
    setStatus('Correct! Keep going.', 'good');
    board.setMovable(null);
    busy++;
    later(() => {
      busy--;
      board.playMove(r.reply);
      board.setMovable(state.solver);
      setStatus('Your move.', '');
      buttons();
    }, 450);
  }

  $('hintBtn').onclick = () => {
    const sq = state?.hint() ?? [];
    board.setHint(sq);
    setStatus(sq.length === 1 ? `Hint: move the piece on ${sq[0]}.` : `Hint: ${sq[0]} to ${sq[1]}.`);
  };
  $('retryBtn').onclick = () => load(current, isDaily);
  $('nextBtn').onclick = () => { isDaily = false; go(nextPuzzle(filtered(), current?.id, progress)); };
  $('solutionBtn').onclick = () => {
    if (!state || state.status !== 'solving') return;
    board.setMovable(null);
    board.setHint([]);
    const moves = state.reveal();
    moves.forEach((m, i) => later(() => board.playMove(m), 500 * i));
    later(() => {
      save({ clean: false, revealed: true, dailyKey: isDaily ? utcDayKey() : null });
      setStatus(`Solution shown (not counted as solved): ${moves.map((m) => m.san).join(' ')}`, 'bad');
      buttons();
    }, 500 * moves.length);
  };

  function route() {
    const r = parseRoute(location.hash);
    if (r.daily) return load(dailyPuzzle(all, new Date()), true);
    const p = (r.id && byId.get(r.id)) || null;
    if (p) return load(p, false);
    if (r.id) setStatus('Puzzle not found; showing another.');
    const first = nextPuzzle(filtered(), null, progress) ?? all[0];
    history.replaceState(null, '', `#${first.id}`);
    load(first, false);
  }
  addEventListener('hashchange', route);
  renderStats();
  route();
}
