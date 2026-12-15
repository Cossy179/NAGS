// NAGS Contracts: optional objectives layered on a normal casual game.
// Pure module: no DOM, no chess.js import, no network. Every verdict is a pure
// function of the verbose move history, the human colour, the game result and
// the current FEN, so undo/new game need no extra bookkeeping.

const freeze = (c) => Object.freeze({ ...c, rules: Object.freeze(c.rules) });

export const CONTRACTS = Object.freeze([
  freeze({ id: 'promotion', title: 'Promotion Clause', short: 'Promote, then win',
    objective: 'Promote a pawn, then win.',
    brief: 'Win the game after promoting at least one of your pawns.',
    rules: ['Promote a pawn at least once (to any piece).', 'Then win the game.',
      'Fails if you run out of pawns before promoting.'] }),
  freeze({ id: 'bishop-pair', title: 'Bishop Pair Bond', short: 'Keep both bishops',
    objective: 'Win with both bishops still on the board.',
    brief: 'Win with both of your starting bishops still on the board.',
    rules: ['Neither of your bishops may ever be captured.', 'Win the game.',
      'Fails the moment one of your bishops is taken.'] }),
  freeze({ id: 'long-castle', title: 'Long Castle', short: 'Castle queenside, then win',
    objective: 'Castle queenside, then win.',
    brief: 'Castle queenside (O-O-O) during the game and win.',
    rules: ['Castle queenside at least once.', 'Win the game.',
      'Fails if you castle kingside, move your king first, or lose the queenside rook\'s castling right.'] }),
  freeze({ id: 'knight-finish', title: "Knight's Finish", short: 'Mate with a knight',
    objective: 'Checkmate with a knight.',
    brief: 'Win by checkmate, with the mating move played by one of your knights.',
    rules: ['Your final, checkmating move must be a knight move.', 'Any other way of winning fails the contract.'] }),
  freeze({ id: 'clean-sheet', title: 'Clean Sheet', short: 'Never lose a queen',
    objective: 'Win without losing a queen.',
    brief: 'Win without any of your queens ever being captured.',
    rules: ['None of your queens (including promoted ones) may be captured.', 'Win the game.',
      'Trading queens counts as losing yours.'] }),
  freeze({ id: 'under-30', title: 'Under 30', short: 'Win in 30 moves',
    objective: 'Win within 30 of your moves.',
    brief: 'Win the game within 30 of your own moves.',
    rules: ['Deliver the win on or before your 30th move.', 'Fails once you have played 30 moves without winning.'] }),
]);

export function contractById(id) {
  return CONTRACTS.find((c) => c.id === id);
}

const DAY_MS = 86400000;
export function dayKey(date = new Date()) {
  return new Date(date).toISOString().slice(0, 10); // UTC YYYY-MM-DD
}
export function dailyContract(date = new Date()) {
  const day = Math.floor(new Date(date).getTime() / DAY_MS); // days since epoch, UTC
  return CONTRACTS[((day % CONTRACTS.length) + CONTRACTS.length) % CONTRACTS.length];
}

// FEN helpers (no chess.js needed)
function pieceCount(fen, ch) {
  const board = String(fen || '').split(' ')[0];
  let n = 0;
  for (const c of board) if (c === ch) n++;
  return n;
}

const verdict = (state, progress, reason = '') => ({ state, progress, reason });

const RESULT_FAIL = {
  draw: 'The game was drawn. A contract needs a win.',
  loss: 'You lost the game. A contract needs a win.',
};

// Objective checks: each returns { failed?: reason, met: bool, progress }
const CHECKS = {
  promotion({ mine, human, fen }) {
    const promo = mine.find((m) => m.promotion);
    if (promo) return { met: true, progress: `Promoted (${promo.san}). Now win the game.` };
    if (fen && pieceCount(fen, human === 'w' ? 'P' : 'p') === 0)
      return { failed: 'You have no pawns left to promote.', progress: 'No pawns left.' };
    return { met: false, progress: 'Not promoted yet.', missing: 'You won, but never promoted a pawn.' };
  },
  'bishop-pair'({ theirs }) {
    const lost = theirs.find((m) => m.captured === 'b');
    if (lost) return { failed: `Your bishop was captured (${lost.san}).`, progress: 'A bishop was lost.' };
    return { met: true, progress: 'Both bishops alive.' };
  },
  'long-castle'({ mine, theirs, human }) {
    const rookSq = human === 'w' ? 'a1' : 'a8';
    for (const m of [...mine, ...theirs].sort((a, b) => a.ply - b.ply)) {
      const isMine = m.color === human;
      if (isMine && m.flags.includes('q')) return { met: true, progress: `Castled queenside (${m.san}). Now win.` };
      if (isMine && m.flags.includes('k')) return { failed: `You castled kingside (${m.san}).`, progress: 'Castled kingside.' };
      if (isMine && m.piece === 'k') return { failed: `Your king moved (${m.san}) before castling queenside.`, progress: 'King moved.' };
      if (isMine && m.piece === 'r' && m.from === rookSq) return { failed: `Your queenside rook moved (${m.san}).`, progress: 'Rook moved.' };
      if (!isMine && m.to === rookSq && m.captured === 'r') return { failed: `Your queenside rook was captured (${m.san}).`, progress: 'Rook lost.' };
    }
    return { met: false, progress: 'Not castled yet.', missing: 'You won, but never castled queenside.' };
  },
  'knight-finish'({ moves, human, result }) {
    const last = moves[moves.length - 1];
    if (result === 'win') {
      if (last && last.color === human && last.piece === 'n' && last.san.endsWith('#'))
        return { met: true, progress: `Knight mate (${last.san}).` };
      return { met: false, missing: last && last.san.endsWith('#')
        ? `You mated with ${last.san}, not with a knight.` : 'You won, but not by a knight checkmate.' };
    }
    return { met: false, progress: 'Mate must come from a knight.' };
  },
  'clean-sheet'({ theirs }) {
    const lost = theirs.find((m) => m.captured === 'q');
    if (lost) return { failed: `Your queen was captured (${lost.san}).`, progress: 'Queen lost.' };
    return { met: true, progress: 'Queen safe.' };
  },
  'under-30'({ mine, result }) {
    const n = mine.length;
    if (result === 'win') return n <= 30 ? { met: true, progress: `Won in ${n} moves.` }
      : { met: false, missing: `You won in ${n} moves, more than 30.` };
    if (n >= 30) return { failed: `You played ${n} moves without winning.`, progress: `${n}/30 moves.` };
    return { met: true, progress: `${n}/30 moves used.` };
  },
};

export function evaluate(contract, { moves = [], human = 'w', result = null, fen = '' } = {}) {
  const c = typeof contract === 'string' ? contractById(contract) : contract;
  if (!c || !CHECKS[c.id]) return verdict('failed', '', 'Unknown contract.');
  const list = moves.map((m, ply) => ({ ...m, ply, flags: m.flags || '' }));
  const mine = list.filter((m) => m.color === human);
  const theirs = list.filter((m) => m.color !== human);
  const r = CHECKS[c.id]({ moves: list, mine, theirs, human, result, fen });
  if (r.failed) return verdict('failed', r.progress || '', r.failed);
  if (result === 'win') {
    return r.met ? verdict('success', r.progress, 'Objective met and game won.')
      : verdict('failed', r.progress || '', r.missing || 'Objective not met.');
  }
  if (result) return verdict('failed', r.progress || '', RESULT_FAIL[result] || 'The game did not end in a win.');
  return verdict(r.met ? 'met' : 'open', r.progress || '');
}

// Local completions: nags.contracts.completions only.
export const STORAGE_KEY = 'nags.contracts.completions';
const defaultStorage = () => { try { return globalThis.localStorage || null; } catch { return null; } };

export function loadCompletions(storage = defaultStorage()) {
  const empty = { contracts: {}, daily: {} };
  try {
    const raw = storage && storage.getItem(STORAGE_KEY);
    if (!raw) return empty;
    const data = JSON.parse(raw);
    return { contracts: data.contracts || {}, daily: data.daily || {} };
  } catch { return empty; }
}

// dayKey: UTC day 'YYYY-MM-DD'. opts.daily: true when this was the daily contract.
export function recordCompletion(id, day = dayKey(), storage = defaultStorage(), opts = {}) {
  if (!contractById(id)) return false;
  const data = loadCompletions(storage);
  const entry = data.contracts[id] || { count: 0, first: day, last: day };
  entry.count += 1; entry.last = day;
  data.contracts[id] = entry;
  if (opts.daily) data.daily[day] = id;
  try { storage.setItem(STORAGE_KEY, JSON.stringify(data)); return true; } catch { return false; }
}
