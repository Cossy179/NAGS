// Casual bot presets for play.html?bot=<id>. Pure module: no DOM, no chess.js.
//
// Each preset is a bounded engine search (searchPlan) plus a controlled choice
// among the engine's MultiPV candidates (pickMove). Weak levels do not just
// think less: they choose among worse moves with a softmax over centipawn
// loss, cap how bad a "normal" choice may be, and at the bottom sometimes play
// a random legal move or overlook a capture. All randomness comes from the rng
// passed in (makeRng(seed)), so a seeded game is reproducible.
//
// Ratings are estimates until measured against reference opponents
// (docs/bot-calibration.md). Max is the engine without deliberate weakening
// at a short browser think time; it makes no Elo claim.

const freeze = (o) => Object.freeze(o);

export const BOTS = Object.freeze([
  freeze({
    id: 'b200', name: 'Pawnstorm', elo: 200, label: '~200 (est.)',
    blurb: 'Just learning. Grabs pieces, forgets about threats.',
    search: freeze({ multipv: 10, depth: 1, nodes: 2000, movetime: 200 }),
    select: freeze({ temperature: 300, maxLoss: 1200, randomMove: 0.35, missCapture: 0.5 }),
  }),
  freeze({
    id: 'b600', name: 'Rookie Rook', elo: 600, label: '~600 (est.)',
    blurb: 'Knows the rules and some tactics, but drops material.',
    search: freeze({ multipv: 8, depth: 2, nodes: 5000, movetime: 250 }),
    select: freeze({ temperature: 140, maxLoss: 600, randomMove: 0.12, missCapture: 0.2 }),
  }),
  freeze({
    id: 'b1000', name: 'Clubhouse Knight', elo: 1000, label: '~1000 (est.)',
    blurb: 'Solid casual player. Punishes big mistakes.',
    search: freeze({ multipv: 6, depth: 3, nodes: 20000, movetime: 300 }),
    select: freeze({ temperature: 60, maxLoss: 250, randomMove: 0.03, missCapture: 0 }),
  }),
  freeze({
    id: 'b1500', name: 'Tournament Bishop', elo: 1500, label: '~1500 (est.)',
    blurb: 'Tactically alert, occasional inaccuracy.',
    search: freeze({ multipv: 4, depth: 6, nodes: 150000, movetime: 600 }),
    select: freeze({ temperature: 18, maxLoss: 90, randomMove: 0, missCapture: 0 }),
  }),
  freeze({
    id: 'max', name: 'NAGS Max', elo: null, label: 'Full strength',
    blurb: 'Full engine strength at a short browser think time.',
    search: freeze({ multipv: 1, depth: 0, nodes: 0, movetime: 2500 }),
    select: freeze({ temperature: 0, maxLoss: 0, randomMove: 0, missCapture: 0 }),
  }),
]);

export const DEFAULT_BOT = 'b1000';

export function botById(id) {
  return BOTS.find((b) => b.id === id);
}

// UCI for one engine move of this preset, sent before `position …`.
export function searchPlan(bot) {
  const s = bot.search;
  const go = ['go'];
  if (s.depth > 0) go.push('depth', s.depth);
  if (s.nodes > 0) go.push('nodes', s.nodes);
  if (s.movetime > 0) go.push('movetime', s.movetime);
  return { setoptions: [`setoption name MultiPV value ${s.multipv}`], go: go.join(' ') };
}

// Mulberry32: tiny deterministic PRNG returning [0, 1).
export function makeRng(seed) {
  let a = (Number(seed) >>> 0) || 0x9e3779b9;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const MATE = 100000;
// Mate scores become huge cp values: faster mates better, slower mated better.
function scoreOf(line) {
  if (line.mate != null && Number.isFinite(+line.mate)) {
    const m = +line.mate;
    return m > 0 ? MATE - m : m < 0 ? -MATE - m : -MATE;
  }
  const cp = +line.cp;
  return Number.isFinite(cp) ? cp : null;
}

const norm = (m) => String(m ?? '').trim().toLowerCase();
const pick = (arr, rng) => arr[Math.min(arr.length - 1, Math.floor(rng() * arr.length))];

// Choose the move to play. Always returns a member of `legal`, or null when
// `legal` is empty. Lines whose move is not legal here (stale replies, odd pvs)
// are ignored.
export function pickMove(bot, lines, legal, rng = Math.random) {
  if (!Array.isArray(legal) || legal.length === 0) return null;
  const legalSet = new Map(legal.map((m) => [norm(m), m]));
  // Engine may omit the promotion piece in odd cases: map e7e8 → e7e8q.
  const resolve = (m) => legalSet.get(m) ?? legalSet.get(m + 'q');

  const seen = new Set();
  const cands = [];
  const sorted = (Array.isArray(lines) ? lines : [])
    .filter((l) => l && typeof l === 'object')
    .slice()
    .sort((a, b) => (+a.rank || 99) - (+b.rank || 99));
  for (const l of sorted) {
    const mv = resolve(norm(l.move));
    const sc = scoreOf(l);
    if (!mv || sc == null || seen.has(mv)) continue;
    seen.add(mv);
    cands.push({ move: mv, score: sc });
  }
  if (legal.length === 1) return legal[0];
  const sel = bot?.select ?? {};
  if (cands.length === 0) return pick(legal, rng);
  // Max (or any temperature 0): the engine's top legal line.
  if (!(sel.temperature > 0)) return cands[0].move;

  // Always consume the same number of rng draws per call for stable replay.
  const rRandom = rng(), rMiss = rng(), rSoft = rng(), rIdx = rng();

  if (rRandom < (sel.randomMove || 0)) {
    return legal[Math.min(legal.length - 1, Math.floor(rIdx * legal.length))];
  }
  const best = Math.max(...cands.map((c) => c.score));
  let pool = cands.filter((c) => best - c.score <= (sel.maxLoss || 0) || c.score === best);
  if (rMiss < (sel.missCapture || 0)) {
    // "Didn't notice": drop captures from consideration if a quiet move remains.
    const quiet = pool.filter((c) => !isCaptureHint(c.move, lines));
    if (quiet.length) pool = quiet;
  }
  const t = sel.temperature;
  const top = Math.max(...pool.map((c) => c.score));
  const w = pool.map((c) => Math.exp(-Math.min(top - c.score, 5000) / t));
  const sum = w.reduce((a, b) => a + b, 0);
  let x = rSoft * sum;
  for (let i = 0; i < pool.length; i++) {
    x -= w[i];
    if (x < 0) return pool[i].move;
  }
  return pool[pool.length - 1].move;
}

// Lines may carry `capture: true` (the caller can mark captures from chess.js);
// otherwise no move is treated as a capture and missCapture has no effect.
function isCaptureHint(move, lines) {
  return (lines || []).some((l) => l && norm(l.move) === move && l.capture === true);
}
