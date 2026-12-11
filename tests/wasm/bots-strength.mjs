// Engine-backed ordering check for web/bots.js presets.
//   node tests/wasm/bots-strength.mjs [path/to/nags.js] [--max-ms 500] [--pairs b200-b600,...]
// Plays adjacent presets against each other from fixed openings (both colours,
// fixed seeds) and asserts the stronger preset scores >= 55% on each pair.
// Max uses a shorter movetime here than in the browser (default 500 ms) to keep
// the run to a few minutes; that only makes the Max-vs-1500 check harder.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
import { Chess } from './chess-loader.mjs';
import { BOTS, botById, searchPlan, pickMove, makeRng } from '../../web/bots.js';

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf(k); return i >= 0 ? args[i + 1] : d; };
const enginePath = path.resolve(args.find((a, i) => !a.startsWith('--') && !(i > 0 && args[i - 1].startsWith('--'))) ?? 'build-wasm/nags.js');
const maxMs = +opt('--max-ms', 500);
const pairs = opt('--pairs', 'b200-b600,b600-b1000,b1000-b1500,b1500-max').split(',').map((p) => p.split('-'));

// --- selection-logic sanity (stale reply): illegal lines must be ignored ---
{
  const g = new Chess();
  g.move('e4');
  const legal = g.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''));
  const stale = [{ rank: 1, move: 'e2e4', cp: 40 }, { rank: 2, move: 'd2d4', cp: 30 }]; // White's moves, Black to play
  for (const b of BOTS) for (let s = 0; s < 50; s++) {
    const m = pickMove(b, stale, legal, makeRng(s));
    assert.ok(legal.includes(m), `${b.id} returned stale move ${m}`);
  }
  console.log('stale-reply check ok');
}

const require = createRequire(import.meta.url);
const createNags = require(enginePath);
let out = [];
const nags = await createNags({ print: (l) => out.push(l) });
const cmd = (c) => nags.ccall('nags_command', 'number', ['string'], [c]);
cmd('uci'); cmd('isready');

const OPENINGS = [
  'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
  'rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1',
  'rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2',
  'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
  'rnbqkb1r/pppppppp/5n2/8/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2',
  'rnbqkbnr/pppp1ppp/4p3/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2',
  'rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3',
  'r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3',
  'rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2',
  'rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1',
];

function engineMove(bot, game, rng) {
  const plan = searchPlan(bot);
  for (const s of plan.setoptions) cmd(s);
  cmd(`position fen ${game.fen()}`);
  out = [];
  let go = plan.go;
  if (bot.id === 'max') go = `go movetime ${maxMs}`;
  cmd(go);
  const verbose = game.moves({ verbose: true });
  const legal = verbose.map((m) => m.from + m.to + (m.promotion ?? ''));
  const captures = new Set(verbose.filter((m) => m.captured).map((m) => m.from + m.to + (m.promotion ?? '')));
  // Keep the latest info per multipv index (deepest completed or partial iteration).
  const byRank = new Map();
  for (const l of out) {
    const m = l.match(/^info .*?(?:multipv (\d+) )?score (cp|mate) (-?\d+).* pv (\S+)/);
    if (!m) continue;
    const rank = +(m[1] ?? 1);
    byRank.set(rank, { rank, move: m[4], [m[2]]: +m[3], capture: captures.has(m[4]) });
  }
  return pickMove(bot, [...byRank.values()], legal, rng);
}

const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
function material(game) {
  let s = 0;
  for (const row of game.board()) for (const p of row) if (p) s += (p.color === 'w' ? 1 : -1) * VAL[p.type];
  return s;
}

// Returns score for `a` (1, 0.5, 0).
function play(a, b, fen, aWhite, seed) {
  const game = new Chess(fen);
  cmd('ucinewgame');
  const rngs = { [a.id + 'A']: makeRng(seed), [b.id + 'B']: makeRng(seed ^ 0x5bd1e995) };
  for (let ply = 0; ply < 200; ply++) {
    if (game.isGameOver()) break;
    const aToMove = (game.turn() === 'w') === aWhite;
    const bot = aToMove ? a : b;
    const mv = engineMove(bot, game, aToMove ? rngs[a.id + 'A'] : rngs[b.id + 'B']);
    game.move({ from: mv.slice(0, 2), to: mv.slice(2, 4), promotion: mv[4] });
    // Adjudicate lopsided material after the opening to keep runs short.
    const mat = material(game);
    if (ply > 40 && Math.abs(mat) >= 10) return (mat > 0) === aWhite ? 1 : 0;
  }
  if (game.isCheckmate()) return (game.turn() === 'w') === aWhite ? 0 : 1;
  return 0.5;
}

const results = [];
let failed = false;
for (const [wid, sid] of pairs) {
  const weak = botById(wid), strong = botById(sid);
  const t0 = Date.now();
  let score = 0, games = 0, w = 0, d = 0, l = 0;
  OPENINGS.forEach((fen, i) => {
    for (const sw of [true, false]) {
      const r = play(strong, weak, fen, sw, 1000 + i * 2 + (sw ? 0 : 1));
      score += r; games++;
      if (r === 1) w++; else if (r === 0) l++; else d++;
    }
  });
  const pct = (100 * score) / games;
  const line = `${strong.id} vs ${weak.id}: +${w} =${d} -${l}  ${score}/${games} = ${pct.toFixed(1)}%  (${((Date.now() - t0) / 1000).toFixed(0)} s)`;
  console.log(line);
  results.push(line);
  if (pct < 55) { failed = true; console.log(`  FAIL: ${strong.id} should score >= 55% vs ${weak.id}`); }
}
console.log(failed ? 'FAILED' : 'OK: ordering monotone');
process.exit(failed ? 1 : 0);
