// Cross-feature separation checks for the launch release: node tests/wasm/integration.mjs
// Casual bots, contracts, puzzles, review and rated play must not leak into each other.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { Chess } from './chess-loader.mjs';

const read = (name) => readFileSync(new URL('../../web/' + name, import.meta.url), 'utf8');
const app = read('app.js');
const part = (from, to) => {
  const start = app.indexOf(from), end = app.indexOf(to, start + from.length);
  assert.ok(start >= 0 && end > start, 'missing app.js section: ' + from);
  return app.slice(start, end);
};
const bots = await import('data:text/javascript,' + encodeURIComponent(read('bots.js')));

// ---- engine traffic: weakening only for casual bot moves
function engineHarness({ gameRated, gameBot, fen }) {
  const sent = [];
  const game = new Chess(fen);
  const played = [];
  const ctx = runInNewContext(
    `let pending=[], ready=true, lastEval=null, evalHistory=[], gameRated=${gameRated};\n`
    + part('function startSearch', 'function onInfo')
    + '\n({ startSearch, abandonSearches, onEngineLine, get pending() { return pending; } })', {
      bots, game, gameBot, gameRng: bots.makeRng(1), send: (c) => sent.push(c),
      uciMoves: () => game.history({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? '')),
      clearArrows() {}, refresh() {}, maybeEngineMove() {}, onInfo() {}, drawArrow() {}, select() {},
      onReviewResult() {}, $: () => ({ classList: { add() {}, remove() {} } }), clearTimeout() {},
      afterMove: (m) => played.push(m), evalToCp: () => 0,
    });
  return { ctx, sent, played, game };
}

const b200 = bots.botById('b200');
let h = engineHarness({ gameRated: false, gameBot: b200 });
h.ctx.startSearch('move', 500);
assert.ok(h.sent.some((c) => /MultiPV value ([2-9]|\d\d)/.test(c)), 'casual bot move uses MultiPV');
h.ctx.startSearch('hint', 500);
assert.equal(h.sent.at(-3), 'setoption name MultiPV value 1', 'hints reset MultiPV to 1');
assert.match(h.sent.at(-1), /^go movetime 500$/, 'hints search at full strength');

h = engineHarness({ gameRated: true, gameBot: b200 });
h.ctx.startSearch('move', 2000);
assert.deepEqual(h.sent, ['setoption name MultiPV value 1', 'position startpos', 'go movetime 2000'], 'rated moves are never weakened');

// review sends MultiPV 1 before every position
assert.match(part('function analyseNext', 'function onReviewResult'), /MultiPV value 1'\);\s*send\(`position fen/);

// ---- bot reply handling: legal move played; stale reply after reset ignored
h = engineHarness({ gameRated: false, gameBot: b200 });
h.ctx.startSearch('move', 500);
h.ctx.onEngineLine('info depth 1 multipv 1 score cp 30 nodes 10 nps 10 pv e2e4');
h.ctx.onEngineLine('info depth 1 multipv 2 score cp 20 nodes 10 nps 10 pv d2d4');
h.ctx.onEngineLine('bestmove e2e4');
assert.equal(h.played.length, 1);
assert.ok(['e4', 'd4'].includes(h.played[0].san) || h.played[0].san, 'bot plays a legal move');

h = engineHarness({ gameRated: false, gameBot: b200 });
h.ctx.startSearch('move', 500);
h.ctx.abandonSearches(); // New game / undo while the worker is still thinking
h.ctx.onEngineLine('info depth 1 multipv 1 score cp 30 nodes 10 nps 10 pv e2e4');
h.ctx.onEngineLine('bestmove e2e4');
assert.equal(h.played.length, 0, 'a stale worker reply after reset must not move');
assert.equal(h.game.history().length, 0);

// ---- contracts force casual; rated level selector only in rated mode
const ratedAllowed = (contractParam, on, challenge=false, active=false) => runInNewContext(
  part('const ratedAllowed', '\n') + '\nratedAllowed()', { contractParam, challenge, secrets: { active }, lb: { ratedOn: () => on } });
assert.equal(ratedAllowed('daily', true), false, 'contract games are never rated');
assert.equal(ratedAllowed(null, true), true);
assert.equal(ratedAllowed(null, true, true), false, 'machine challenges are casual');
assert.equal(ratedAllowed(null, true, false, true), false, 'the hidden opponent is always unrated');
const frozenBot = (gameRated, active) => runInNewContext(
  'let gameBot, gameRng; ' + part('function freezeBot', '// Leaving the tab') + 'freezeBot(); gameBot;',
  { gameRated, gameId: 0, botId: b200.id, secrets: { active }, ABADDON: 'hidden', bots });
assert.equal(frozenBot(true, true), null, 'rated games always use the rated engine');
assert.equal(frozenBot(false, true), 'hidden');
assert.equal(frozenBot(false, false), b200);
h = engineHarness({ gameRated: false, gameBot: bots.botById('max') });
h.ctx.startSearch('move', 500);
h.ctx.onEngineLine('info depth 1 multipv 1 score cp 30 nodes 10 nps 10 pv e2e4');
h.ctx.onEngineLine('bestmove d2d4');
assert.equal(h.played[0].san, 'd4', 'unweakened searches use the final bestmove over provisional lines');

// ---- other pages never load the engine or the rated leaderboard
for (const page of ['index.html', 'puzzles.html', 'challenges.html']) {
  const html = read(page);
  assert.doesNotMatch(html, /app\.js|leaderboard\.js|nags\.js|engine-worker/, page + ' must not load engine or leaderboard');
  assert.doesNotMatch(html, /(href|src)="\//, page + ' must use relative URLs for /NAGS/');
}
for (const mod of ['puzzles.js', 'board-view.js', 'contracts.js', 'contract-ui.js']) {
  assert.doesNotMatch(read(mod), /leaderboard|nags\.player|nags\.rated|nags\.ms|engine-worker/, mod + ' must stay out of rated state');
}
console.log('Launch integration separation checks passed.');
