// Contracts: node tests/wasm/contracts.mjs  (needs: cd tests/wasm && npm i --no-save chess.js@1.0.0)
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';

let Chess;
try {
  const loader = new URL('./chess-loader.mjs', import.meta.url);
  if (existsSync(loader)) {
    const mod = await import(loader);
    Chess = mod.Chess || (mod.loadChess && (await mod.loadChess()).Chess) || mod.default?.Chess;
  }
  if (!Chess) Chess = (await import(new URL('./node_modules/chess.js/dist/esm/chess.js', import.meta.url))).Chess;
} catch (e) {
  console.log('SKIP contracts: chess.js not installed (cd tests/wasm && npm i --no-save chess.js@1.0.0)');
  process.exit(0);
}

const C = await import('../../web/contracts.js');
const { CONTRACTS, contractById, dailyContract, evaluate, loadCompletions, recordCompletion, STORAGE_KEY } = C;

function play(sans, human, fen) {
  const g = fen ? new Chess(fen) : new Chess();
  for (const s of sans) assert.ok(g.move(s), 'illegal ' + s);
  let result = null;
  if (g.isCheckmate()) result = g.turn() === human ? 'loss' : 'win';
  else if (g.isDraw()) result = 'draw';
  return { moves: g.history({ verbose: true }), human, result, fen: g.fen() };
}
const ev = (id, game) => evaluate(contractById(id), game);
const cut = (game, n) => { // undo n plies, re-derive from scratch
  const start = game.moves[0]?.before;
  const h = new Chess(start);
  for (const m of game.moves.slice(0, game.moves.length - n)) h.move(m.san);
  return { moves: h.history({ verbose: true }), human: game.human, result: null, fen: h.fen() };
};

// Catalogue
assert.equal(CONTRACTS.length, 6);
assert.equal(new Set(CONTRACTS.map((c) => c.id)).size, 6);
for (const c of CONTRACTS) { assert.ok(c.title && c.brief && c.rules.length); assert.equal(contractById(c.id), c); }
// The homepage shows each contract's objective on one line.
for (const c of CONTRACTS) assert.ok(typeof c.objective === 'string' && c.objective.length <= 45 && c.objective.endsWith('.'), `${c.id}: one-line objective`);
assert.equal(contractById('nope'), undefined);

// Reference games
const fools = ['f3', 'e5', 'g4', 'Qh4#'];
const scholar = ['e4', 'e5', 'Bc4', 'Nc6', 'Qh5', 'Nf6', 'Qxf7#'];
const legal = ['e4', 'e5', 'Nf3', 'd6', 'Bc4', 'Bg4', 'Nc3', 'g6', 'Nxe5', 'Bxd1', 'Bxf7+', 'Ke7', 'Nd5#'];
const startW = new Chess().fen();

// Fresh game / reset: nothing failed
for (const c of CONTRACTS) for (const human of ['w', 'b']) {
  const v = evaluate(c, { moves: [], human, result: null, fen: startW });
  assert.ok(['open', 'met'].includes(v.state), c.id + ' fresh ' + v.state);
}

// 1. Promotion Clause
{
  const w = play(['a8=Q#'], 'w', '7k/P5pp/8/8/8/8/8/4K3 w - - 0 1');
  assert.equal(w.result, 'win'); assert.equal(ev('promotion', w).state, 'success');
  const b = play(['a1=Q#'], 'b', '4k3/8/8/8/8/8/p5PP/7K b - - 0 1');
  assert.equal(ev('promotion', b).state, 'success');
  const won = play(scholar, 'w'); const v = ev('promotion', won);
  assert.equal(v.state, 'failed'); assert.match(v.reason, /never promoted/);
  const nopawn = ev('promotion', { moves: [], human: 'w', result: null, fen: '7k/8/8/8/8/8/8/4K3 w - - 0 1' });
  assert.equal(nopawn.state, 'failed'); assert.match(nopawn.reason, /no pawns/);
  // promoted, not yet won → met
  const mid = play(['a8=Q+', 'Kg7'], 'w', '7k/P6p/8/8/8/8/8/4K3 w - - 0 1');
  assert.equal(ev('promotion', mid).state, 'met');
}
// 2. Bishop Pair Bond
{
  assert.equal(ev('bishop-pair', play(scholar, 'w')).state, 'success');
  assert.equal(ev('bishop-pair', play(fools, 'b')).state, 'success');
  const lost = play(['e4', 'e5', 'Bb5', 'a6', 'd3', 'axb5'], 'w');
  const v = ev('bishop-pair', lost); assert.equal(v.state, 'failed'); assert.match(v.reason, /bishop was captured/);
  assert.equal(ev('bishop-pair', cut(lost, 1)).state, 'met', 'undo re-opens');
  // opponent's bishop captured is fine for black human? white bishop captured fails only white
  assert.equal(ev('bishop-pair', { ...lost, human: 'b' }).state, 'met');
  const blackLost = play(['e4', 'b6', 'd3', 'Bb7', 'Nc3', 'Bxe4', 'Nxe4'], 'b');
  assert.equal(ev('bishop-pair', blackLost).state, 'failed');
}
// 3. Long Castle
{
  const w = play(['O-O-O', 'a6', 'Rd8#'], 'w', '7k/p5pp/8/8/8/8/8/R3K3 w Q - 0 1');
  assert.equal(w.result, 'win'); assert.equal(ev('long-castle', w).state, 'success');
  assert.equal(ev('long-castle', cut(w, 1)).state, 'met');
  assert.equal(ev('long-castle', cut(w, 3)).state, 'open');
  const b = play(['O-O-O', 'a3', 'Rd1#'], 'b', 'r3k3/8/8/8/8/8/P5PP/7K b q - 0 1');
  assert.equal(ev('long-castle', b).state, 'success');
  const ks = play(['O-O'], 'w', '7k/p5pp/8/8/8/8/8/R3K2R w KQ - 0 1');
  assert.match(ev('long-castle', ks).reason, /kingside/);
  assert.equal(ev('long-castle', cut(ks, 1)).state, 'open', 'undo of O-O re-opens');
  const km = play(['e4', 'e5', 'Ke2'], 'w');
  assert.match(ev('long-castle', km).reason, /king moved/);
  const rm = play(['a4', 'e5', 'Ra2'], 'w'); assert.match(ev('long-castle', rm).reason, /rook moved/);
  const won = ev('long-castle', play(scholar, 'w'));
  assert.equal(won.state, 'failed'); assert.match(won.reason, /never castled/);
}
// 4. Knight's Finish
{
  const w = play(legal, 'w'); assert.equal(w.result, 'win');
  assert.equal(ev('knight-finish', w).state, 'success');
  const b = play(['Nf2#'], 'b', '4k3/8/8/8/4n3/8/6PP/6RK b - - 0 1');
  assert.equal(b.result, 'win'); assert.equal(ev('knight-finish', b).state, 'success');
  const q = ev('knight-finish', play(fools, 'b'));
  assert.equal(q.state, 'failed'); assert.match(q.reason, /Qh4#, not with a knight/);
  assert.equal(ev('knight-finish', cut(w, 1)).state, 'open');
}
// 5. Clean Sheet
{
  assert.equal(ev('clean-sheet', play(scholar, 'w')).state, 'success');
  assert.equal(ev('clean-sheet', play(fools, 'b')).state, 'success');
  const lw = ev('clean-sheet', play(legal, 'w')); // won the game, lost the queen
  assert.equal(lw.state, 'failed'); assert.match(lw.reason, /queen was captured \(Bxd1\)/);
  assert.equal(ev('clean-sheet', cut(play(legal, 'w'), 4)).state, 'met', 'undo before Bxd1');
}
// 6. Under 30
{
  assert.equal(ev('under-30', play(scholar, 'w')).state, 'success');
  assert.equal(ev('under-30', play(fools, 'b')).state, 'success');
  const shuffle = []; for (let i = 0; i < 15; i++) shuffle.push('Nf3', 'Nf6', 'Ng1', 'Ng8');
  const g30 = play(shuffle.slice(0, 59), 'w'); // white's 30th move played
  // chess.js may flag threefold → draw; evaluate as ongoing to test the move cap
  const v = ev('under-30', { ...g30, result: null });
  assert.equal(v.state, 'failed'); assert.match(v.reason, /30 moves without winning/);
  assert.equal(ev('under-30', { ...cut(g30, 1) }).state, 'met');
  const gb = play(shuffle.slice(0, 60), 'b');
  assert.equal(ev('under-30', { ...gb, result: null }).state, 'failed');
  assert.equal(ev('under-30', { ...cut(gb, 1), result: null }).state, 'met');
}
// Draws and losses always fail with a reason; results don't leak to the other side
for (const c of CONTRACTS) {
  const loss = evaluate(c, play(fools, 'w'));
  assert.equal(loss.state, 'failed', c.id); assert.ok(loss.reason, c.id);
  const draw = evaluate(c, { moves: [], human: 'b', result: 'draw', fen: startW });
  assert.equal(draw.state, 'failed'); assert.ok(draw.reason);
}
assert.match(ev('clean-sheet', play(fools, 'w')).reason, /lost/);

// Daily rotation by UTC day
{
  const a = dailyContract(new Date('2026-12-11T23:59:59.999Z'));
  const b = dailyContract(new Date('2026-12-12T00:00:00.000Z'));
  assert.notEqual(a.id, b.id);
  assert.equal(a, dailyContract(new Date('2026-12-11T00:00:00Z')));
  const seen = new Set(); for (let d = 0; d < 6; d++) seen.add(dailyContract(new Date(Date.UTC(2027, 0, 1 + d))).id);
  assert.equal(seen.size, 6, 'six consecutive days cover all six');
  assert.equal(C.dayKey(new Date('2026-12-11T23:30:00-05:00')), '2026-12-12');
}

// Completion storage
{
  const map = new Map(); const touched = [];
  const st = { getItem: (k) => (touched.push(k), map.has(k) ? map.get(k) : null), setItem: (k, v) => (touched.push(k), map.set(k, String(v))) };
  assert.deepEqual(loadCompletions(st), { contracts: {}, daily: {} });
  assert.ok(recordCompletion('clean-sheet', '2026-12-11', st, { daily: true }));
  recordCompletion('clean-sheet', '2026-12-12', st);
  const got = loadCompletions(st);
  assert.equal(got.contracts['clean-sheet'].count, 2);
  assert.equal(got.contracts['clean-sheet'].first, '2026-12-11');
  assert.equal(got.daily['2026-12-11'], 'clean-sheet');
  assert.equal(recordCompletion('bogus', '2026-12-11', st), false);
  assert.ok(touched.every((k) => k === STORAGE_KEY && k.startsWith('nags.contracts.')));
  const broken = { getItem() { throw new Error('denied'); }, setItem() { throw new Error('denied'); } };
  assert.deepEqual(loadCompletions(broken), { contracts: {}, daily: {} });
  assert.equal(recordCompletion('clean-sheet', '2026-12-11', broken), false);
  assert.equal(recordCompletion('clean-sheet', '2026-12-11', null), false);
  map.set(STORAGE_KEY, '{bad json'); assert.deepEqual(loadCompletions(st), { contracts: {}, daily: {} });
}

// Static guarantees: no rated keys, no leaderboard, no engine
for (const f of ['contracts.js', 'contract-ui.js', 'challenges.js', 'challenges.html']) {
  const src = readFileSync(new URL('../../web/' + f, import.meta.url), 'utf8');
  for (const bad of ['nags.player', 'nags.rated', 'nags.ms', 'leaderboard', 'engine-worker', 'nags.js'])
    assert.ok(!src.includes(bad), `${f} references ${bad}`);
}
console.log('contracts: all tests passed');
