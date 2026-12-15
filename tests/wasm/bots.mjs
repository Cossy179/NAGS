// Pure tests for web/bots.js (no engine): node tests/wasm/bots.mjs
import assert from 'node:assert/strict';
import { Chess } from './chess-loader.mjs';
import { BOTS, DEFAULT_BOT, botById, searchPlan, pickMove, makeRng } from '../../web/bots.js';

const uci = (m) => m.from + m.to + (m.promotion ?? '');
const legalOf = (fen) => new Chess(fen).moves({ verbose: true }).map(uci);
let n = 0;
const test = (name, fn) => { fn(); n++; console.log('ok', name); };

test('presets shape', () => {
  assert.deepEqual(BOTS.map((b) => b.id), ['b200', 'b600', 'b1000', 'b1500', 'max']);
  assert.ok(botById(DEFAULT_BOT));
  assert.equal(botById('nope'), undefined);
  assert.ok(Object.isFrozen(BOTS) && BOTS.every(Object.isFrozen));
  for (const b of BOTS) {
    const p = searchPlan(b);
    assert.match(p.setoptions[0], /^setoption name MultiPV value \d+$/);
    assert.match(p.go, /^go( (depth|nodes|movetime) \d+)+$/);
    if (b.elo != null) assert.match(b.label, /est\./);
  }
  assert.equal(searchPlan(botById('max')).setoptions[0], 'setoption name MultiPV value 1');
});

const START = new Chess().fen();
const startLegal = legalOf(START);
const startLines = [
  { rank: 1, move: 'e2e4', cp: 35 }, { rank: 2, move: 'd2d4', cp: 30 }, { rank: 3, move: 'g1f3', cp: 25 },
  { rank: 4, move: 'c2c4', cp: 15 }, { rank: 5, move: 'b1c3', cp: 0 }, { rank: 6, move: 'f2f3', cp: -60 },
  { rank: 7, move: 'g2g4', cp: -120 }, { rank: 8, move: 'h2h4', cp: -40 }];

test('legal-only output, many seeds, all presets', () => {
  for (const b of BOTS) for (let s = 0; s < 300; s++)
    assert.ok(startLegal.includes(pickMove(b, startLines, startLegal, makeRng(s))));
});

test('stale / illegal lines ignored', () => {
  const stale = [{ rank: 1, move: 'e7e5', cp: 500 }, { rank: 2, move: 'zz', cp: 9 }, { rank: 3, move: 'g1f3', cp: 1 }];
  for (const b of BOTS) for (let s = 0; s < 100; s++) {
    const m = pickMove(b, stale, startLegal, makeRng(s));
    assert.ok(startLegal.includes(m));
    assert.notEqual(m, 'e7e5');
  }
  assert.equal(pickMove(botById('max'), stale, startLegal, makeRng(1)), 'g1f3');
  const allStale = [{ rank: 1, move: 'e7e5', cp: 5 }];
  for (const b of BOTS) assert.ok(startLegal.includes(pickMove(b, allStale, startLegal, makeRng(3))));
});

test('empty lines fall back to legal; empty legal → null', () => {
  for (const b of BOTS) {
    assert.ok(startLegal.includes(pickMove(b, [], startLegal, makeRng(1))));
    assert.ok(startLegal.includes(pickMove(b, undefined, startLegal, makeRng(1))));
  }
  for (const fen of ['7k/5QQ1/6K1/8/8/8/8/8 b - - 0 1' /* mate */, '7k/5Q2/6K1/8/8/8/8/8 b - - 0 1' /* stalemate */]) {
    const legal = legalOf(fen);
    assert.equal(legal.length, 0);
    for (const b of BOTS) assert.equal(pickMove(b, [{ rank: 1, move: 'h8g8', cp: 0 }], legal, makeRng(1)), null);
  }
});

test('single legal move', () => {
  const fen = '7k/8/8/8/8/8/1r6/K7 w - - 0 1';
  const legal = legalOf(fen);
  assert.equal(legal.length, 1);
  for (const b of BOTS) assert.equal(pickMove(b, [], legal, makeRng(5)), legal[0]);
});

test('promotions', () => {
  const fen = '8/4P2k/8/8/8/8/8/K7 w - - 0 1';
  const legal = legalOf(fen);
  assert.ok(legal.includes('e7e8q'));
  const lines = [{ rank: 1, move: 'e7e8q', cp: 900 }, { rank: 2, move: 'e7e8r', cp: 500 }, { rank: 3, move: 'a1b1', cp: 300 }];
  assert.equal(pickMove(botById('max'), lines, legal, makeRng(1)), 'e7e8q');
  assert.equal(pickMove(botById('max'), [{ rank: 1, move: 'e7e8', cp: 900 }], legal, makeRng(1)), 'e7e8q');
  for (const b of BOTS) for (let s = 0; s < 50; s++) assert.ok(legal.includes(pickMove(b, lines, legal, makeRng(s))));
});

test('mate scores', () => {
  const fen = '7k/5Q2/6K1/8/8/8/8/8 w - - 0 1';
  const legal = legalOf(fen);
  const lines = [{ rank: 1, move: 'f7g7', mate: 1 }, { rank: 2, move: 'f7f8', mate: 1 }, { rank: 3, move: 'g6h6', cp: 800 }];
  assert.ok(['f7g7'].includes(pickMove(botById('max'), lines, legal, makeRng(1))));
  // 1500 never prefers a non-mate over a mate in 1.
  for (let s = 0; s < 200; s++) assert.ok(['f7g7', 'f7f8'].includes(pickMove(botById('b1500'), lines, legal, makeRng(s))));
  // Being mated: prefer the slower mate.
  const neg = [{ rank: 1, move: 'e2e4', mate: -5 }, { rank: 2, move: 'd2d4', mate: -2 }];
  assert.equal(pickMove(botById('b1500'), neg, startLegal, makeRng(1)), 'e2e4');
});

test('deterministic with same seed', () => {
  for (const b of BOTS) {
    const r1 = makeRng(42), r2 = makeRng(42);
    const a = [], c = [];
    for (let i = 0; i < 100; i++) { a.push(pickMove(b, startLines, startLegal, r1)); c.push(pickMove(b, startLines, startLegal, r2)); }
    assert.deepEqual(a, c);
  }
});

test('Max always picks rank 1', () => {
  const shuffled = [startLines[3], startLines[0], startLines[5]];
  for (let s = 0; s < 200; s++) {
    assert.equal(pickMove(botById('max'), startLines, startLegal, makeRng(s)), 'e2e4');
    assert.equal(pickMove(botById('max'), shuffled, startLegal, makeRng(s)), 'e2e4');
  }
});

test('presets produce different, ordered choice distributions', () => {
  const N = 3000;
  const stats = BOTS.map((b) => {
    const rng = makeRng(7);
    let top = 0, loss = 0;
    const counts = {};
    for (let i = 0; i < N; i++) {
      const m = pickMove(b, startLines, startLegal, rng);
      counts[m] = (counts[m] ?? 0) + 1;
      if (m === 'e2e4') top++;
      const l = startLines.find((x) => x.move === m);
      loss += l ? 35 - l.cp : 300;
    }
    return { id: b.id, top: top / N, avgLoss: loss / N, distinct: Object.keys(counts).length };
  });
  console.log('   ', stats.map((s) => `${s.id}: top=${s.top.toFixed(2)} loss=${s.avgLoss.toFixed(0)} distinct=${s.distinct}`).join(' | '));
  for (let i = 1; i < stats.length; i++) {
    assert.ok(stats[i].avgLoss < stats[i - 1].avgLoss, `${stats[i].id} should lose less than ${stats[i - 1].id}`);
    assert.ok(stats[i].top > stats[i - 1].top);
  }
});

test('missCapture uses capture hints', () => {
  const b = botById('b200');
  const lines = [{ rank: 1, move: 'e2e4', cp: 900, capture: true }, { rank: 2, move: 'd2d4', cp: 0 }];
  let missed = 0;
  for (let s = 0; s < 500; s++) if (pickMove(b, lines, startLegal, makeRng(s)) === 'd2d4') missed++;
  assert.ok(missed > 50, `expected some missed captures, got ${missed}`);
});

console.log(`bots: ${n} tests passed`);
