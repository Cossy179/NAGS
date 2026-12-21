// Puzzle logic tests: node tests/wasm/puzzles.mjs
// Needs chess.js: cd tests/wasm && npm i --no-save chess.js@1.0.0
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Chess } from './chess-loader.mjs';
import {
  createPuzzle, dailyPuzzle, dailyIndex, utcDayKey, filterPuzzles, themeList, nextPuzzle, parseRoute,
  loadProgress, saveAttempt, saveProgress, recordResult, emptyProgress, safeStorage, STORAGE_KEY,
} from '../../web/puzzles.js';

const data = JSON.parse(readFileSync(new URL('../../web/data/puzzles.json', import.meta.url), 'utf8'));
const P = data.puzzles;
let n = 0;
const test = (name, fn) => { fn(); n++; console.log('ok', name); };

class MemStorage {
  constructor() { this.m = new Map(); }
  getItem(k) { return this.m.has(k) ? this.m.get(k) : null; }
  setItem(k, v) { this.m.set(k, String(v)); }
  removeItem(k) { this.m.delete(k); }
}

function solve(p) {
  const s = createPuzzle(Chess, p);
  s.start();
  let r;
  for (let i = 1; i < p.moves.length; i += 2) {
    r = s.play(p.moves[i]);
    assert.ok(['correct', 'solved'].includes(r.result), `${p.id} move ${i} ${r.result}`);
    if (i + 2 < p.moves.length) assert.equal(r.reply.lan ?? (r.reply.from + r.reply.to), p.moves[i + 1].slice(0, 4) + (r.reply.promotion ?? ''));
  }
  assert.equal(r.result, 'solved');
  assert.equal(s.status, 'solved');
  assert.equal(s.failed, false);
  return s;
}

test('dataset shape and size', () => {
  assert.equal(data.license, 'CC0');
  assert.ok(P.length > 0);
  assert.ok(readFileSync(new URL('../../web/data/puzzles.json', import.meta.url)).length < 60 * 1024);
  const ids = new Set();
  for (const p of P) {
    assert.ok(!ids.has(p.id), 'duplicate id ' + p.id); ids.add(p.id);
    assert.ok(['easy', 'medium', 'hard', 'expert'].includes(p.difficulty));
    assert.ok(Array.isArray(p.themes) && p.moves.length >= 2 && p.moves.length % 2 === 0);
    assert.ok(p.url === '' || p.url === `https://lichess.org/training/${p.id}`);
  }
});

test('every puzzle validates with chess.js and solves', () => { for (const p of P) solve(p); });

test('both colours to solve', () => {
  const sides = new Set(P.map((p) => createPuzzle(Chess, p).solver));
  assert.deepEqual([...sides].sort(), ['b', 'w']);
});

test('legal wrong move rejected, state unchanged, retry works', () => {
  const p = P.find((x) => x.moves.length >= 4) ?? P[0];
  const s = createPuzzle(Chess, p);
  s.start();
  const fen = s.fen();
  const g = new Chess(fen);
  const wrong = g.moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''))
    .find((u) => { if (u === p.moves[1]) return false; const h = new Chess(fen); h.move(u); return !h.isCheckmate(); });
  const r = s.play(wrong);
  assert.equal(r.result, 'wrong');
  assert.equal(s.fen(), fen);
  assert.equal(s.status, 'solving');
  assert.equal(s.failed, true);
  assert.equal(s.play('a1a1').result, 'illegal');
  assert.equal(s.fen(), fen);
  s.reset();
  assert.equal(s.status, 'intro');
  assert.equal(s.fen(), new Chess(p.fen).fen());
  s.start();
  for (let i = 1; i < p.moves.length; i += 2) s.play(p.moves[i]);
  assert.equal(s.status, 'solved');
  assert.equal(s.failed, true, 'failed-first-try sticks after retry');
});

test('promotion puzzle solves (and needs the promotion piece)', () => {
  const p = P.find((x) => x.moves.some((m, i) => i % 2 === 1 && m.length === 5));
  assert.ok(p, 'dataset has a promotion puzzle');
  solve(p);
});

test('alternative mating move accepted when expected move mates', () => {
  const p = P.find((x) => x.id === 's-promo-w') ?? P.find((x) => {
    const s = createPuzzle(Chess, x); s.start();
    return x.moves.length === 2 && altMate(x, s.fen());
  });
  if (!p) { console.log('  (skipped: no puzzle with an alternative mate)'); return; }
  const s = createPuzzle(Chess, p); s.start();
  const alt = altMate(p, s.fen());
  assert.ok(alt);
  assert.equal(s.play(alt).result, 'solved');
  assert.equal(s.failed, false);
});
function altMate(p, fen) {
  return new Chess(fen).moves({ verbose: true }).map((m) => m.from + m.to + (m.promotion ?? ''))
    .find((u) => { if (u === p.moves[1]) return false; const h = new Chess(fen); h.move(u); return h.isCheckmate(); });
}

test('hint and reveal', () => {
  const p = P[0];
  const s = createPuzzle(Chess, p); s.start();
  assert.deepEqual(s.hint(), [p.moves[1].slice(0, 2)]);
  assert.deepEqual(s.hint(), [p.moves[1].slice(0, 2), p.moves[1].slice(2, 4)]);
  assert.equal(s.failed, true);
  const played = s.reveal();
  assert.equal(played.length, p.moves.length - 1);
  assert.equal(s.status, 'solved');
});

test('daily puzzle deterministic, rolls over at 00:00 UTC', () => {
  const a = new Date('2026-12-11T23:59:59.999Z'), b = new Date('2026-12-12T00:00:00.000Z');
  assert.equal(utcDayKey(a), '2026-12-11');
  assert.equal(utcDayKey(b), '2026-12-12');
  assert.equal(dailyPuzzle(P, a), dailyPuzzle(P, new Date('2026-12-11T00:00:00Z')));
  if (P.length > 1) assert.notEqual(dailyIndex(P.length, a), dailyIndex(P.length, b));
  const seen = new Set();
  for (let d = 0; d < P.length; d++) seen.add(dailyIndex(P.length, new Date(Date.UTC(2027, 0, 1 + d))));
  assert.equal(seen.size, P.length, 'cycles through every puzzle');
  for (let c = 1; c < 120; c++) { const i = dailyIndex(c, b); assert.ok(i >= 0 && i < c); }
});

test('filters and themes', () => {
  const themes = themeList(P);
  assert.ok(themes.length > 0);
  for (const { theme, count } of themes) assert.equal(filterPuzzles(P, { theme }).length, count);
  for (const d of ['easy', 'medium', 'hard', 'expert']) assert.ok(filterPuzzles(P, { difficulty: d }).every((p) => p.difficulty === d));
  assert.equal(filterPuzzles(P, {}).length, P.length);
  const nx = nextPuzzle(P, P[0].id, { solved: { [P[1]?.id]: 'clean' } });
  assert.ok(nx && (P.length < 3 || nx.id === P[2].id));
});

test('routes', () => {
  assert.deepEqual(parseRoute('#daily'), { daily: true, id: null });
  assert.deepEqual(parseRoute('#abc12'), { daily: false, id: 'abc12' });
  assert.deepEqual(parseRoute(''), { daily: false, id: null });
  assert.deepEqual(parseRoute('#<script>'), { daily: false, id: null });
});

test('progress round trip, streaks, no rated keys', () => {
  const st = new MemStorage();
  let p = loadProgress(st);
  assert.deepEqual(p, emptyProgress());
  p = recordResult(p, 'a', { clean: true });
  p = recordResult(p, 'b', { clean: true, dailyKey: '2026-12-11' });
  assert.equal(p.streak, 2);
  p = recordResult(p, 'c', { clean: false });
  assert.equal(p.streak, 0); assert.equal(p.best, 2);
  assert.ok(saveProgress(p, st));
  assert.deepEqual(loadProgress(st), p);
  assert.ok(loadProgress(st).daily['2026-12-11']);
  for (const k of st.m.keys()) assert.ok(k.startsWith('nags.puzzles.'), k);
  for (const k of ['nags.player', 'nags.rated', 'nags.ms']) assert.equal(st.getItem(k), null);
  assert.equal(STORAGE_KEY.startsWith('nags.puzzles.'), true);
  st.setItem(STORAGE_KEY, '{not json');
  assert.deepEqual(loadProgress(st), emptyProgress());
});

test('revealing a solution is tracked separately, never as a solve', () => {
  const st = new MemStorage();
  let p = recordResult(emptyProgress(), 'a', { clean: true });
  p = recordResult(p, 'd', { clean: false, revealed: true, dailyKey: '2026-12-11' });
  assert.equal(p.solved.d, undefined, 'a reveal is not a solve');
  assert.equal(Object.keys(p.solved).length, 1);
  assert.equal(p.revealed.d, true);
  assert.equal(p.daily['2026-12-11'], undefined, 'a revealed daily gets no tick');
  assert.equal(p.dailyRevealed['2026-12-11'], true);
  assert.equal(p.streak, 0);
  // Solving it properly later still counts.
  p = recordResult(p, 'd', { clean: false, dailyKey: '2026-12-11' });
  assert.equal(p.solved.d, 'assisted');
  // Old saved progress without the new fields still loads.
  st.setItem(STORAGE_KEY, JSON.stringify({ solved: { x: 'clean' }, failed: {}, streak: 1, best: 1, daily: {} }));
  const old = loadProgress(st);
  assert.deepEqual(old.revealed, {}); assert.equal(old.solved.x, 'clean');
  assert.equal(recordResult(old, 'y', { clean: false, revealed: true }).revealed.y, true);
});

test('a stale tab cannot undo a daily solve or overwrite other progress', () => {
  const storage = new MemStorage();
  const stale = loadProgress(storage);
  const dailyKey = '2026-12-18';
  const solved = saveAttempt(storage,stale,'one',{clean:true,dailyKey});
  saveAttempt(storage,stale,'one',{wrong:true});
  assert.deepEqual(loadProgress(storage),solved);
  saveAttempt(storage,stale,'two',{wrong:true});
  const current = loadProgress(storage);
  assert.ok(current.failed.two && current.daily[dailyKey]);
  assert.equal(current.solved.one,'clean');
  assert.equal(current.best,1);
  assert.equal(current.streak,0);
});

test('a stale tab that finishes with help or reveals keeps the solve and streak', () => {
  for (const finish of [{clean:false}, {clean:false,revealed:true}]) {
    const storage = new MemStorage();
    let progress = emptyProgress();
    for (const id of ['a','b','c']) progress = saveAttempt(storage,progress,id,{clean:true});
    const stale = loadProgress(storage);
    const dailyKey = '2026-12-18';
    const solved = saveAttempt(storage,stale,'daily',{clean:true,dailyKey});
    assert.equal(solved.streak,4);
    saveAttempt(storage,stale,'daily',{wrong:true});
    saveAttempt(storage,stale,'daily',{...finish,dailyKey});
    assert.deepEqual(loadProgress(storage),solved);
    // An unsolved puzzle still ends the streak.
    const after = saveAttempt(storage,stale,'d',finish);
    assert.equal(after.streak,0);
    assert.equal(after.best,4);
    assert.equal(after.solved.daily,'clean');
  }
});

test('storage unavailable is handled', () => {
  const broken = { getItem() { throw new Error('denied'); }, setItem() { throw new Error('denied'); }, removeItem() {} };
  assert.equal(safeStorage(broken), null);
  assert.deepEqual(loadProgress(null), emptyProgress());
  assert.deepEqual(loadProgress(broken), emptyProgress());
  assert.equal(saveProgress(emptyProgress(), broken), false);
  assert.equal(saveProgress(emptyProgress(), null), false);
});

console.log(`${n} puzzle tests passed (${P.length} puzzles)`);
