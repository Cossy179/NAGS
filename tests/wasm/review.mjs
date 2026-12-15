// Game-review grading: node tests/wasm/review.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const src = readFileSync(new URL('../../web/review.js', import.meta.url), 'utf8');
const rv = await import('data:text/javascript,' + encodeURIComponent(src));

assert.equal(rv.winPercent({ cp: 0 }), 50);
assert.equal(rv.winPercent({ mate: 3 }), 100);
assert.equal(rv.winPercent({ mate: -2 }), 0);
assert.ok(rv.winPercent({ cp: 300 }) > 70 && rv.winPercent({ cp: 300 }) < 80);
assert.equal(rv.moveAccuracy(0) > 99.9, true);

const g = (o) => rv.classify({ color: 'w', played: 'e2e4', best: 'd2d4', legal: 20, ...o }).key;
assert.equal(g({ before: { cp: 30 }, after: { cp: 30 }, best: 'e2e4' }), 'best');
assert.equal(g({ before: { cp: 30 }, after: { cp: 10 } }), 'excellent');
assert.equal(g({ before: { cp: 30 }, after: { cp: -60 } }), 'inaccuracy');
assert.equal(g({ before: { cp: 30 }, after: { cp: -600 } }), 'blunder');
assert.equal(g({ before: { cp: 30 }, after: { mate: -2 } }), 'blunder');
assert.equal(g({ before: { cp: 30 }, after: { cp: -600 }, legal: 1 }), 'forced');
// Black's perspective is mirrored.
assert.equal(rv.classify({ color: 'b', before: { cp: -30 }, after: { cp: 600 }, played: 'a', best: 'b', legal: 9 }).key, 'blunder');
// Missing a mate while staying winning is a miss, not a blunder.
assert.equal(g({ before: { mate: 2 }, after: { cp: 500 } }), 'miss');

assert.ok(rv.gameAccuracy([100, 100, 10]) < (210 / 3));
assert.equal(rv.gameAccuracy([]), null);
assert.match(rv.comment({ san: 'Qh5', color: 'w', cls: 'blunder', bestSan: 'Nf3', after: { mate: -1 } }), /allows mate in 1.*Nf3/);
assert.equal(rv.fmtEval({ mate: 1, over: true }), '1-0');
const app = readFileSync(new URL('../../web/app.js', import.meta.url), 'utf8');
const part = (first, next) => app.slice(app.indexOf(first), app.indexOf(next, app.indexOf(first) + first.length));
let keydown, ply = 0;
// Match the global replay listener at line start, not squaresEl.addEventListener('keydown'.
runInNewContext(part("\naddEventListener('keydown'", '// ---------------------------------------------------------------- controls'), {
  addEventListener: (_, handler) => { keydown = handler; },
  reviewing: true, review: { idx: 0, moves: ['e4', 'e5'] }, setReviewPly: (n) => { ply = n; },
});
keydown({ key: 'ArrowRight', defaultPrevented: true, target: {} });
assert.equal(ply, 0, 'board arrows must not also step through the replay');
keydown({ key: 'ArrowRight', target: {}, preventDefault() {} });
assert.equal(ply, 1, 'an unhandled arrow should still step through the replay');

const elements = new Map();
const $ = (id) => {
  if (!elements.has(id)) elements.set(id, { style: {} });
  return elements.get(id);
};
runInNewContext(part('function renderReview()', 'function renderReviewGraph()') + 'renderReview();', {
  $, engineFailed: true, human: 'w', renderReviewGraph() {},
  review: { fens: ['start', 'end'], evals: [], results: [], idx: 0, done: false, moves: ['e4'] },
});
assert.equal($('rvProgress').hidden, true, 'a failed engine must stop the progress UI');
assert.match($('rvCoach').textContent, /interrupted/i);

console.log('Game review regressions passed.');
