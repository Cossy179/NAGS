// Game-review grading: node tests/wasm/review.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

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
console.log('Game review regressions passed.');
