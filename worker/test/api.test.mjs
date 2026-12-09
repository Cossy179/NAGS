// End-to-end test against a running Worker: npx wrangler dev --local, then
// API=http://localhost:8787 node test/api.test.mjs
import assert from 'node:assert/strict';

const API = process.env.API ?? 'http://localhost:8787';
const call = async (method, path, body, token) => {
  const res = await fetch(API + path, {
    method,
    headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  return { status: res.status, data: await res.json() };
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const tag = Math.random().toString(36).slice(2, 7);

// Sign-up: validation, uniqueness.
assert.equal((await call('POST', '/api/players', { name: 'x' })).status, 400);
const alice = await call('POST', '/api/players', { name: `alice_${tag}` });
assert.equal(alice.status, 201);
assert.equal((await call('POST', '/api/players', { name: `ALICE_${tag}` })).status, 409);
const bob = await call('POST', '/api/players', { name: `bob_${tag}` });
const A = `${alice.data.id}.${alice.data.key}`, B = `${bob.data.id}.${bob.data.key}`;
assert.equal((await call('POST', '/api/games', { level: 'casual', color: 'w' }, `${alice.data.id}.${'0'.repeat(64)}`)).status, 401);

// Alice (Black) wins by Fool's mate at Casual.
const g1 = await call('POST', '/api/games', { level: 'casual', color: 'b' }, A);
assert.equal(g1.status, 201);
assert.equal((await call('POST', `/api/games/${g1.data.id}/finish`, { moves: ['f2f3', 'e7e5'] }, A)).status, 400, 'not over');
assert.equal((await call('POST', `/api/games/${g1.data.id}/finish`, { moves: ['f2f3', 'e7e5', 'g2g4', 'd8h5'] }, A)).status, 400, 'not mate');
assert.equal((await call('POST', `/api/games/${g1.data.id}/finish`, { moves: ['f2f3', 'e7e5', 'g2g4', 'd8h4'] }, B)).status, 404, 'other player');
const fin = await call('POST', `/api/games/${g1.data.id}/finish`, { moves: ['f2f3', 'e7e5', 'g2g4', 'd8h4'] }, A);
assert.equal(fin.data.result, 'win'); assert.equal(fin.data.reason, 'checkmate');
assert.ok(fin.data.elo_delta > 30 && fin.data.elo > 1230, 'upset win against Casual gains Elo');
assert.equal((await call('POST', `/api/games/${g1.data.id}/resign`, null, A)).status, 409, 'already finished');

// A Master win that arrives faster than the engine can think is refused.
await sleep(3100);
const g2 = await call('POST', '/api/games', { level: 'master', color: 'b' }, A);
const fast = await call('POST', `/api/games/${g2.data.id}/finish`, { moves: ['f2f3', 'e7e5', 'g2g4', 'd8h4'] }, A);
assert.equal(fast.status, 400);

// Bob resigns one game and abandons another (counted when he starts a third).
const g3 = await call('POST', '/api/games', { level: 'club', color: 'w' }, B);
assert.equal((await call('POST', `/api/games/${g3.data.id}/resign`, null, B)).data.result, 'loss');
await sleep(3100);
await call('POST', '/api/games', { level: 'club', color: 'w' }, B);
assert.equal((await call('POST', '/api/games', { level: 'club', color: 'w' }, B)).status, 429, 'rate limit');
await sleep(3100);
await call('POST', '/api/games', { level: 'club', color: 'w' }, B);

const lb = (await call('GET', '/api/leaderboard')).data;
const a = lb.winners.find((r) => r.name === `alice_${tag}`);
const b = lb.losers.find((r) => r.name === `bob_${tag}`);
assert.equal(a.wins, 1); assert.equal(a.points, 1); assert.equal(a.best_level, 'casual');
assert.equal(b.losses, 2);
assert.ok(lb.recent.some((r) => r.reason === 'abandon'));
const me = (await call('GET', '/api/me', null, B)).data;
assert.equal(me.losses, 2);
assert.ok(me.elo < 1200, 'losses cost Elo');
assert.ok(lb.ratings.find((r) => r.name === `alice_${tag}`).elo > 1200);
assert.ok(lb.recent.every((r) => r.elo_delta !== null));
console.log('all API tests passed');

// ---------------------------------------------------------------- admin + anti-cheat
// Needs ADMIN_TOKEN in .dev.vars (passed here as ADMIN, default below).
const ADMIN = process.env.ADMIN ?? 'test-admin-token-0123456789abcdef0123456789';
const admin = async (method, path, body, tok = ADMIN) => {
  const res = await fetch(API + '/api/admin' + path, {
    method, headers: { 'Content-Type': 'application/json', Authorization: `Admin ${tok}` },
    body: body ? JSON.stringify(body) : undefined,
  });
  return { status: res.status, data: await res.json() };
};
assert.equal((await admin('GET', '/session', null, 'wrong')).status, 401, 'bad admin token');
assert.equal((await call('GET', '/api/admin/session', null, A)).status, 401, 'player key is not an admin token');
assert.equal((await admin('GET', '/session')).status, 200);

// Carol wins at Expert by Fool's mate with tampered (instant) engine moves and no tab focus.
const carol = await call('POST', '/api/players', { name: `carol_${tag}` });
const C = `${carol.data.id}.${carol.data.key}`;
const g4 = await call('POST', '/api/games', { level: 'expert', color: 'b' }, C);
await sleep(4100); // just over the 2 engine moves x 2s x 0.6 server floor
const mate = ['f2f3', 'e7e5', 'g2g4', 'd8h4'];
const f4 = await call('POST', `/api/games/${g4.data.id}/finish`, { moves: mate, times: [5, 900, 4, 800], blurs: 3 }, C);
assert.equal(f4.data.result, 'win');
const d = (await admin('GET', `/games/${g4.data.id}`)).data;
assert.deepEqual(d.moves, mate.join(' '));
for (const f of ['engine_too_fast', 'short_strong_win', 'focus_loss']) assert.ok(d.flags.includes(f), f);
assert.ok(d.suspicion >= 60, 'suspicious');
assert.ok((await admin('GET', '/games?status=flagged&limit=200')).data.games.some((g) => g.id === g4.data.id));

// Ruling it cheating removes it from the leaderboard; banning stops rated play.
const onBoard = async () => (await call('GET', '/api/leaderboard')).data.winners.some((r) => r.name === `carol_${tag}`);
assert.ok(await onBoard());
const beforeReview = (await call('GET', '/api/leaderboard')).data.totals;
assert.equal((await admin('POST', `/games/${g4.data.id}/review`, { verdict: 'cheat', note: 'test' })).status, 200);
assert.ok(!(await onBoard()));
const afterReview = (await call('GET', '/api/leaderboard')).data.totals;
assert.equal(afterReview.player_wins, beforeReview.player_wins - 1);
assert.equal(afterReview.games, beforeReview.games - 1);
assert.equal((await admin('POST', `/games/${g4.data.id}/analysis`, { analysis: { suspicion: 99, note: 'x' } })).status, 200);
assert.ok((await admin('GET', `/games/${g4.data.id}`)).data.analysis.note === 'x');
assert.equal((await admin('POST', `/players/${carol.data.id}/ban`, { banned: true })).status, 200);
assert.equal((await call('POST', '/api/games', { level: 'casual', color: 'w' }, C)).status, 403);
assert.ok((await admin('GET', '/log')).data.log.some((r) => r.action === 'ban'));

// Resigning with the moves so far records them.
await sleep(3100);
const g5 = await call('POST', '/api/games', { level: 'casual', color: 'w' }, A);
assert.equal((await call('POST', `/api/games/${g5.data.id}/resign`, { moves: ['e2e4', 'e7e5'], times: [1000, 100] }, A)).status, 200);
assert.equal((await admin('GET', `/games/${g5.data.id}`)).data.moves, 'e2e4 e7e5');

// Lock-out after repeated wrong tokens (run last: it locks this machine out).
for (let i = 0; i < 4; i++) await admin('GET', '/session', null, 'wrong' + i);
assert.equal((await admin('GET', '/session')).status, 429, 'locked out');
console.log('all admin/anti-cheat tests passed');
