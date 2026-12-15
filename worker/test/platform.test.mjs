import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { db, DB } from './fixture.mjs';
import worker from '../src/index.js';
import { randomHex } from '../src/util.js';

const env = { DB, ADMIN_TOKEN: randomHex(32), SIGNUPS_PER_IP_PER_DAY: 120 };
async function call(path, data, player, status = 200) {
  const url = 'http://localhost/api/' + (path.startsWith('/') ? path.slice(1) : 'platform/' + path);
  const headers = {};
  if (player)
    headers.Authorization =
      player === 'admin' ? 'Admin ' + env.ADMIN_TOKEN : 'Bearer ' + player.id + '.' + player.key;
  const result = await worker.fetch(
    new Request(url, { method: data ? 'POST' : 'GET', headers, body: JSON.stringify(data) ?? undefined }),
    env
  );
  assert.equal(result.status, status, path);
  if (status < 300 && !path.startsWith('/')) assert.equal(result.headers.get('Cache-Control'), 'no-store');
  return result.json();
}

const legacy = await call('/players', { name: 'Knight' }, null, 201);
const rated = await call('/games', { level: 'club', color: 'w' }, legacy, 201);
const loss = await call('/games/' + rated.id + '/resign', { moves: ['e2e4'] }, legacy);
await call('register', { name: 'KNIGHT' }, null, 409);
await call('profile', undefined, legacy, 403);
const { player: a, loginKey } = await call('register', { name: 'ignored' }, legacy);
assert.equal(a.id, legacy.id);
assert.equal(a.name, 'Knight');
assert.equal(a.member, 1);
assert.equal((await call('profile', undefined, a)).elo, Math.round(loss.elo));
assert.equal((await call('history', undefined, a)).games[0].moves, 'e2e4');
await call('/me', undefined, legacy, 401);
await call('register', {}, a, 409);
assert.notEqual(db.prepare('SELECT login_hash FROM accounts').get().login_hash, loginKey);
const { player: b } = await call('register', { name: 'Rook', ref: a.invite });
assert.equal((await call('profile', undefined, a)).referrals, 1);
await call('history', undefined, { id: a.id, key: b.key }, 401);
await call('accuracy', { id: rated.id, accuracy: 99 }, b);
assert.equal((await call('history', undefined, a)).games[0].accuracy, null);
const game = {
  id: randomHex(16),
  color: 'b',
  mode: 'challenge',
  opponent: 'Rook',
  moves: ['f2f3', 'e7e5', 'g2g4', 'd8h4'],
};
await call('practice', { ...game, moves: ['e2e5'] }, a, 400);
await call('practice', { ...game, moves: ['e2e4'] }, a, 400);
assert.equal((await call('practice', game, a)).result, 'win');
await call('practice', { ...game, accuracy: 85 }, a);
const stats = await call('profile', undefined, a);
assert.equal(stats.games, 2);
assert.equal(stats.streak, 1);
assert.equal(stats.accuracy, 85);
assert.deepEqual(stats.reviews, [85]);
assert.equal(stats.bestStreak, 1);
assert.equal(stats.opponents[0].wins, 1);
assert.equal(stats.rated_games, 1);
assert.equal(stats.elo, Math.round(loss.elo));
assert.deepEqual((await call('history', undefined, b)).games, []);
assert.deepEqual((await call('community')).leaders, [{ name: 'Knight', elo: stats.elo, member: 1 }]);

const progress = {
  puzzles: { solved: { abc: 'clean' }, daily: { '2026-06-01': true } },
  contracts: { contracts: { promotion: { count: 1, last: '2026-06-01' } } },
};
const patch = { revision: 0, progress };
assert.equal((await call('progress', patch, a)).revision, 1);
assert.deepEqual((await call('progress', patch, a, 409)).progress, progress);
await call(
  'progress',
  { revision: 1, progress: { contracts: { contracts: { promotion: { count: 'bad' } } } } },
  a,
  400
);
assert.deepEqual((await call('progress', undefined, b)).progress, {});
await call('login', { key: randomHex(24) }, null, 401);
const other = (await call('login', { key: loginKey })).player;
assert.deepEqual((await call('progress', undefined, other)).progress, progress);
const replacement = await call('rotate', {}, a);
await call('profile', undefined, other, 401);
await call('login', { key: loginKey }, null, 401);
const second = (await call('login', { key: replacement.loginKey })).player;
await call('logout', {}, second);
await call('profile', undefined, second, 401);

const secret = randomHex(32);
const email = { secret, provider: 'email', email: 'example@example.org' };
await call('start', email, null, 503);
Object.assign(env, {
  ACCOUNT_URL: 'https://example.org/account.html',
  RESEND_API_KEY: 'fixture',
  MAIL_FROM: 'test@example.org',
  GOOGLE_CLIENT_ID: 'client',
  GOOGLE_CLIENT_SECRET: 'fixture',
});
const original = globalThis.fetch;
let token;
globalThis.fetch = async (url, opts) => {
  if (url === 'https://api.resend.com/emails') {
    token = JSON.parse(opts.body).text.match(/#verify=(\w+)/)[1];
    return Response.json({});
  }
  if (url === 'https://oauth2.googleapis.com/token') {
    assert.equal(opts.body.get('code_verifier'), secret);
    return Response.json({ access_token: 'mock' });
  }
  assert.equal(url, 'https://openidconnect.googleapis.com/v1/userinfo');
  assert.equal(opts.headers.Authorization, 'Bearer mock');
  return Response.json({ sub: 'mock-identifier' });
};
try {
  await call('start', email);
  await call('verify', { ...email, token, secret: randomHex(32) }, null, 400);
  const verified = await call('verify', { ...email, token });
  await call('verify', { ...email, token }, null, 400);
  await call('link', { ...email, ...verified }, a);
  await call('link', { ...email, ...verified }, b, 400);
  await call('start', email);
  assert.equal((await call('verify', { ...email, token })).player.id, a.id);
  const google = { provider: 'google', secret };
  const begin = new URL((await call('start', google)).url);
  assert.equal(
    begin.searchParams.get('code_challenge'),
    createHash('sha256').update(secret).digest('base64url')
  );
  const proof = await call('verify', { ...google, token: begin.searchParams.get('state'), code: 'abc' });
  const signup = { ...google, ...proof, name: 'Queen' };
  await call('register', { ...signup, provider: 'invalid' }, null, 400);
  assert.equal((await call('register', signup)).player.member, 3);
  await call('register', { ...signup, name: 'More' }, null, 400);
} finally {
  globalThis.fetch = original;
}

const visitor = randomHex(16);
await call('event', { event: 'visit', visitor, source: 'direct' });
await call('vote', { vote: 'Openings' }, a);
await call('/admin/metrics', undefined, a, 401);
const metrics = await call('/admin/metrics', undefined, 'admin');
assert.equal(metrics.registrations, 3);
assert.equal(metrics.referrals, 1);
assert.equal(metrics.votes[0].votes, 1);
assert.ok(!JSON.stringify(metrics).includes(visitor));
assert.ok(!JSON.stringify(metrics).includes(a.name));
for (let i = 4; i <= 101; i++) {
  const user = (await call('register', { name: 'Player' + i })).player;
  assert.equal(user.member, i);
  if (i >= 100) await call('vote', { vote: 'Openings' }, user, i === 100 ? 200 : 400);
}
db.exec('UPDATE sessions SET expires=0; UPDATE activity SET day=0');
await call('profile', undefined, a, 401);
await worker.scheduled({}, env);
assert.equal(db.prepare('SELECT COUNT(*) n FROM sessions').get().n, 0);
assert.equal(db.prepare('SELECT COUNT(*) n FROM activity').get().n, 0);
console.log(
  'Player upgrades, auth, identity callbacks, isolation, history, sync, founders and metrics passed.'
);
