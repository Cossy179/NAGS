// The dashboard's numbers, checked against a plain count of the same rows.
import assert from 'node:assert/strict';
import { db, DB } from './fixture.mjs';
import { sample, toSql, SIZES } from './sample.mjs';
import worker from '../src/index.js';
import { randomHex } from '../src/util.js';

const DAY = 86400;
const now = Date.UTC(2026, 11, 22, 15, 20) / 1000;
Date.now = () => now * 1000;
const env = { DB, ADMIN_TOKEN: randomHex(32) };
async function admin(path, { data, status = 200, token = env.ADMIN_TOKEN } = {}) {
  const res = await worker.fetch(new Request('http://localhost/api/admin/' + path, {
    method: data ? 'POST' : 'GET', headers: { Authorization: 'Admin ' + token }, body: data && JSON.stringify(data),
  }), env);
  assert.equal(res.status, status, path);
  assert.equal(status !== 200 || res.headers.get('Cache-Control') === 'no-store', true, path);
  return res.json();
}

// ------------------------------------------------------------ an empty site
const deep = (v, seen = []) => (v && typeof v === 'object' ? Object.values(v).forEach((x) => deep(x, seen)) : seen.push(v), seen);
for (const days of ['7', '28', '84', '364', 'all']) {
  const empty = await admin('analytics?days=' + days);
  assert.equal(empty.series.rated.length, empty.range.count);
  assert.equal(empty.range.from + empty.range.step * empty.range.count - 1, empty.today, 'a window ends today');
  assert.deepEqual([...new Set(deep([empty.series, empty.totals.now, empty.hours, empty.depth, empty.lengths, empty.puzzles, empty.accounts, empty.fair]))], [0]);
}
assert.deepEqual(await admin('players'), { total: 0, players: [] });
for (const bad of ['0', '30', '-7', '1e9', '', 'constructor', "7';DROP TABLE games"]) await admin('analytics?days=' + encodeURIComponent(bad), { status: 400 });
for (const path of ['analytics', 'live', 'players']) {
  await admin(path, { status: 401, token: 'x'.repeat(40) });
  db.exec('DELETE FROM admin_failures');
}
env.ADMIN_TOKEN = 'short';
await admin('analytics', { status: 404 });
env.ADMIN_TOKEN = randomHex(32);

// ------------------------------------------------------------- a busy one
const data = sample({ now });
db.exec(toSql(data));
const joinedOn = new Map(data.players.map((p) => [p.id, Math.floor(p.created_at / DAY)]));
const everything = [
  ...data.games.filter((g) => g.finished_at).map((g) => ({ kind: 'rated', at: g.finished_at, people: [[g.player_id, g.result]] })),
  ...data.practice.map((g) => ({ kind: 'casual', at: g.finished_at, people: [[g.player_id, g.result]] })),
  ...data.rapid_matches.filter((m) => m.finished).map((m) => ({ kind: 'rapid', at: m.finished,
    people: [[m.white, m.winner ? (m.winner === 'w' ? 'win' : 'loss') : 'draw'], [m.black, m.winner ? (m.winner === 'b' ? 'win' : 'loss') : 'draw']] })),
];
function count(inside) {
  const games = everything.filter((g) => inside(g.at));
  const people = new Set(), back = new Set();
  for (const g of games) for (const [id] of g.people) {
    people.add(id);
    if (Math.floor(g.at / DAY) > joinedOn.get(id)) back.add(id);
  }
  const kind = (k) => games.filter((g) => g.kind === k).length;
  return { rated: kind('rated'), casual: kind('casual'), rapid: kind('rapid'), active: people.size, back: back.size,
    players: data.players.filter((p) => inside(p.created_at)).length, profiles: data.accounts.filter((a) => inside(a.joined)).length };
}
const tally = (list, key) => {
  const out = {};
  for (const item of list) out[key(item)] = (out[key(item)] ?? 0) + 1;
  return out;
};

const today = Math.floor(now / DAY);
let checked = 0;
for (const days of ['7', '28', '84', '364', 'all']) {
  const r = await admin('analytics?days=' + days);
  const { from, step, count: bars } = r.range;
  assert.ok(bars >= 7 && bars <= 60, 'a readable number of bars');
  const t0 = from * DAY, recent = (t) => t >= t0;
  for (let i = 0; i < bars; i++) {
    const [a, b] = [t0 + i * step * DAY, t0 + (i + 1) * step * DAY];
    const expected = count((t) => t >= a && t < b);
    for (const [name, value] of Object.entries(expected)) { assert.equal(r.series[name][i], value, `${days}: ${name} bar ${i}`); checked++; }
    if (!r.before) continue;
    const gap = bars * step * DAY;
    const earlier = count((t) => t >= a - gap && t < b - gap);
    for (const [name, value] of Object.entries(earlier)) { assert.equal(r.before[name][i], value, `${days}: earlier ${name} bar ${i}`); checked++; }
  }
  assert.deepEqual(r.totals.now, count(recent), days + ' totals');
  if (days === 'all') {
    assert.equal(r.before, null);
    assert.equal(r.totals.then, null);
    assert.ok(t0 <= Math.min(...data.players.map((p) => p.created_at)), 'all time reaches the first player');
  } else {
    // The earlier window stops at the same time of day.
    const gap = days * DAY;
    assert.deepEqual(r.totals.then, count((t) => t >= t0 - gap && t < now - gap), days + ' comparison');
  }

  const games = everything.filter((g) => recent(g.at));
  const hours = Array(168).fill(0);
  for (const g of games) { const d = new Date(g.at * 1000); hours[((d.getUTCDay() + 6) % 7) * 24 + d.getUTCHours()]++; }
  assert.deepEqual(r.hours, hours, days + ' hours, Monday first');
  const each = Object.values(tally(games.flatMap((g) => g.people), ([id]) => id));
  assert.deepEqual(r.depth, [[1, 1], [2, 4], [5, 9], [10, 24], [25, 1e9]].map(([a, b]) => each.filter((n) => n >= a && n <= b).length));

  const rated = data.games.filter((g) => g.finished_at && recent(g.finished_at));
  assert.deepEqual(Object.fromEntries(r.levels.map((x) => [[x.level, x.color, x.result, x.reason], x.games])),
    tally(rated, (g) => [g.level, g.color, g.result, g.reason]));
  const played = rated.filter((g) => g.plies > 0 && g.reason !== 'abandon');
  assert.deepEqual(r.lengths, Array.from({ length: 7 }, (_, i) => played.filter((g) => Math.min(6, Math.floor((g.plies - 1) / 20)) === i).length));
  for (const t of r.typical) {
    const plies = played.filter((g) => g.level === t.level).map((g) => g.plies).sort((a, b) => a - b);
    const middle = (plies[(plies.length - 1) >> 1] + plies[plies.length >> 1]) / 2;
    assert.equal(t.plies, Math.round(middle), days + ' median length ' + t.level);
    assert.equal(t.games, plies.length);
  }
  assert.equal(r.dropped, data.games.filter((g) => !g.finished_at && g.started_at >= t0 && g.started_at <= now - 3600).length);
  assert.deepEqual(r.fair.scores, Array.from({ length: 5 }, (_, i) => rated.filter((g) => g.result !== 'loss' && Math.min(4, Math.floor(g.suspicion / 20)) === i).length));
  assert.deepEqual(Object.fromEntries(r.fair.flags.map((f) => [f.flag, f.games])), tally(rated.flatMap((g) => JSON.parse(g.flags)), (f) => f));
  assert.equal(r.casual.reduce((n, c) => n + c.games, 0), r.totals.now.casual);
  assert.equal(r.rapid.reduce((n, c) => n + c.games, 0), r.totals.now.rapid);

  const busiest = Math.max(0, ...each);
  assert.equal(r.top[0].games, busiest);
  for (const p of r.top) {
    const mine = games.flatMap((g) => g.people).filter(([id]) => id === p.id).map(([, result]) => result);
    assert.deepEqual([p.wins, p.draws, p.losses], ['win', 'draw', 'loss'].map((x) => mine.filter((y) => y === x).length));
  }
}

const r = await admin('analytics');
assert.equal(r.range.days, 28, 'four weeks by default');
for (const [i, c] of r.cohorts.entries()) {
  const group = data.players.filter((p) => { const d = joinedOn.get(p.id); return d >= c.day && d < c.day + 7; });
  assert.equal(c.day, today - 55 + i * 7);
  assert.equal(c.players, group.length);
  c.back.forEach((n, later) => {
    const [a, b] = [c.day + later * 7, c.day + later * 7 + 7];
    assert.equal(n, group.filter((p) => everything.some((g) => g.people.some(([id]) => id === p.id) && g.at >= a * DAY && g.at < b * DAY)).length, `week ${i}+${later}`);
  });
}
const standing = data.players.filter((p) => p.rated_games && !p.banned);
assert.deepEqual(Object.fromEntries(r.ratings.map((x) => [x.elo, x.players])), tally(standing, (p) => Math.floor(p.elo / 50) * 50));
assert.equal(r.accounts.profiles, data.accounts.length);
assert.equal(r.accounts.founders, Math.min(100, data.accounts.length));
assert.equal(r.accounts.invited, data.accounts.filter((a) => a.referred_by).length);
const progress = data.accounts.map((a) => JSON.parse(a.progress));
const solvers = progress.filter((p) => Object.keys(p.puzzles.solved).length);
assert.deepEqual(r.puzzles, { players: solvers.length, solved: solvers.reduce((n, p) => n + Object.keys(p.puzzles.solved).length, 0),
  clean: solvers.reduce((n, p) => n + Object.values(p.puzzles.solved).filter((x) => x === 'clean').length, 0) });
assert.deepEqual(Object.fromEntries(r.contracts.map((c) => [c.id, c.players])), tally(progress.flatMap((p) => Object.keys(p.contracts.contracts)), (x) => x));

// Opted-in browsers: everyone belongs to the source they first came from.
const firstVisit = new Map();
for (const a of data.activity.filter((x) => x.event === 'visit').sort((x, y) => x.day - y.day)) if (!firstVisit.has(a.visitor)) firstVisit.set(a.visitor, a);
assert.equal(r.visitors.sources.reduce((n, s) => n + s.visitors, 0), firstVisit.size);
for (const s of r.visitors.sources) for (const event of ['play', 'finish', 'puzzle', 'share', 'signup'])
  assert.equal(s[event], new Set(data.activity.filter((a) => a.event === event && firstVisit.get(a.visitor)?.source === s.source).map((a) => a.visitor)).size);
assert.equal(r.visitors.days.length, 30);
assert.equal(r.visitors.days.at(-1).day, today);
for (const d of r.visitors.days) assert.equal(d.visitors, new Set(data.activity.filter((a) => a.day === d.day).map((a) => a.visitor)).size);
for (const x of r.visitors.returns) {
  const eligible = [...firstVisit.values()].filter((v) => v.day + x.day < today);
  assert.equal(x.visitors, eligible.length);
  assert.equal(x.back, eligible.filter((v) => data.activity.some((a) => a.visitor === v.visitor && a.event === 'visit' && a.day === v.day + x.day)).length);
}

// Nothing private leaves with the numbers.
const sent = JSON.stringify([r, await admin('live'), await admin('players'), await admin('players/1')]);
for (const secret of [...data.players.flatMap((p) => [p.key_hash, p.ip_hash]), ...data.accounts.flatMap((a) => [a.login_hash, a.invite]),
  ...data.sessions.map((s) => s.digest), ...data.activity.map((a) => a.visitor)]) assert.ok(!sent.includes(secret));

// ------------------------------------------------------------ people, live
const list = await admin('players');
assert.equal(list.total, data.players.length);
assert.equal(list.players.length, 25);
const everyone = [];
for (let offset = 0; offset < list.total; offset += 25) everyone.push(...(await admin('players?sort=games&offset=' + offset)).players);
assert.equal(new Set(everyone.map((p) => p.id)).size, data.players.length, 'pages neither repeat nor skip anyone');
assert.ok(everyone.every((p, i) => !i || everyone[i - 1].games >= p.games));
for (const p of everyone) {
  const mine = everything.flatMap((g) => g.people.filter(([id]) => id === p.id).map(([, result]) => ({ kind: g.kind, result })));
  assert.deepEqual([p.games, p.rated, p.casual, p.rapid, p.wins], [mine.length, ...['rated', 'casual', 'rapid'].map((k) => mine.filter((m) => m.kind === k).length), mine.filter((m) => m.result === 'win').length]);
}
await admin('players?sort=drop', { status: 400 });
const underscored = data.players.find((p) => /_/.test(p.name) && data.games.some((g) => g.player_id === p.id && g.result));
assert.ok((await admin('players?q=' + encodeURIComponent(underscored.name.toUpperCase()))).players.some((p) => p.id === underscored.id));
assert.ok((await admin('games?status=all&player=' + encodeURIComponent(underscored.name))).games.some((g) => g.player_id === underscored.id), 'an underscore in a name can be searched');
assert.equal((await admin('players?q=%25')).total, 0, 'a percent sign is not a wildcard');
const sheet = await admin('players/' + underscored.id);
assert.equal(sheet.elo, underscored.elo);
assert.ok(sheet.games.every((g) => 'elo_delta' in g && 'accuracy' in g));

const quiet = await admin('live');
assert.equal(quiet.playing, 2);
assert.equal(quiet.to_review, data.games.filter((g) => g.suspicion >= 40 && !g.verdict).length);
assert.equal(quiet.oldest, Math.min(...data.games.filter((g) => g.suspicion >= 40 && !g.verdict).map((g) => g.finished_at)));
assert.equal(quiet.reports, data.rapid_reports.filter((x) => !x.reviewed).length);

// A report about a board that was lost can be closed, but not turned into a void.
const { reports } = await admin('rapid');
const stuck = reports.find((x) => !x.finished);
assert.equal(stuck.live, 0);
const decision = { match: stuck.match, reporter: stuck.reporter };
await admin('rapid', { data: { ...decision, voidGame: true }, status: 409 });
db.prepare('UPDATE rapid_matches SET created=?,started=? WHERE id=?').run(now - 300, now - 290, stuck.match);
assert.equal((await admin('live')).boards, 1);
await admin('rapid', { data: { ...decision, voidGame: false }, status: 409 });
db.prepare('UPDATE rapid_matches SET created=? WHERE id=?').run(now - 4000, stuck.match);
await admin('rapid', { data: { ...decision, voidGame: false } });
assert.equal((await admin('rapid')).reports.length, reports.length - 1);

// The log names the player behind each decision.
const judged = data.games.find((g) => g.result), outcast = data.players.find((p) => !p.banned && p.id !== judged.player_id);
await admin(`games/${judged.id}/review`, { data: { verdict: 'clean', note: '' } });
await admin(`players/${outcast.id}/ban`, { data: { banned: true } });
await admin('session', { status: 401, token: 'x'.repeat(40) });
assert.deepEqual((await admin('log')).log.slice(0, 3).map((row) => [row.action, row.name]),
  [['failed sign-in', null], ['ban', outcast.name], ['review', data.players.find((p) => p.id === judged.player_id).name]]);

// The page that is live today keeps working.
const old = await admin('metrics');
assert.ok(old.days && old.totals && old.retention && Number.isInteger(old.registrations));
assert.equal((await admin('stats')).games, data.games.filter((g) => g.result).length);
assert.ok(SIZES.quiet.days < 20);
console.log(`Admin analytics matched a plain count of the same rows (${checked} bars), with privacy, search and moderation checks.`);
