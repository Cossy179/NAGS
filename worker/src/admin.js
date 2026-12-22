import { moderateRapid } from './rapid.js';
import { metrics } from './metrics.js';
import { analytics, live, players } from './analytics.js';
// Admin API, used by web/admin.html and tools/anticheat.py.
//
//   GET  /api/admin/session                       -> {ok}              (checks the token)
//   GET  /api/admin/analytics, live, players      -> dashboard numbers, see analytics.js
//   GET  /api/admin/stats                         -> lifetime counts
//   GET  /api/admin/metrics                       -> the earlier 30-day summary
//   GET  /api/admin/games?status=&level=&player=&sort=&limit=&offset=
//   GET  /api/admin/games/:id                     -> full game record
//   POST /api/admin/games/:id/review   {verdict: clean|cheat|null, note}
//   POST /api/admin/games/:id/analysis {analysis}  (from tools/anticheat.py)
//   GET  /api/admin/players/:id                   -> player + their games
//   POST /api/admin/players/:id/ban    {banned: true|false}
//   GET  /api/admin/log                           -> recent admin actions, with the player's name
//
// Auth: "Authorization: Admin <token>", where the token is the ADMIN_TOKEN secret
// (`npx wrangler secret put ADMIN_TOKEN`, at least 32 random characters). With no
// secret set, every admin route answers 404. There are no cookies, so requests
// can't be forged cross-site. Wrong tokens lock the network out for 15 minutes
// after 5 tries, and all admin sign-ins are locked after 30 failures an hour.
import { fail, json, body, sha256, now, LEVELS } from './util.js';
import { FLAGS } from './anticheat.js';

const PER_IP_FAILURES = 5;
const PER_IP_WINDOW = 15 * 60;
const GLOBAL_FAILURES = 30;
const GLOBAL_WINDOW = 3600;

async function timingSafeEqualHex(a, b) {
  const enc = new TextEncoder();
  const x = enc.encode(a), y = enc.encode(b);
  if (x.length !== y.length) return false;
  if (crypto.subtle.timingSafeEqual) return crypto.subtle.timingSafeEqual(x, y);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

async function adminAuth(req, env) {
  const secret = env.ADMIN_TOKEN ?? '';
  if (secret.length < 32) fail(404, 'not found'); // admin disabled
  const ipHash = await sha256('ip:' + (req.headers.get('CF-Connecting-IP') ?? 'unknown'));
  const t = now();
  const [mine, all] = await env.DB.batch([
    env.DB.prepare('SELECT COUNT(*) AS n FROM admin_failures WHERE ip_hash = ? AND at > ?').bind(ipHash, t - PER_IP_WINDOW),
    env.DB.prepare('SELECT COUNT(*) AS n FROM admin_failures WHERE at > ?').bind(t - GLOBAL_WINDOW),
  ]);
  if (mine.results[0].n >= PER_IP_FAILURES || all.results[0].n >= GLOBAL_FAILURES) {
    fail(429, 'Too many failed sign-ins. Try again later.');
  }
  const m = (req.headers.get('Authorization') ?? '').match(/^Admin (\S{1,512})$/);
  // Compare digests so neither length nor content leaks through timing.
  const ok = !!m && (await timingSafeEqualHex(await sha256('admin:' + m[1]), await sha256('admin:' + secret)));
  if (!ok) {
    await env.DB.batch([
      env.DB.prepare('INSERT INTO admin_failures (ip_hash, at) VALUES (?, ?)').bind(ipHash, t),
      env.DB.prepare('DELETE FROM admin_failures WHERE at < ?').bind(t - 86400),
      env.DB.prepare('INSERT INTO admin_log (at, ip_hash, action) VALUES (?, ?, ?)').bind(t, ipHash, 'failed sign-in'),
    ]);
    fail(401, 'invalid admin token');
  }
  return { ipHash };
}

const log = (env, who, action, detail) => env.DB.prepare('INSERT INTO admin_log (at, ip_hash, action, detail) VALUES (?, ?, ?, ?)')
  .bind(now(), who.ipHash, action, detail == null ? null : String(detail).slice(0, 500)).run();

const ID_RE = /^[0-9a-f]{24}$/;
const parse = (s, fallback) => { try { return s == null ? fallback : JSON.parse(s); } catch { return fallback; } };
const gameOut = (g) => ({ ...g, flags: parse(g.flags, []), times: parse(g.times, null), analysis: parse(g.analysis, null) });

export async function adminRoute(req, env, parts) {
  const who = await adminAuth(req, env);
  const [a, b, c] = parts;
  const get = req.method === 'GET', post = req.method === 'POST';
  let res;
  if (get && a === 'session' && !b) res = json({ ok: true, flags: FLAGS, levels: LEVELS });
  else if ((get || post) && a === 'rapid' && !b) res = await moderateRapid(req,env,who);
  else if (get && a === 'metrics' && !b) res = await metrics(env);
  else if (get && a === 'analytics' && !b) res = await analytics(req, env);
  else if (get && a === 'live' && !b) res = await live(env);
  else if (get && a === 'players' && !b) res = await players(req, env);
  else if (get && a === 'stats' && !b) res = await stats(env);
  else if (get && a === 'games' && !b) res = await listGames(req, env);
  else if (get && a === 'games' && b && !c) res = await getGame(env, b);
  else if (post && a === 'games' && b && c === 'review') res = await review(req, env, who, b);
  else if (post && a === 'games' && b && c === 'analysis') res = await analysis(req, env, who, b);
  else if (get && a === 'players' && b && !c) res = await getPlayer(env, b);
  else if (post && a === 'players' && b && c === 'ban') res = await ban(req, env, who, b);
  else if (get && a === 'log' && !b) res = await auditLog(env);
  else fail(404, 'not found');
  res.headers.set('Cache-Control', 'no-store');
  return res;
}

async function stats(env) {
  const row = await env.DB.prepare(`SELECT COUNT(*) AS games,
      SUM(result = 'win') AS wins, SUM(result = 'draw') AS draws, SUM(result = 'loss') AS losses,
      SUM(suspicion >= 40 AND verdict IS NULL) AS to_review,
      SUM(verdict = 'cheat') AS cheats, SUM(verdict = 'clean') AS cleared,
      (SELECT COUNT(*) FROM players) AS players, (SELECT COUNT(*) FROM players WHERE banned = 1) AS banned
    FROM games WHERE result IS NOT NULL`).first();
  return json(row);
}

async function listGames(req, env) {
  const q = new URL(req.url).searchParams;
  const where = ['g.result IS NOT NULL'], args = [];
  const status = q.get('status') ?? 'flagged';
  if (status === 'flagged') where.push('g.suspicion >= 40 AND g.verdict IS NULL');
  else if (status === 'unreviewed') where.push('g.verdict IS NULL');
  else if (status === 'cheat' || status === 'clean') { where.push('g.verdict = ?'); args.push(status); }
  else if (status === 'wins') where.push(`g.result = 'win'`);
  else if (status !== 'all') fail(400, 'unknown status');
  const level = q.get('level');
  if (level) { if (!LEVELS[level]) fail(400, 'unknown level'); where.push('g.level = ?'); args.push(level); }
  const player = (q.get('player') ?? '').trim();
  if (player) { where.push('instr(p.name_key, ?) > 0'); args.push(player.toLowerCase()); }
  const sort = q.get('sort') === 'suspicion' ? 'g.suspicion DESC, g.finished_at DESC' : 'g.finished_at DESC';
  const limit = Math.min(Math.max(parseInt(q.get('limit') ?? '50', 10) || 50, 1), 200);
  const offset = Math.max(parseInt(q.get('offset') ?? '0', 10) || 0, 0);
  const { results } = await env.DB.prepare(`SELECT g.id, g.player_id, p.name, p.banned, g.level, g.color, g.result, g.reason,
        g.plies, g.started_at, g.finished_at, g.suspicion, g.flags, g.verdict, g.analysis IS NOT NULL AS analysed
      FROM games g JOIN players p ON p.id = g.player_id
      WHERE ${where.join(' AND ')} ORDER BY ${sort} LIMIT ? OFFSET ?`).bind(...args, limit + 1, offset).all();
  return json({ games: results.slice(0, limit).map((g) => ({ ...g, flags: parse(g.flags, []) })), more: results.length > limit });
}

async function getGame(env, id) {
  if (!ID_RE.test(id)) fail(404, 'no such game');
  const g = await env.DB.prepare(`SELECT g.*, p.name, p.banned FROM games g JOIN players p ON p.id = g.player_id
      WHERE g.id = ?`).bind(id).first();
  if (!g) fail(404, 'no such game');
  return json(gameOut(g));
}

async function review(req, env, who, id) {
  if (!ID_RE.test(id)) fail(404, 'no such game');
  const { verdict, note } = await body(req);
  if (verdict !== null && verdict !== 'clean' && verdict !== 'cheat') fail(400, 'verdict must be clean, cheat or null');
  const r = await env.DB.prepare('UPDATE games SET verdict = ?, review_note = ?, reviewed_at = ? WHERE id = ? AND result IS NOT NULL')
    .bind(verdict, note == null ? null : String(note).slice(0, 1000), verdict ? now() : null, id).run();
  if (!r.meta.changes) fail(404, 'no such game');
  await log(env, who, 'review', `${id} -> ${verdict ?? 'unreviewed'}`);
  return json({ ok: true });
}

async function analysis(req, env, who, id) {
  if (!ID_RE.test(id)) fail(404, 'no such game');
  const { analysis: a } = await body(req);
  if (!a || typeof a !== 'object') fail(400, 'analysis must be an object');
  const text = JSON.stringify(a);
  if (text.length > 20000) fail(400, 'analysis too large');
  // The analyser may raise a game's suspicion (never lower it below the live checks).
  const bump = Math.max(0, Math.min(100, Number(a.suspicion) || 0));
  const r = await env.DB.prepare('UPDATE games SET analysis = ?, suspicion = MAX(suspicion, ?) WHERE id = ? AND result IS NOT NULL')
    .bind(text, bump, id).run();
  if (!r.meta.changes) fail(404, 'no such game');
  await log(env, who, 'analysis', `${id} suspicion ${bump}`);
  return json({ ok: true });
}

async function getPlayer(env, id) {
  if (!/^\d{1,12}$/.test(id)) fail(404, 'no such player');
  const p = await env.DB.prepare(`SELECT p.id, p.name, p.banned, p.created_at, p.elo, p.rated_games, a.member, a.joined, a.rapid_elo,
      (SELECT COUNT(*) FROM accounts WHERE referred_by = p.id) AS invited,
      (SELECT COUNT(*) FROM practice WHERE player_id = p.id) AS casual,
      (SELECT COUNT(*) FROM rapid_matches WHERE finished IS NOT NULL AND (white = p.id OR black = p.id)) AS rapid
      FROM players p LEFT JOIN accounts a ON a.player_id = p.id WHERE p.id = ?`).bind(+id).first();
  if (!p) fail(404, 'no such player');
  const { results } = await env.DB.prepare(`SELECT id, level, color, result, reason, plies, finished_at, suspicion, flags, verdict,
      elo_delta, accuracy FROM games WHERE player_id = ? AND result IS NOT NULL ORDER BY finished_at DESC LIMIT 200`).bind(p.id).all();
  return json({ ...p, games: results.map((g) => ({ ...g, flags: parse(g.flags, []) })) });
}

async function ban(req, env, who, id) {
  if (!/^\d{1,12}$/.test(id)) fail(404, 'no such player');
  const { banned } = await body(req);
  if (typeof banned !== 'boolean') fail(400, 'banned must be true or false');
  const r = await env.DB.prepare('UPDATE players SET banned = ? WHERE id = ?').bind(banned ? 1 : 0, +id).run();
  if (!r.meta.changes) fail(404, 'no such player');
  await log(env, who, banned ? 'ban' : 'unban', id);
  return json({ ok: true });
}

async function auditLog(env) {
  const { results } = await env.DB.prepare(`SELECT l.at, l.ip_hash, l.action, l.detail, p.name FROM admin_log l
      LEFT JOIN games g ON l.action IN ('review', 'analysis') AND g.id = substr(l.detail, 1, 24)
      LEFT JOIN players p ON p.id = IIF(l.action IN ('ban', 'unban'), CAST(l.detail AS INTEGER), g.player_id)
      ORDER BY l.id DESC LIMIT 100`).all();
  return json({ log: results.map((r) => ({ ...r, ip_hash: r.ip_hash?.slice(0, 8) })) });
}
