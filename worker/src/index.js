// NAGS leaderboard API (Cloudflare Worker + D1).
//
//   POST /api/players            {name}                     -> {id, name, key}
//   POST /api/games              {level, color}             -> {id}        (auth)
//   POST /api/games/:id/finish   {moves: [uci...]}          -> {result}    (auth)
//   POST /api/games/:id/resign                              -> {result}    (auth)
//   GET  /api/leaderboard                                   -> {winners, losers, recent, totals}
//   (every finished game updates the player's Elo rating against that level's engine Elo)
//   GET  /api/me                                            -> stats       (auth)
//
// Auth: "Authorization: Bearer <id>.<key>" with the key from POST /api/players.
// Results are not taken on trust: the server replays the moves, checks they are
// legal and end the game, and checks the game took at least as long as the
// engine needs to think at that level. Starting a new game while another is
// unfinished records the old one as a loss, so refreshing can't dodge a defeat.
import { Chess } from 'chess.js';

// elo: the rating the engine plays at on each level (estimates, for scoring).
export const LEVELS = {
  casual: { ms: 100, weight: 1, elo: 1400 },
  club: { ms: 500, weight: 2, elo: 1800 },
  expert: { ms: 2000, weight: 4, elo: 2200 },
  master: { ms: 6000, weight: 8, elo: 2500 },
};
const PROVISIONAL_GAMES = 10;
const NAME_RE = /^[A-Za-z0-9_][A-Za-z0-9_ .-]{1,14}[A-Za-z0-9_.]$/;
const MIN_SECONDS_BETWEEN_GAMES = 3;
// The engine must have had at least this share of its think time per move.
const TIME_SLACK = 0.6;

export default {
  async fetch(req, env) {
    const cors = corsHeaders(req, env);
    if (req.method === 'OPTIONS') return new Response(null, { status: 204, headers: cors });
    try {
      const res = await route(req, env);
      for (const [k, v] of Object.entries(cors)) res.headers.set(k, v);
      return res;
    } catch (e) {
      const status = e instanceof HttpError ? e.status : 500;
      if (status === 500) console.error(e);
      return json({ error: status === 500 ? 'internal error' : e.message }, status, cors);
    }
  },
};

class HttpError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}
const fail = (status, message) => { throw new HttpError(status, message); };

function corsHeaders(req, env) {
  const origin = req.headers.get('Origin') ?? '';
  const allowed = (env.ALLOWED_ORIGINS ?? '').split(',').map((s) => s.trim());
  return {
    'Access-Control-Allow-Origin': allowed.includes(origin) ? origin : allowed[0] ?? '',
    'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    'Access-Control-Max-Age': '86400',
    Vary: 'Origin',
  };
}

function json(body, status = 200, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...headers } });
}

async function body(req) {
  try { return await req.json(); } catch { fail(400, 'invalid JSON body'); }
}

async function sha256(text) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
}
function randomHex(bytes) {
  return [...crypto.getRandomValues(new Uint8Array(bytes))].map((b) => b.toString(16).padStart(2, '0')).join('');
}
const now = () => Math.floor(Date.now() / 1000);

async function auth(req, env) {
  const m = (req.headers.get('Authorization') ?? '').match(/^Bearer (\d+)\.([0-9a-f]{64})$/);
  if (!m) fail(401, 'missing or malformed credentials');
  const player = await env.DB.prepare('SELECT id, name, key_hash FROM players WHERE id = ?').bind(+m[1]).first();
  if (!player || player.key_hash !== (await sha256(m[2]))) fail(401, 'unknown player');
  return player;
}

async function route(req, env) {
  const { pathname } = new URL(req.url);
  const parts = pathname.replace(/\/+$/, '').split('/').filter(Boolean); // ['api', ...]
  if (parts[0] !== 'api') fail(404, 'not found');
  const [, a, b, c] = parts;

  if (req.method === 'GET' && a === 'leaderboard' && !b) return leaderboard(env);
  if (req.method === 'GET' && a === 'me' && !b) return me(req, env);
  if (req.method === 'POST' && a === 'players' && !b) return createPlayer(req, env);
  if (req.method === 'POST' && a === 'games' && !b) return startGame(req, env);
  if (req.method === 'POST' && a === 'games' && b && c === 'finish') return finishGame(req, env, b);
  if (req.method === 'POST' && a === 'games' && b && c === 'resign') return resignGame(req, env, b);
  fail(404, 'not found');
}

async function createPlayer(req, env) {
  const { name: raw } = await body(req);
  const name = String(raw ?? '').trim().replace(/\s+/g, ' ');
  if (!NAME_RE.test(name)) fail(400, 'Names are 3–16 characters: letters, numbers, spaces, _ . -');
  const ipHash = await sha256('ip:' + (req.headers.get('CF-Connecting-IP') ?? 'unknown'));
  const recent = await env.DB.prepare('SELECT COUNT(*) AS n FROM players WHERE ip_hash = ? AND created_at > ?')
    .bind(ipHash, now() - 86400).first();
  if (recent.n >= +(env.SIGNUPS_PER_IP_PER_DAY ?? 5)) fail(429, 'Too many new names from this network today');
  const key = randomHex(32);
  try {
    const row = await env.DB.prepare(
      'INSERT INTO players (name, name_key, key_hash, ip_hash, created_at) VALUES (?, ?, ?, ?, ?) RETURNING id')
      .bind(name, name.toLowerCase(), await sha256(key), ipHash, now()).first();
    return json({ id: row.id, name, key }, 201);
  } catch (e) {
    if (String(e).includes('UNIQUE')) fail(409, 'That name is taken');
    throw e;
  }
}

async function startGame(req, env) {
  const player = await auth(req, env);
  const { level, color } = await body(req);
  if (!LEVELS[level]) fail(400, 'unknown level');
  if (color !== 'w' && color !== 'b') fail(400, 'color must be w or b');
  const last = await env.DB.prepare('SELECT MAX(started_at) AS t FROM games WHERE player_id = ?').bind(player.id).first();
  if (last.t && now() - last.t < MIN_SECONDS_BETWEEN_GAMES) fail(429, 'Slow down a little');
  const id = randomHex(12);
  await env.DB.batch([
    // An unfinished game left behind counts as a loss.
    env.DB.prepare(`UPDATE games SET result = 'loss', reason = 'abandon', finished_at = ?
                    WHERE player_id = ? AND result IS NULL`).bind(now(), player.id),
    env.DB.prepare('INSERT INTO games (id, player_id, level, color, started_at) VALUES (?, ?, ?, ?, ?)')
      .bind(id, player.id, level, color, now()),
  ]);
  await rate(env, player.id); // rates an abandoned game, if any
  return json({ id }, 201);
}

async function openGame(env, player, id) {
  const game = await env.DB.prepare('SELECT * FROM games WHERE id = ? AND player_id = ?').bind(id, player.id).first();
  if (!game) fail(404, 'no such game');
  if (game.result) fail(409, 'game already finished');
  return game;
}

// Replays the moves and works out how the game ended. Exported for tests.
export function judge(moves, color) {
  if (!Array.isArray(moves) || moves.length > 1000) fail(400, 'moves must be an array of UCI moves');
  const chess = new Chess();
  for (const m of moves) {
    if (typeof m !== 'string' || !/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(m)) fail(400, 'bad move ' + m);
    try { chess.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] }); } catch { fail(400, 'illegal move ' + m); }
  }
  if (!chess.isGameOver()) fail(400, 'the game is not over');
  if (chess.isCheckmate()) return { result: chess.turn() === color ? 'loss' : 'win', reason: 'checkmate' };
  const reason = chess.isStalemate() ? 'stalemate' : chess.isThreefoldRepetition() ? 'repetition'
    : chess.isInsufficientMaterial() ? 'material' : 'fifty';
  return { result: 'draw', reason };
}

// Elo update for one game. K is larger while the rating is provisional.
export function eloDelta(rating, ratedGames, level, result) {
  const expected = 1 / (1 + 10 ** ((LEVELS[level].elo - rating) / 400));
  const score = result === 'win' ? 1 : result === 'draw' ? 0.5 : 0;
  const k = ratedGames < PROVISIONAL_GAMES ? 40 : 20;
  return Math.round(k * (score - expected) * 10) / 10;
}

// Applies Elo to a player's finished-but-unrated games, oldest first.
async function rate(env, playerId) {
  const [p, games] = await env.DB.batch([
    env.DB.prepare('SELECT elo, rated_games FROM players WHERE id = ?').bind(playerId),
    env.DB.prepare(`SELECT id, level, result FROM games WHERE player_id = ? AND result IS NOT NULL
                    AND elo_delta IS NULL ORDER BY finished_at, started_at`).bind(playerId),
  ]);
  if (!games.results.length) return null;
  let { elo, rated_games: n } = p.results[0];
  const stmts = [];
  let last = 0;
  for (const g of games.results) {
    last = eloDelta(elo, n, g.level, g.result);
    elo = Math.round((elo + last) * 10) / 10; n++;
    stmts.push(env.DB.prepare('UPDATE games SET elo_delta = ? WHERE id = ?').bind(last, g.id));
  }
  stmts.push(env.DB.prepare('UPDATE players SET elo = ?, rated_games = ? WHERE id = ?').bind(elo, n, playerId));
  await env.DB.batch(stmts);
  return { elo, elo_delta: last };
}

// Rates games left unrated (old games, abandons recorded at the next start).
async function rateBacklog(env) {
  const rows = await env.DB.prepare(`SELECT DISTINCT player_id FROM games
                                     WHERE result IS NOT NULL AND elo_delta IS NULL LIMIT 50`).all();
  for (const r of rows.results) await rate(env, r.player_id);
}

async function finishGame(req, env, id) {
  const player = await auth(req, env);
  const game = await openGame(env, player, id);
  const { moves } = await body(req);
  const { result, reason } = judge(moves, game.color);
  // The engine plays every other ply; it needed (at least) its think time for each.
  const engineMoves = game.color === 'w' ? Math.floor(moves.length / 2) : Math.ceil(moves.length / 2);
  const minSeconds = (engineMoves * LEVELS[game.level].ms * TIME_SLACK) / 1000;
  if (now() - game.started_at + 1 < minSeconds) fail(400, 'that game finished faster than the engine can think');
  await env.DB.prepare('UPDATE games SET result = ?, reason = ?, plies = ?, finished_at = ? WHERE id = ?')
    .bind(result, reason, moves.length, now(), id).run();
  return json({ result, reason, ...(await rate(env, player.id)) });
}

async function resignGame(req, env, id) {
  const player = await auth(req, env);
  await openGame(env, player, id);
  await env.DB.prepare(`UPDATE games SET result = 'loss', reason = 'resign', finished_at = ? WHERE id = ?`)
    .bind(now(), id).run();
  return json({ result: 'loss', reason: 'resign', ...(await rate(env, player.id)) });
}

// Points: a win is worth the level's weight, a draw half of it, a loss nothing.
const POINTS_SQL = `SUM(CASE g.result
    WHEN 'win' THEN w.weight WHEN 'draw' THEN w.weight / 2.0 ELSE 0 END)`;
const WEIGHTS_CTE = `WITH w(level, weight) AS (VALUES ${Object.entries(LEVELS).map(([k, v]) => `('${k}', ${v.weight})`).join(', ')})`;
const STATS_SQL = `${WEIGHTS_CTE}
  SELECT p.id, p.name, ROUND(p.elo) AS elo,
         COUNT(*) AS games,
         SUM(g.result = 'win') AS wins, SUM(g.result = 'loss') AS losses, SUM(g.result = 'draw') AS draws,
         ${POINTS_SQL} AS points,
         MAX(CASE WHEN g.result = 'win' THEN w.weight ELSE 0 END) AS best_weight,
         MAX(g.finished_at) AS last_played
  FROM games g JOIN players p ON p.id = g.player_id JOIN w ON w.level = g.level
  WHERE g.result IS NOT NULL`;

async function leaderboard(env) {
  await rateBacklog(env);
  const [winners, losers, recent, totals, ratings] = await env.DB.batch([
    env.DB.prepare(`${STATS_SQL} GROUP BY p.id HAVING wins > 0 OR draws > 0
                    ORDER BY points DESC, wins DESC, losses ASC, last_played ASC LIMIT 25`),
    env.DB.prepare(`${STATS_SQL} GROUP BY p.id HAVING losses > 0
                    ORDER BY losses DESC, wins ASC, last_played DESC LIMIT 25`),
    env.DB.prepare(`SELECT p.name, g.elo_delta, g.level, g.color, g.result, g.reason, g.plies, g.finished_at
                    FROM games g JOIN players p ON p.id = g.player_id
                    WHERE g.result IS NOT NULL ORDER BY g.finished_at DESC LIMIT 20`),
    env.DB.prepare(`SELECT COUNT(*) AS games, SUM(result = 'win') AS player_wins, SUM(result = 'loss') AS engine_wins,
                           SUM(result = 'draw') AS draws, COUNT(DISTINCT player_id) AS players,
                           (SELECT COUNT(*) FROM games WHERE result IS NULL AND started_at > ?) AS live
                    FROM games WHERE result IS NOT NULL`).bind(now() - 3600),
    env.DB.prepare(`${STATS_SQL} GROUP BY p.id ORDER BY p.elo DESC, games DESC, last_played ASC LIMIT 25`),
  ]);
  const clean = (rows) => rows.results.map(({ id, best_weight, ...r }) => ({
    ...r, best_level: Object.keys(LEVELS).find((k) => LEVELS[k].weight === best_weight) ?? null,
  }));
  return json({
    ratings: clean(ratings), winners: clean(winners), losers: clean(losers), recent: recent.results, totals: totals.results[0],
    levels: LEVELS, updated: now(),
  }, 200, { 'Cache-Control': 'no-store' });
}

async function me(req, env) {
  const player = await auth(req, env);
  const stats = await env.DB.prepare(`${STATS_SQL} AND p.id = ? GROUP BY p.id`).bind(player.id).first();
  const { elo } = await env.DB.prepare('SELECT ROUND(elo) AS elo FROM players WHERE id = ?').bind(player.id).first();
  return json({ name: player.name, ...(stats ?? { games: 0, wins: 0, losses: 0, draws: 0, points: 0 }), elo });
}
