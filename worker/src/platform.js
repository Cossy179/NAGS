import { rapid } from './rapid.js';
import { fail, json, body, now, randomHex, sha256 } from './util.js';
import { consume, identity, limit, providers } from './identity.js';
import { track } from './metrics.js';

const keyHash = (key) => sha256('login:' + key);
const active =
  'SELECT a.member,a.invite,p.id,p.name FROM accounts a JOIN players p ON p.id=a.player_id WHERE p.id=?';
const byPlayer = (env, id) => env.DB.prepare(active).bind(id).first();
const avatarCodes = ['N', 'K', 'Q', 'B', 'P', 'R'];

async function session(env, id, loginKey) {
  const member = await byPlayer(env, id);
  if (!member) fail(401, 'Account unavailable');
  const key = randomHex(32);
  const expires = now() + 30 * 86400;
  await env.DB.prepare('INSERT INTO sessions VALUES (?,?,?)')
    .bind(await sha256(key), id, expires)
    .run();
  return json({ player: { ...member, key, expires }, loginKey });
}

async function register(req, env, data, auth, namePattern) {
  const existing = req.headers.has('Authorization') ? await auth(req, env) : null;
  if (existing?.banned) fail(403, 'Account suspended');
  if (existing?.member) fail(409, 'Already registered');
  const name =
    existing?.name ||
    String(data.name || '')
      .trim()
      .replace(/\s+/g, ' ');
  if (!namePattern.test(name)) fail(400, 'Use 3–16 letters, digits, spaces, underscores, dots or hyphens.');
  const ip = req.headers.get('CF-Connecting-IP') || 'local';
  await limit(env, 'registration', ip, +(env.SIGNUPS_PER_IP_PER_DAY || 5), 86400);
  const db = env.DB;
  const loginKey = randomHex(24);
  const invite = randomHex(8);
  const referral = typeof data.ref === 'string' ? data.ref : '';
  const provider = data.proof ? data.provider : null;
  if ((data.proof || data.provider) && !['email', 'google'].includes(provider)) fail(400, 'Invalid provider');
  if (
    await db
      .prepare('SELECT 1 FROM players WHERE name_key=? AND id<>?')
      .bind(name.toLowerCase(), existing?.id || 0)
      .first()
  )
    fail(409, 'Name already registered. Sign in or choose a different name.');
  const proof = provider ? await consume(env, 'verified-' + provider, data.proof, data.secret) : null;
  const stmts = [];
  // D1 batches are transactional. On upgrade, require the original credential
  // inside the transaction too. Rotate it so a legacy key cannot access history.
  const oldHash = existing?.key_hash || randomHex(32);
  if (!existing) {
    stmts.push(
      db
        .prepare('INSERT INTO players(name,name_key,key_hash,ip_hash,created_at) VALUES (?,?,?,?,?)')
        .bind(name, name.toLowerCase(), oldHash, await sha256('ip:' + ip), now())
    );
  }
  stmts.push(
    db
      .prepare(
        `INSERT INTO accounts(player_id,login_hash,identity_hash,provider,joined,invite,referred_by)
    VALUES ((SELECT id FROM players WHERE name_key=? AND key_hash=? AND banned=0),?,?,?,?,?,
      (SELECT player_id FROM accounts WHERE invite=?))`
      )
      .bind(name.toLowerCase(), oldHash, await keyHash(loginKey), proof, provider, now(), invite, referral)
  );
  stmts.push(
    db
      .prepare('UPDATE players SET key_hash=? WHERE name_key=? AND key_hash=? RETURNING id')
      .bind(randomHex(32), name.toLowerCase(), oldHash)
  );
  try {
    const rows = await db.batch(stmts);
    return session(env, rows.at(-1).results[0].id, loginKey);
  } catch (e) {
    if (/UNIQUE|NOT NULL/.test(String(e)))
      fail(409, 'Name or identity already registered. Sign in or choose a different name.');
    throw e;
  }
}

async function overview(env, id) {
  const [profile, days, stats, reviews, opponents] = await env.DB.batch([
    env.DB.prepare(
      `SELECT p.name,ROUND(p.elo) elo,p.rated_games,a.member,a.joined,a.avatar,a.vote,a.provider,a.invite,
      (SELECT COUNT(*) FROM accounts WHERE referred_by=p.id) referrals,
      CASE WHEN p.rated_games>0 AND p.banned=0 THEN 1+(SELECT COUNT(*) FROM players
        WHERE banned=0 AND rated_games>0 AND ROUND(elo)>ROUND(p.elo)) END rank
      FROM accounts a JOIN players p ON p.id=a.player_id WHERE p.id=?`
    ).bind(id),
    env.DB.prepare(
      `SELECT DISTINCT CAST(finished_at/86400 AS INTEGER) day FROM (
      SELECT finished_at FROM practice WHERE player_id=? UNION ALL
      SELECT finished_at FROM games WHERE player_id=? AND result IS NOT NULL AND verdict IS NOT 'cheat'
    ) ORDER BY day DESC`
    ).bind(id, id),
    env.DB.prepare(
      `SELECT COUNT(*) games, COUNT(CASE WHEN result='win' THEN 1 END) wins,
      COUNT(CASE WHEN result='loss' THEN 1 END) losses, COUNT(CASE WHEN result='draw' THEN 1 END) draws,
      ROUND(AVG(accuracy),1) accuracy FROM (
      SELECT result,accuracy FROM practice WHERE player_id=? UNION ALL
      SELECT result,accuracy FROM games WHERE player_id=? AND result IS NOT NULL AND verdict IS NOT 'cheat')`
    ).bind(id, id),
    env.DB.prepare(
      `SELECT accuracy FROM (
      SELECT finished_at,id,accuracy FROM practice WHERE player_id=? AND accuracy IS NOT NULL UNION ALL
      SELECT finished_at,id,accuracy FROM games WHERE player_id=? AND accuracy IS NOT NULL AND verdict IS NOT 'cheat'
    ) ORDER BY finished_at DESC,id DESC LIMIT 12`
    ).bind(id, id),
    env.DB.prepare(
      `SELECT opponent, COUNT(*) games,SUM(result='win') wins, SUM(result='draw') draws,
      SUM(result='loss') losses FROM practice JOIN accounts USING(player_id)
      WHERE player_id=? AND member<=100 GROUP BY opponent ORDER BY games DESC,opponent LIMIT 5`
    ).bind(id),
  ]);
  let bestStreak = 0,
    run = 0,
    previous;
  for (const { day } of days.results) {
    run = previous === day + 1 ? run + 1 : 1;
    bestStreak = Math.max(bestStreak, run);
    previous = day;
  }
  let streak = 0;
  const latest = days.results[0]?.day;
  if (latest >= Math.floor(now() / 86400) - 1) {
    for (const { day } of days.results) {
      if (latest - streak !== day) break;
      streak++;
    }
  }
  return json({
    ...profile.results[0],
    ...stats.results[0],
    streak,
    bestStreak,
    reviews: reviews.results.map((r) => r.accuracy).reverse(),
    opponents: opponents.results,
  });
}

async function history(req, env, id) {
  const page = Number(new URL(req.url).searchParams.get('page') || 0);
  if (!Number.isSafeInteger(page) || page < 0 || page > 100000) fail(400, 'Invalid page');
  const { results } = await env.DB.prepare(
    `SELECT * FROM (
    SELECT id,finished_at,color,opponent,mode,result,moves,accuracy,NULL delta FROM practice WHERE player_id=?
    UNION ALL SELECT id,finished_at,color,level,'rated',result,moves,accuracy,elo_delta FROM games
      WHERE player_id=? AND result IS NOT NULL AND verdict IS NOT 'cheat'
    ) ORDER BY finished_at DESC,id DESC LIMIT 11 OFFSET ?`
  )
    .bind(id, id, page * 10)
    .all();
  return json({ games: results.slice(0, 10), more: results.length > 10 });
}

// Private search across completed games. Keep bot statistics and ratings separate.
async function library(req,env,id) {
  const params=new URL(req.url).searchParams;
  const page=Number(params.get('page') || 0);
  if (!Number.isInteger(page) || page<0 || page>100000) fail(400,'Invalid page');
  const query=(params.get('q') || '').trim().toLowerCase().slice(0,80);
  const {results}=await env.DB.prepare(`SELECT * FROM (
    SELECT id,finished_at,color,opponent,mode,result,moves FROM practice WHERE player_id=?
    UNION ALL SELECT id,finished_at,color,level,'rated',result,moves FROM games
      WHERE player_id=? AND finished_at IS NOT NULL AND verdict IS NOT 'cheat'
    UNION ALL SELECT m.id,m.finished,CASE WHEN white=? THEN 'w' ELSE 'b' END,p.name,
      CASE WHEN m.rated THEN 'ranked rapid' ELSE 'public rapid' END,
      CASE WHEN m.winner IS NULL THEN 'draw' WHEN (m.winner='w')=(white=?) THEN 'win' ELSE 'loss' END,m.moves
      FROM rapid_matches m JOIN players p ON p.id=CASE WHEN white=? THEN black ELSE white END
      WHERE (white=? OR black=?) AND finished IS NOT NULL AND voided=0
    ) WHERE instr(lower(opponent||' '||mode||' '||result||' '||coalesce(moves,'')||' '||date(finished_at,'unixepoch')),?)>0
    ORDER BY finished_at DESC,id DESC LIMIT 26 OFFSET ?`)
    .bind(id,id,id,id,id,id,id,query,page*25).all();
  return json({games:results.slice(0,25),more:results.length>25});
}

async function practice(env, player, data, replay) {
  const { id, color, moves, opponent, mode, resigned, accuracy } = data;
  if (
    typeof id !== 'string' ||
    !/^[a-f0-9]{32}$/.test(id) ||
    !['w', 'b'].includes(color) ||
    !['practice', 'challenge', 'contract'].includes(mode) ||
    typeof opponent !== 'string' ||
    !/^[\w .-]{1,40}$/.test(opponent) ||
    !Array.isArray(moves) ||
    !moves.length ||
    moves.length > 500
  )
    fail(400, 'Invalid game');
  const game = replay(moves);
  if (!game.isGameOver() && resigned !== true) fail(400, 'Game still in progress');
  const result = game.isCheckmate()
    ? game.turn() === color
      ? 'loss'
      : 'win'
    : game.isDraw()
      ? 'draw'
      : 'loss';
  await env.DB.prepare(
    `INSERT INTO practice(player_id,id,finished_at,color,opponent,mode,result,moves,accuracy)
    VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(player_id,id) DO UPDATE SET accuracy=COALESCE(excluded.accuracy,practice.accuracy)
    WHERE practice.moves=excluded.moves`
  )
    .bind(
      player.id,
      id,
      now(),
      color,
      opponent,
      mode,
      result,
      moves.join(' '),
      Number.isFinite(accuracy) && accuracy >= 0 && accuracy <= 100 ? accuracy : null
    )
    .run();
  return json({ result });
}

// Only accept the typed maps emitted by puzzles.js and contracts.js. In
// particular, never sync arbitrary strings into another device's UI.
function validProgress(value) {
  const object = (v) => v && typeof v === 'object' && !Array.isArray(v);
  const count = (v) => Number.isSafeInteger(v) && v >= 0;
  const date = (v) => typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v);
  const key = (v) => typeof v === 'string' && /^[a-z0-9_-]{1,40}$/i.test(v) && !(v in Object.prototype);
  const map = (test, check) => (v) => object(v) && Object.entries(v).every(([k, x]) => test(k) && check(x));
  const fields = (schema) => (v) =>
    object(v) && Object.entries(v).every(([k, x]) => Object.hasOwn(schema, k) && schema[k](x));
  const yes = (v) => v === true;
  return fields({
    puzzles: fields({
      solved: map(key, (v) => ['clean', 'assisted'].includes(v)),
      failed: map(key, yes),
      revealed: map(key, yes),
      daily: map(date, yes),
      dailyRevealed: map(date, yes),
      streak: count,
      best: count,
      changed: count,
    }),
    contracts: fields({
      contracts: map(key, fields({ count, first: date, last: date })),
      daily: map(date, key),
      changed: count,
    }),
  })(value);
}

async function progress(env, id, data) {
  const db = env.DB;
  if (data) {
    const value = JSON.stringify(data.progress || {});
    if (value.length > 64000 || !validProgress(data.progress) || !Number.isSafeInteger(data.revision))
      fail(400, 'Invalid progress');
    const row = await db
      .prepare(
        `UPDATE accounts SET progress=?,revision=revision+1
      WHERE player_id=? AND revision=? RETURNING revision`
      )
      .bind(value, id, data.revision)
      .first();
    if (row) return json(row);
  }
  const row = await db.prepare('SELECT progress,revision FROM accounts WHERE player_id=?').bind(id).first();
  return json({ revision: row.revision, progress: JSON.parse(row.progress) }, data ? 409 : 200);
}

export async function platform(req, env, path, { auth, replay, namePattern, rate }) {
  const get = req.method === 'GET';
  const db = env.DB;
  if (get && path === 'rapid' && !req.headers.has('Authorization')) return rapid(env,req,null,null);
  if (get && path === 'community') {
    const [count, leaders] = await db.batch([
      db.prepare('SELECT COUNT(*) total FROM accounts'),
      db.prepare(`SELECT p.name,ROUND(p.elo) elo,a.member FROM accounts a JOIN players p ON p.id=a.player_id
        WHERE a.member<=100 AND p.banned=0 AND p.rated_games>0 ORDER BY elo DESC,a.member LIMIT 100`),
    ]);
    return json({ ...providers(env), total: count.results[0].total, leaders: leaders.results });
  }
  if (!get && req.method !== 'POST') fail(405, 'Invalid method');
  if (Number(req.headers.get('content-length')) > 100000) fail(413, 'Request too large');
  const data = get ? null : await body(req);
  if (!get && (!data || typeof data !== 'object' || Array.isArray(data))) fail(400, 'Invalid request');
  if (!get && path === 'event') return track(req, env, data);
  if (!get && path === 'register') return register(req, env, data, auth, namePattern);
  if (!get && path === 'login') {
    await limit(env, 'login', req.headers.get('CF-Connecting-IP') || 'local', 30);
    if (typeof data.key !== 'string' || !/^[0-9a-f]{48}$/.test(data.key)) fail(401, 'Invalid sign-in key');
    const row = await db
      .prepare('SELECT player_id FROM accounts WHERE login_hash=?')
      .bind(await keyHash(data.key))
      .first();
    if (!row) fail(401, 'Invalid sign-in key');
    return session(env, row.player_id);
  }
  if (!get && ['start', 'verify'].includes(path)) {
    const response = await identity(req, env, data, path === 'start');
    if (!response.playerId) return response;
    if (req.headers.has('Authorization') && (await auth(req, env)).id !== response.playerId)
      fail(409, 'That identity already belongs to a different player.');
    return session(env, response.playerId);
  }
  const player = await auth(req, env);
  const id = player.id;
  if (!player.member) fail(403, 'Register this nickname first');
  if (path === 'rapid') return rapid(env,req,player,data);
  if (get && path === 'profile') {
    await rate(env, id);
    return overview(env, id);
  }
  if (get && path === 'library') return library(req,env,id);
  if (get && path === 'history') return history(req, env, id);
  if (path === 'progress') return progress(env, id, data);
  if (get) fail(404, 'Unknown route');
  if (path === 'logout') {
    await db.prepare('DELETE FROM sessions WHERE digest=?').bind(player.session).run();
  } else if (path === 'rotate') {
    const key = randomHex(24);
    await db.batch([
      db.prepare('UPDATE accounts SET login_hash=? WHERE player_id=?').bind(await keyHash(key), id),
      db.prepare('DELETE FROM sessions WHERE player_id=? AND digest<>?').bind(id, player.session),
    ]);
    return json({ loginKey: key });
  } else if (path === 'link') {
    if (!['email', 'google'].includes(data.provider)) fail(400, 'Unknown provider');
    const proof = await consume(env, 'verified-' + data.provider, data.proof, data.secret);
    const row = await db
      .prepare(
        `UPDATE OR IGNORE accounts SET provider=?,identity_hash=?
      WHERE player_id=? AND identity_hash IS NULL RETURNING member`
      )
      .bind(data.provider, proof, id)
      .first();
    if (!row) fail(409, 'This account or provider is already linked');
  } else if (path === 'avatar' && avatarCodes.includes(data.avatar)) {
    await db.prepare('UPDATE accounts SET avatar=? WHERE player_id=?').bind(data.avatar, id).run();
  } else if (
    path === 'vote' &&
    player.member <= 100 &&
    ['Openings', 'Endgames', 'Tournaments'].includes(data.vote)
  ) {
    await db.prepare('UPDATE accounts SET vote=? WHERE player_id=?').bind(data.vote, id).run();
  } else if (path === 'practice') {
    await limit(env, 'practice', id, 120);
    return practice(env, player, data, replay);
  } else if (
    path === 'accuracy' &&
    typeof data.id === 'string' &&
    Number.isFinite(data.accuracy) &&
    data.accuracy >= 0 &&
    data.accuracy <= 100
  ) {
    await db
      .prepare('UPDATE games SET accuracy=? WHERE player_id=? AND id=? AND result IS NOT NULL')
      .bind(data.accuracy, id, data.id)
      .run();
  } else fail(400, 'Unknown operation');
  return json({ ok: true });
}

export async function cleanup(env) {
  await env.DB.batch([
    ...['sessions', 'challenges', 'quotas'].map((table) =>
      env.DB.prepare('DELETE FROM ' + table + ' WHERE expires<=?').bind(now())
    ),
    env.DB.prepare('DELETE FROM rapid_queue WHERE seen<=?').bind(now()-15),
    env.DB.prepare('DELETE FROM rapid_matches WHERE started IS NULL AND created<=?').bind(now()-60),
    env.DB.prepare('DELETE FROM activity WHERE day<?').bind(Math.floor(now() / 86400) - 29),
  ]);
}
