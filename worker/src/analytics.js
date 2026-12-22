// Read-only numbers for the admin dashboard.
//
//   GET /api/admin/analytics?days=7|28|84|364|all -> everything the charts need
//   GET /api/admin/live                           -> what is happening right now
//   GET /api/admin/players?q=&sort=&offset=       -> searchable player list
//
// Days are UTC, like the daily puzzle. A window is `count` bars of `step` days and
// ends today. Today is only part-way through, so the window before it stops at the
// same time of day: a quiet morning is not reported as a fall.
//
// Only counts, names and ratings leave the database. Never add key hashes, IP
// hashes or browser IDs here. The SQL below interpolates integers computed in this
// file and nothing else; anything typed by a person is bound.
import { fail, json, now } from './util.js';
import { providers } from './identity.js';
import { activeMatch } from './rapid.js';

const DAY = 86400;
const WEEKS = 8; // weekly groups on the "do they come back" grid
const STEPS = new Map([['7', 1], ['28', 1], ['84', 7], ['364', 7]]);
const COUNTED = ['rated', 'casual', 'rapid', 'active', 'back', 'players', 'profiles'];

// One row per person per finished game, whoever it was against. A rapid game
// between two people has a row for each: kind 2 is White's and kind 3 is Black's,
// so counting kind 2 counts games and counting players sees both.
const plays = (since) => `plays(player,at,kind,result) AS MATERIALIZED (
  SELECT player_id,finished_at,0,result FROM games WHERE finished_at>=${since}
  UNION ALL SELECT player_id,finished_at,1,result FROM practice WHERE finished_at>=${since}
  UNION ALL SELECT white,finished,2,CASE winner WHEN 'w' THEN 'win' WHEN 'b' THEN 'loss' ELSE 'draw' END
    FROM rapid_matches WHERE finished>=${since}
  UNION ALL SELECT black,finished,3,CASE winner WHEN 'b' THEN 'win' WHEN 'w' THEN 'loss' ELSE 'draw' END
    FROM rapid_matches WHERE finished>=${since})`;

export async function analytics(req, env) {
  const time = now(), today = Math.floor(time / DAY);
  const key = new URL(req.url).searchParams.get('days') ?? '28';
  const compare = key !== 'all';
  let step = STEPS.get(key), count = Number(key) / step;
  if (!compare) {
    const first = await env.DB.prepare('SELECT MIN(created_at) AS at FROM players').first();
    const age = today - Math.floor((first?.at ?? time) / DAY) + 1;
    step = age <= 56 ? 1 : age <= 392 ? 7 : 28;
    count = Math.max(7, Math.ceil(age / step));
  } else if (!step) fail(400, 'Choose 7, 28, 84, 364 or all');

  const length = step * count;
  const from = today - length + 1; // first day shown
  const start = compare ? from - length : from; // first day read
  const t0 = from * DAY, since = start * DAY, until = time - length * DAY;
  const bar = (column) => `(${column}/${DAY}-${start})/${step}`;
  const week0 = today - WEEKS * 7 + 1;
  const month = today - 29; // browser events are only kept this long
  const arrived = `arrived AS (SELECT visitor,source,MIN(day) AS day FROM activity
    WHERE event='visit' AND day>=${month} GROUP BY visitor)`;
  const did = (event) => `COUNT(DISTINCT IIF(event='${event}',a.visitor,NULL)) AS ${event}`;

  const sql = {
    // Bars, totals, hours of the week and games per person, from a single read.
    // "back" is someone playing on a later day than the one they joined on.
    activity: `WITH ${plays(since)},
      seen AS (SELECT player,at,kind,at/${DAY}>created_at/${DAY} AS again FROM plays JOIN players ON id=player)
      SELECT 'bar' AS part,${bar('at')} AS n,SUM(kind=0) AS rated,SUM(kind=1) AS casual,SUM(kind=2) AS rapid,
        COUNT(DISTINCT player) AS active,COUNT(DISTINCT IIF(again,player,NULL)) AS back FROM seen GROUP BY n
      UNION ALL SELECT 'total',at>=${t0},SUM(kind=0),SUM(kind=1),SUM(kind=2),
        COUNT(DISTINCT player),COUNT(DISTINCT IIF(again,player,NULL)) FROM seen WHERE at>=${t0} OR at<${until} GROUP BY 2
      UNION ALL SELECT 'hour',(at/${DAY}+3)%7*24+at%${DAY}/3600,SUM(kind<3),0,0,0,0 FROM seen WHERE at>=${t0} GROUP BY 2
      UNION ALL SELECT 'depth',CASE WHEN g=1 THEN 0 WHEN g<5 THEN 1 WHEN g<10 THEN 2 WHEN g<25 THEN 3 ELSE 4 END,
        COUNT(*),0,0,0,0 FROM (SELECT COUNT(*) AS g FROM seen WHERE at>=${t0} GROUP BY player) GROUP BY 2`,
    arrivals: `SELECT 'players' AS part,${bar('created_at')} AS n,COUNT(*) AS total,SUM(created_at<${until}) AS early
        FROM players WHERE created_at>=${since} GROUP BY n
      UNION ALL SELECT 'profiles',${bar('joined')},COUNT(*),SUM(joined<${until}) FROM accounts WHERE joined>=${since} GROUP BY 2`,
    lifetime: `SELECT (SELECT COUNT(*) FROM players) AS players,(SELECT COUNT(*) FROM players WHERE banned=1) AS banned,
      (SELECT COUNT(*) FROM accounts) AS profiles,(SELECT COUNT(*) FROM games WHERE finished_at IS NOT NULL) AS rated,
      (SELECT COUNT(*) FROM practice) AS casual,(SELECT COUNT(*) FROM rapid_matches WHERE finished IS NOT NULL) AS rapid,
      (SELECT MIN(created_at) FROM players) AS since`,

    // Rated games against NAGS.
    levels: `SELECT level,color,result,reason,COUNT(*) AS games,SUM(accuracy) AS accuracy,COUNT(accuracy) AS reviewed
      FROM games WHERE finished_at>=${t0} GROUP BY level,color,result,reason`,
    typical: `SELECT level,n AS games,ROUND(AVG(IIF(a IN ((n+1)/2,(n+2)/2),plies,NULL))) AS plies,
      ROUND(AVG(IIF(b IN ((n+1)/2,(n+2)/2),secs,NULL))) AS secs FROM (
        SELECT level,plies,finished_at-started_at AS secs,COUNT(*) OVER (PARTITION BY level) AS n,
        ROW_NUMBER() OVER (PARTITION BY level ORDER BY plies) AS a,
        ROW_NUMBER() OVER (PARTITION BY level ORDER BY finished_at-started_at) AS b
        FROM games WHERE finished_at>=${t0} AND plies>0 AND reason<>'abandon') GROUP BY level`,
    lengths: `SELECT MIN((plies-1)/20,6) AS n,COUNT(*) AS games FROM games
      WHERE finished_at>=${t0} AND plies>0 AND reason<>'abandon' GROUP BY n`,
    dropped: `SELECT COUNT(*) AS games FROM games WHERE finished_at IS NULL AND started_at BETWEEN ${t0} AND ${time - 3600}`,

    // People.
    top: `WITH ${plays(t0)} SELECT p.id,p.name,p.banned,ROUND(p.elo) AS elo,p.rated_games,COUNT(*) AS games,
      SUM(result='win') AS wins,SUM(result='draw') AS draws,SUM(result='loss') AS losses,MAX(at) AS last
      FROM plays JOIN players p ON p.id=player GROUP BY p.id ORDER BY games DESC,last DESC,p.id LIMIT 8`,
    cohorts: `WITH ${plays(week0 * DAY)},
      joined AS (SELECT id,(created_at/${DAY}-${week0})/7 AS week FROM players WHERE created_at>=${week0 * DAY})
      SELECT week,NULL AS later,COUNT(*) AS players FROM joined GROUP BY week
      UNION ALL SELECT week,(at/${DAY}-${week0})/7-week,COUNT(DISTINCT player) FROM joined JOIN plays ON player=id GROUP BY 1,2`,
    ratings: `SELECT CAST(elo/50 AS INTEGER)*50 AS elo,COUNT(*) AS players FROM players
      WHERE rated_games>0 AND banned=0 GROUP BY 1 ORDER BY 1`,
    accounts: `SELECT COUNT(*) AS profiles,SUM(member<=100) AS founders,COUNT(referred_by) AS invited,
      SUM(provider IS 'google') AS google,SUM(provider IS 'email') AS email FROM accounts`,
    votes: 'SELECT vote,COUNT(*) AS votes FROM accounts WHERE vote IS NOT NULL GROUP BY vote ORDER BY votes DESC,vote',
    inviters: `SELECT p.id,p.name,COUNT(*) AS invited FROM accounts a JOIN players p ON p.id=a.referred_by
      GROUP BY p.id ORDER BY invited DESC,p.id LIMIT 5`,

    // Progress is reported by the player's own browser, so count people rather
    // than trust the size of anyone's tally. The library holds 100 puzzles.
    puzzles: `SELECT COUNT(*) AS players,SUM(MIN(solved,100)) AS solved,SUM(MIN(clean,100)) AS clean FROM (
      SELECT (SELECT COUNT(*) FROM json_each(progress,'$.puzzles.solved')) AS solved,
      (SELECT COUNT(*) FROM json_each(progress,'$.puzzles.solved') WHERE value='clean') AS clean FROM accounts) WHERE solved>0`,
    contracts: `SELECT j.key AS id,COUNT(*) AS players FROM accounts,json_each(progress,'$.contracts.contracts') j
      WHERE json_extract(j.value,'$.count')>0 GROUP BY j.key ORDER BY players DESC,j.key LIMIT 20`,
    casual: `SELECT opponent,mode,result,COUNT(*) AS games,SUM(accuracy) AS accuracy,COUNT(accuracy) AS reviewed
      FROM practice WHERE finished_at>=${t0} GROUP BY opponent,mode,result ORDER BY games DESC,opponent LIMIT 90`,
    rapid: `SELECT winner,reason,COUNT(*) AS games,SUM(rated) AS ranked,SUM(voided) AS voided,SUM(finished-started) AS secs,
      SUM(IIF(moves='',0,1+LENGTH(moves)-LENGTH(REPLACE(moves,' ','')))) AS plies
      FROM rapid_matches WHERE finished>=${t0} GROUP BY winner,reason`,

    // Browsers that opted in to analytics.
    visits: `SELECT day,COUNT(DISTINCT visitor) AS visitors,SUM(IIF(event='play',hits,0)) AS plays,
      SUM(IIF(event='finish',hits,0)) AS finishes FROM activity WHERE day>=${month} GROUP BY day`,
    sources: `WITH ${arrived} SELECT f.source,COUNT(DISTINCT f.visitor) AS visitors,
      ${['play', 'finish', 'puzzle', 'share', 'signup'].map(did).join(',')}
      FROM arrived f JOIN activity a ON a.visitor=f.visitor AND a.day>=${month} GROUP BY f.source ORDER BY visitors DESC,f.source`,
    returns: `WITH ${arrived} SELECT 'first' AS part,day AS n,COUNT(*) AS visitors FROM arrived GROUP BY day
      UNION ALL SELECT 'back',a.day-f.day,COUNT(*) FROM arrived f JOIN activity a ON a.visitor=f.visitor AND a.event='visit'
      WHERE a.day>f.day AND a.day<${today} GROUP BY 2`,

    // Fair play. Only wins and draws are ever checked (anticheat.js).
    scores: `SELECT MIN(suspicion/20,4) AS n,COUNT(*) AS games FROM games WHERE finished_at>=${t0} AND result<>'loss' GROUP BY n`,
    flags: `SELECT j.value AS flag,COUNT(*) AS games,SUM(verdict IS 'cheat') AS cheat,SUM(verdict IS 'clean') AS clean
      FROM games,json_each(games.flags) j WHERE finished_at>=${t0} GROUP BY j.value ORDER BY games DESC,j.value`,
    reports: `SELECT category,COUNT(*) AS reports,SUM(reviewed IS NULL) AS open FROM rapid_reports
      GROUP BY category ORDER BY reports DESC,category`,
  };
  const names = Object.keys(sql);
  const answers = await env.DB.batch(names.map((name) => env.DB.prepare(sql[name])));
  const rows = Object.fromEntries(names.map((name, i) => [name, answers[i].results]));

  const zeros = (n) => Array(n).fill(0);
  const blank = (value) => Object.fromEntries(COUNTED.map((name) => [name, value()]));
  const series = blank(() => zeros(count)), before = blank(() => zeros(count));
  const totals = { now: blank(() => 0), then: blank(() => 0) };
  const offset = compare ? count : 0;
  const put = (n, name, value) => {
    if (n >= offset) series[name][n - offset] = value;
    else before[name][n] = value;
  };
  const hours = zeros(168), depth = zeros(5);
  for (const row of rows.activity) {
    if (row.part === 'hour') hours[row.n] = row.rated;
    else if (row.part === 'depth') depth[row.n] = row.rated;
    else for (const name of COUNTED.slice(0, 5)) {
      if (row.part === 'bar') put(row.n, name, row[name]);
      else totals[row.n ? 'now' : 'then'][name] = row[name];
    }
  }
  for (const { part, n, total, early } of rows.arrivals) {
    put(n, part, total);
    if (n >= offset) totals.now[part] += total;
    else totals.then[part] += early;
  }

  const spread = (list, n, field = 'games') => {
    const out = zeros(n);
    for (const row of list) out[row.n] = row[field];
    return out;
  };
  const cohorts = Array.from({ length: WEEKS }, (_, i) => ({ day: week0 + i * 7, players: 0, back: zeros(WEEKS - i) }));
  for (const { week, later, players } of rows.cohorts) {
    if (later === null) cohorts[week].players = players;
    else if (later >= 0) cohorts[week].back[later] = players;
  }
  // Day N counts only browsers for which that whole day has passed.
  const returns = Array.from({ length: 14 }, (_, i) => ({ day: i + 1, visitors: 0, back: 0 }));
  for (const { part, n, visitors } of rows.returns) {
    if (part === 'back') { if (returns[n - 1]) returns[n - 1].back = visitors; }
    else for (const r of returns) if (n + r.day < today) r.visitors += visitors;
  }
  const visits = Array.from({ length: 30 }, (_, i) => ({ day: month + i, visitors: 0, plays: 0, finishes: 0 }));
  for (const row of rows.visits) if (visits[row.day - month]) visits[row.day - month] = row;

  const tidy = (row) => Object.fromEntries(Object.entries(row ?? {}).map(([k, v]) => [k, v ?? 0]));
  return json({
    at: time, today, range: { days: compare ? length : 'all', from, step, count, compare },
    series, before: compare ? before : null, totals: { now: totals.now, then: compare ? totals.then : null },
    lifetime: tidy(rows.lifetime[0]), hours, depth,
    levels: rows.levels, typical: rows.typical, lengths: spread(rows.lengths, 7), dropped: rows.dropped[0].games,
    top: rows.top, cohorts, ratings: rows.ratings,
    accounts: { ...tidy(rows.accounts[0]), votes: rows.votes, inviters: rows.inviters },
    puzzles: tidy(rows.puzzles[0]), contracts: rows.contracts, casual: rows.casual, rapid: rows.rapid,
    visitors: { days: visits, sources: rows.sources, returns },
    fair: { scores: spread(rows.scores, 5), flags: rows.flags, reports: rows.reports },
    switches: { ranked: env.RAPID_RANKED === 'true', ...providers(env) },
  });
}

// Polled while the dashboard is open, so every count here has to stay cheap. The
// two about reviews share one read of the suspicion index: asked for on its own,
// the oldest would be looked for by walking through every finished game.
export async function live(env) {
  const time = now();
  const row = await env.DB.prepare(`SELECT
    (SELECT COUNT(*) FROM games WHERE finished_at IS NULL AND started_at>?1-3600) AS playing,
    (SELECT COUNT(*) FROM rapid_queue WHERE seen>?1-15) AS queue,
    (SELECT COUNT(*) FROM rapid_matches WHERE ${activeMatch('?1')}) AS boards,
    (SELECT COUNT(DISTINCT player_id) FROM sessions WHERE expires>?1) AS signed_in,
    (SELECT COUNT(*) FROM rapid_reports WHERE reviewed IS NULL) AS reports, due.to_review, due.oldest
    FROM (SELECT COUNT(*) AS to_review,MIN(finished_at) AS oldest FROM games
      WHERE suspicion>=40 AND verdict IS NULL AND finished_at IS NOT NULL) due`).bind(time).first();
  return json({ at: time, ...row });
}

const SORTS = {
  recent: 'last DESC', newest: 'p.created_at DESC', rating: 'p.rated_games>0 DESC,p.elo DESC',
  games: 'games DESC', suspicion: 'suspicion DESC,last DESC',
};

export async function players(req, env) {
  const q = new URL(req.url).searchParams;
  const sort = q.get('sort') ?? 'recent';
  if (!Object.hasOwn(SORTS, sort)) fail(400, 'unknown sort');
  const offset = Math.min(Math.max(parseInt(q.get('offset') ?? '0', 10) || 0, 0), 1e6);
  const name = (q.get('q') ?? '').trim().toLowerCase().slice(0, 40);
  const { results } = await env.DB.prepare(`WITH ${plays(0)},
      record AS (SELECT player,COUNT(*) AS games,SUM(kind=0) AS rated,SUM(kind=1) AS casual,SUM(kind>1) AS rapid,
        SUM(result='win') AS wins,SUM(result='draw') AS draws,SUM(result='loss') AS losses,MAX(at) AS last FROM plays GROUP BY player)
    SELECT p.id,p.name,p.banned,p.created_at,ROUND(p.elo) AS elo,p.rated_games,a.member,
      COALESCE(r.games,0) AS games,COALESCE(r.rated,0) AS rated,COALESCE(r.casual,0) AS casual,COALESCE(r.rapid,0) AS rapid,
      COALESCE(r.wins,0) AS wins,COALESCE(r.draws,0) AS draws,COALESCE(r.losses,0) AS losses,r.last AS last,
      COALESCE((SELECT MAX(suspicion) FROM games WHERE player_id=p.id),0) AS suspicion,COUNT(*) OVER () AS total
    FROM players p LEFT JOIN accounts a ON a.player_id=p.id LEFT JOIN record r ON r.player=p.id
    WHERE instr(p.name_key,?1)>0 ORDER BY ${SORTS[sort]},p.id DESC LIMIT 25 OFFSET ?2`).bind(name, offset).all();
  return json({ total: results[0]?.total ?? 0, players: results.map(({ total, ...p }) => p) });
}
