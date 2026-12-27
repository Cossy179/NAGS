import { fail, json, randomHex, sha256, now, body } from './util.js';
import { limit } from './identity.js';
import { RAPID } from './friend-game.js';

const ranked = env => env.RAPID_RANKED === 'true' && (env.ADMIN_TOKEN?.length || 0) >= 32;
// Seconds after pairing. A board has a minute to start, and a started game ends
// within both clocks. Allow five more minutes to post the result. An older
// unfinished row means its room was lost, so it no longer holds either player.
const START = 60, LIVE = START + 2*RAPID/1000 + 300;
export const activeMatch = (time, m='') => `${m}finished IS NULL AND
  ${m}created > ${time} - CASE WHEN ${m}started IS NULL THEN ${START} ELSE ${LIVE} END`;
const active = activeMatch('?');
const categories = ['Outside assistance','Stalling','Rating manipulation','Inappropriate name'];

export async function rapid(env,req,player,data) {
  const db = env.DB, id = player?.id ?? -1, time = now();
  if (!data) {
    const [profile,leaders,game] = await db.batch([
      db.prepare('SELECT rapid_elo rating,rapid_games games FROM accounts WHERE player_id=?').bind(id),
      db.prepare(`SELECT p.name,a.rapid_elo rating FROM accounts a JOIN players p ON p.id=a.player_id
        WHERE rapid_games>0 AND banned=0 ORDER BY rapid_elo DESC,rapid_games DESC LIMIT 20`),
      db.prepare(`SELECT id FROM rapid_matches WHERE (white=? OR black=?) AND ${active}`).bind(id,id,time)
    ]);
    if (!player) return json({ranked:ranked(env),leaders:leaders.results});
    return json({...profile.results[0],ranked:ranked(env),leaders:leaders.results,match:game.results[0]?.id});
  }
  if (data.action === 'report') {
    if (!categories.includes(data.category) || typeof data.id !== 'string') fail(400,'Select a report reason.');
    await limit(env,'rapid-reports',id,20);
    const row = await db.prepare(`INSERT INTO rapid_reports(match,reporter,target,category,created)
      SELECT id,?,CASE WHEN white=? THEN black ELSE white END,?,? FROM rapid_matches
      WHERE id=? AND started IS NOT NULL AND (white=? OR black=?)
      ON CONFLICT(match,reporter) DO NOTHING RETURNING match`)
      .bind(id,id,data.category,time,data.id,id,id).first();
    if (!row) fail(409,'Already reported or unavailable.');
    return json({reported:true});
  }
  if (player.banned) fail(403,'Public play suspended.');
  const rated = Number(ranked(env));
  const action = data.action;
  if (!['join','poll','cancel','resume'].includes(action)) fail(400,'Invalid queue action.');
  const batch = [];
  if (action === 'cancel') batch.push(db.prepare('DELETE FROM rapid_queue WHERE player=?').bind(id));
  if (action === 'join' || action === 'poll') {
    if (action==='poll') await limit(env,'rapid-poll',id,60,60);
    if (data.ranked !== !!rated) fail(409,'Queue settings changed. Refresh to see the current rules.');
    const net = await sha256('rapid:'+(req.headers.get('CF-Connecting-IP') || 'local'));
    if (action === 'join') {
      await limit(env,'rapid-join',id,60);
      batch.push(db.prepare(`INSERT INTO rapid_queue VALUES(?,?,?,?,?)
        ON CONFLICT(player) DO UPDATE SET joined=excluded.joined,seen=excluded.seen,
        network=excluded.network,rated=excluded.rated`).bind(id,time,time,net,rated));
    } else {
      batch.push(db.prepare('UPDATE rapid_queue SET seen=?,network=? WHERE player=? AND seen>? AND rated=?')
        .bind(time,net,id,time-15,rated));
    }
    // D1 serializes the entire batch, including pairing and removal. No stale
    // poll can re-enqueue a cancelled player or claim two concurrent boards.
    const flip = crypto.getRandomValues(new Uint8Array(1))[0] & 1;
    batch.push(db.prepare(`INSERT INTO rapid_matches(id,white,black,rated,created)
      SELECT ?,${flip?'a.player,b.player':'b.player,a.player'},a.rated,?
      FROM rapid_queue a JOIN rapid_queue b ON b.player<>a.player AND a.rated=b.rated
      JOIN players pa ON pa.id=a.player JOIN players pb ON pb.id=b.player
      WHERE a.player=? AND a.rated=? AND a.seen>? AND b.seen>? AND pa.banned=0 AND pb.banned=0
      AND NOT EXISTS (SELECT 1 FROM rapid_matches WHERE
        (white IN (a.player,b.player) OR black IN (a.player,b.player)) AND ${active})
      AND NOT EXISTS (SELECT 1 FROM rapid_reports WHERE
        (reporter=a.player AND target=b.player) OR (reporter=b.player AND target=a.player))
      AND (a.rated=0 OR (a.network<>b.network AND NOT EXISTS
        (SELECT 1 FROM rapid_matches WHERE rated=1 AND finished>? AND
         ((white=a.player AND black=b.player) OR (white=b.player AND black=a.player)))))
      ORDER BY b.joined,b.player LIMIT 1`)
      .bind(randomHex(16),time,id,rated,time-15,time-15,time,time-86400));
    batch.push(db.prepare(`DELETE FROM rapid_queue WHERE seen<=? OR player IN (
      SELECT white FROM rapid_matches WHERE ${active} UNION ALL SELECT black FROM rapid_matches WHERE ${active})`)
      .bind(time-15,time,time));
  }
  batch.push(db.prepare(`SELECT m.id,m.white,m.black,m.rated,m.created,m.started,w.name w,b.name b
    FROM rapid_matches m JOIN players w ON w.id=m.white JOIN players b ON b.id=m.black
    WHERE (m.white=? OR m.black=?) AND ${active}`).bind(id,id,time),
    db.prepare('SELECT player FROM rapid_queue WHERE player=? AND seen>?').bind(id,time-15));
  const rows = await db.batch(batch);
  const match = rows.at(-2).results[0];
  if (!match) return json({waiting:!!rows.at(-1).results.length});
  const stub = env.FRIENDS.get(env.FRIENDS.idFromName(match.id));
  const response = await stub.fetch('https://room/rapid',{method:'POST',body:JSON.stringify(match)});
  if (!response.ok) fail(503,'Board unavailable. Reopen Rapid to retry.');
  return json({match:match.id});
}

export async function settle(db,room) {
  const {id,white,black} = room.rapid;
  const {result,moves} = room.game;
  const row = await db.prepare(`SELECT w.rapid_elo w,b.rapid_elo b FROM accounts w,accounts b
    WHERE w.player_id=? AND b.player_id=?`).bind(white,black).first();
  const score = result.winner === 'w' ? 1 : result.winner === 'b' ? 0 : .5;
  const delta = Math.round(32*(score - 1/(1+10**((row.b-row.w)/400))));
  await db.prepare(`UPDATE rapid_matches SET finished=?,winner=?,reason=?,moves=?,times=?,delta=?
    WHERE id=? AND started IS NOT NULL AND finished IS NULL`)
    .bind(Math.floor(result.at/1000),result.winner,result.reason,moves.join(' '),
      JSON.stringify(room.times),room.rapid.rated ? delta : 0,id).run();
}

export async function moderateRapid(req,env,who) {
  const db=env.DB;
  if (req.method === 'GET') {
    const {results} = await db.prepare(`SELECT r.*,p.name,p.banned,w.name white,b.name black,
      m.moves,m.times,m.finished,m.voided,m.reason,m.rated,m.winner,(${activeMatch('?','m.')}) live
      FROM rapid_reports r
      JOIN rapid_matches m ON m.id=r.match JOIN players p ON p.id=r.target
      JOIN players w ON w.id=m.white JOIN players b ON b.id=m.black
      WHERE reviewed IS NULL ORDER BY r.created LIMIT 100`).bind(now()).all();
    return json({reports:results});
  }
  const {match,reporter,voidGame}=await body(req);
  if (typeof match!=='string' || !Number.isInteger(reporter) || typeof voidGame!=='boolean') fail(400,'Invalid report');
  const record=await db.prepare(`SELECT m.finished,(${activeMatch('?','m.')}) live
    FROM rapid_reports r JOIN rapid_matches m ON m.id=r.match
    WHERE match=? AND reporter=? AND reviewed IS NULL`).bind(now(),match,reporter).first();
  if (!record || record.live) fail(409,'Wait for the game to finish or refresh reports.');
  // A lost board never posts a result. Its report can be closed, but there is nothing to void.
  if (voidGame && !record.finished) fail(409,'This game has no result to void.');
  const batch=[db.prepare('UPDATE rapid_reports SET reviewed=? WHERE match=? AND reporter=?').bind(now(),match,reporter),
    db.prepare('INSERT INTO admin_log(at,ip_hash,action,detail) VALUES(?,?,?,?)')
      .bind(now(),who.ipHash,voidGame?'void rapid':'close rapid report',JSON.stringify({match,reporter}))];
  if (voidGame) batch.push(db.prepare('UPDATE rapid_matches SET voided=1 WHERE id=?').bind(match));
  await db.batch(batch);
  return json({ok:true});
}
