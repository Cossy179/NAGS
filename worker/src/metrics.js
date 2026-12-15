import { fail, now, json } from './util.js';
import { limit } from './identity.js';

export async function track(req, env, { visitor, source, event }) {
  if (
    !/^[0-9a-f]{32}$/.test(visitor) ||
    !['direct', 'social', 'search', 'referral', 'other'].includes(source) ||
    !['visit', 'play', 'finish', 'signup', 'share', 'puzzle'].includes(event)
  )
    fail(400, 'Unknown event');
  await limit(env, 'analytics', req.headers.get('CF-Connecting-IP') || 'local', 600);
  const day = Math.floor(now() / 86400);
  await env.DB.batch([
    env.DB.prepare(
      `INSERT INTO activity VALUES (?,?,?,?,1)
      ON CONFLICT(day,visitor,event) DO UPDATE SET hits=hits+1`
    ).bind(day, visitor, source, event),
    env.DB.prepare('DELETE FROM activity WHERE day < ?').bind(day - 29),
  ]);
  return json({ ok: true });
}

export async function metrics(env) {
  const day = Math.floor(now() / 86400);
  const [days, sources, totals, retention, votes, accounts] = await env.DB.batch([
    env.DB.prepare(
      `SELECT day, COUNT(DISTINCT visitor) visitors, SUM(IIF(event='play',hits,0)) plays,
      SUM(IIF(event='finish',hits,0)) finishes FROM activity WHERE day>=? GROUP BY day ORDER BY day DESC`
    ).bind(day - 6),
    env.DB.prepare(
      `SELECT source, COUNT(*) visitors FROM
      (SELECT visitor,source,MIN(day) FROM activity WHERE event='visit' AND day>=? GROUP BY visitor) GROUP BY source`
    ).bind(day - 29),
    env.DB.prepare(
      `SELECT event, COUNT(DISTINCT visitor) visitors, SUM(hits) hits FROM activity WHERE day>=? GROUP BY event`
    ).bind(day - 29),
    env.DB.prepare(
      `WITH cohort AS (SELECT visitor, MIN(day) first FROM activity WHERE day>=? AND event='visit' GROUP BY visitor)
      SELECT COUNT(*) eligible, COUNT(a.visitor) retained FROM cohort c LEFT JOIN activity a
      ON c.visitor=a.visitor AND a.day=c.first+7 AND a.event='visit' WHERE first<=?`
    ).bind(day - 29, day - 7),
    env.DB.prepare('SELECT vote, COUNT(*) votes FROM accounts WHERE vote IS NOT NULL GROUP BY vote'),
    env.DB.prepare(
      'SELECT COUNT(*) registrations, COUNT(referred_by) referrals FROM accounts WHERE joined>=?'
    ).bind(now() - 30 * 86400),
  ]);
  return json({
    days: days.results,
    sources: sources.results,
    totals: totals.results,
    retention: retention.results[0],
    votes: votes.results,
    ...accounts.results[0],
  });
}
