// Provider credentials never reach the static client. Both callbacks need a
// second, random secret from the browser that initiated the request.
import { fail, now, sha256, randomHex, json } from './util.js';

export function providers(env) {
  return {
    google: !!(env.GOOGLE_CLIENT_ID && env.GOOGLE_CLIENT_SECRET && env.ACCOUNT_URL),
    email: !!(env.RESEND_API_KEY && env.MAIL_FROM && env.ACCOUNT_URL),
  };
}

export async function limit(env, scope, subject, max, seconds = 3600) {
  const slot = Math.floor(now() / seconds);
  const key = await sha256([scope, slot, subject].join(':'));
  const row = await env.DB.prepare(
    `INSERT INTO quotas VALUES (?,1,?)
    ON CONFLICT(bucket) DO UPDATE SET hits=hits+1 RETURNING hits`
  )
    .bind(key, (slot + 1) * seconds)
    .first();
  if (row.hits > max) fail(429, 'Too many requests. Please try again later.');
}

const digest = (s) => sha256('auth:' + s);
async function issue(env, provider, secret, identity = null) {
  const token = randomHex(32);
  await env.DB.prepare('INSERT INTO challenges VALUES (?,?,?,?,?)')
    .bind(await digest(token), await digest(secret), provider, identity, now() + 600)
    .run();
  return token;
}

export async function consume(env, provider, token, secret) {
  if (![token, secret].every((value) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)))
    fail(400, 'Invalid sign-in request');
  const row = await env.DB.prepare(
    `DELETE FROM challenges
    WHERE digest=? AND binding=? AND provider=? AND expires>? RETURNING identity_hash`
  )
    .bind(await digest(token), await digest(secret), provider, now())
    .first();
  if (!row) fail(400, 'This link has expired or belongs to another browser. Start again.');
  return row.identity_hash;
}

export async function identity(req, env, data, start) {
  const { provider, secret, email, token, code } = data;
  if (!['email', 'google'].includes(provider) || !providers(env)[provider])
    fail(503, 'Provider not configured');
  if (typeof secret !== 'string' || !/^[a-f0-9]{64}$/.test(secret)) fail(400, 'Missing browser verification');
  const ip = req.headers.get('CF-Connecting-IP') || 'local';
  await limit(env, 'identity', ip, 30);
  if (start) {
    if (provider === 'google') {
      const state = await issue(env, provider, secret);
      const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', new TextEncoder().encode(secret)));
      const challenge = btoa(String.fromCharCode(...bytes))
        .replaceAll('+', '-')
        .replaceAll('/', '_')
        .replace(/=+$/, '');
      const query = new URLSearchParams({
        code_challenge: challenge,
        code_challenge_method: 'S256',
        client_id: env.GOOGLE_CLIENT_ID,
        redirect_uri: env.ACCOUNT_URL,
        response_type: 'code',
        scope: 'openid',
        state,
        prompt: 'select_account',
      });
      return json({ url: 'https://accounts.google.com/o/oauth2/v2/auth?' + query });
    }
    if (typeof email !== 'string' || email.length > 254 || !/^[\w.+-]+@[\w.-]+\.[a-z]+$/i.test(email))
      fail(400, 'Enter a valid email address');
    const address = email.toLowerCase();
    await limit(env, 'mail', address, 3);
    await limit(env, 'mail-total', 'all', +(env.EMAILS_PER_DAY || 80), 86400);
    const key = await issue(env, provider, secret, await digest('email:' + address));
    const response = await fetch('https://api.resend.com/emails', {
      method: 'POST',
      headers: { Authorization: 'Bearer ' + env.RESEND_API_KEY, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        from: env.MAIL_FROM,
        to: [address],
        subject: 'Your NAGS sign-in link',
        text:
          'Open in the same browser within 10 minutes to continue to NAGS.\n' +
          env.ACCOUNT_URL +
          '#verify=' +
          key +
          '\nIf you did not request this, ignore this email.',
      }),
    });
    if (!response.ok) fail(503, 'Email could not be delivered. Try again later.');
    return json({ sent: true });
  }
  if (provider === 'google' && (typeof code !== 'string' || !code || code.length > 2048))
    fail(400, 'Invalid Google code');
  let id = await consume(env, provider, token, secret);
  if (provider === 'google') {
    const response = await fetch('https://oauth2.googleapis.com/token', {
      method: 'POST',
      body: new URLSearchParams({
        grant_type: 'authorization_code',
        client_id: env.GOOGLE_CLIENT_ID,
        client_secret: env.GOOGLE_CLIENT_SECRET,
        redirect_uri: env.ACCOUNT_URL,
        code,
        code_verifier: secret,
      }),
    });
    if (!response.ok) fail(400, 'Google sign-in expired. Try again.');
    const { access_token } = await response.json();
    const info = await fetch('https://openidconnect.googleapis.com/v1/userinfo', {
      headers: { Authorization: 'Bearer ' + access_token },
    });
    if (!info.ok) fail(400, 'Google verification failed');
    const { sub } = await info.json();
    if (!sub) fail(400, 'Google verification failed');
    id = await digest('google:' + sub);
  }
  const member = await env.DB.prepare('SELECT player_id FROM accounts WHERE identity_hash=?')
    .bind(id)
    .first();
  if (member) return { playerId: member.player_id };
  return json({ proof: await issue(env, 'verified-' + provider, secret, id) });
}
