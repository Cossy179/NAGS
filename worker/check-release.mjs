// Public, read-only checks. Never register a test user or consume a founder slot.
import { API_URL } from '../web/config.js';
import { setTimeout as sleep } from 'node:timers/promises';

const base = process.argv[2] || API_URL;
const origin = 'https://cossy179.github.io';

async function check(path, expected, options = {}) {
  const response = await fetch(new URL('/api/' + path, base), {
    redirect: 'error',
    signal: AbortSignal.timeout(10000),
    method: options.method || 'GET',
    headers: { Origin: origin, ...options.headers },
  });
  if (response.status !== expected) throw new Error(path + ' returned HTTP ' + response.status);
  if (response.headers.get('access-control-allow-origin') !== origin)
    throw new Error(path + ' does not allow the NAGS Pages origin');
  return response;
}

async function verify() {
  const friends = await (await check('friends', 200)).json();
  if (friends.version !== 1 || friends.rapid !== 600) throw new Error('Private rapid is unavailable');
  const community = await (await check('platform/community', 200)).json();
  if (
    !Array.isArray(community.leaders) ||
    !Number.isInteger(community.total) ||
    typeof community.google !== 'boolean' ||
    typeof community.email !== 'boolean'
  )
    throw new Error('Unexpected player API response');
  const preflight = await check('platform/register', 204, {
    method: 'OPTIONS',
    headers: {
      'Access-Control-Request-Method': 'POST',
      'Access-Control-Request-Headers': 'authorization,content-type',
    },
  });
  const allows = (key, token) =>
    (preflight.headers.get('access-control-allow-' + key) || '')
      .toLowerCase()
      .split(',')
      .map((s) => s.trim())
      .includes(token);
  if (!allows('methods', 'post') || !allows('headers', 'authorization') || !allows('headers', 'content-type'))
    throw new Error('Registration preflight failed');
  await check('platform/profile', 401);
  const board = await (await check('leaderboard', 200)).json();
  if (!board.totals || !Array.isArray(board.ratings)) throw new Error('Unexpected leaderboard response');
  console.log('Private rapid, player API, CORS, session enforcement and leaderboard passed.');
  console.log('Google enabled:', community.google, 'Email enabled:', community.email);
}

for (let attempt = 1; attempt <= 3; attempt++) {
  try {
    await verify();
    break;
  } catch (error) {
    console.error('API check failed:', error.message);
    if (attempt === 3) process.exitCode = 1;
    else await sleep(3000 * attempt);
  }
}
