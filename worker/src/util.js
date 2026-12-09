// Helpers shared by the public API (index.js) and the admin API (admin.js).

export const LEVELS = {
  casual: { ms: 100, weight: 1, elo: 1400 },
  club: { ms: 500, weight: 2, elo: 1800 },
  expert: { ms: 2000, weight: 4, elo: 2200 },
  master: { ms: 6000, weight: 8, elo: 2500 },
};

export class HttpError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

export const fail = (status, message) => { throw new HttpError(status, message); };

export function json(body, status = 200, headers = {}) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json', ...headers } });
}

export async function body(req) {
  try { return await req.json(); } catch { fail(400, 'invalid JSON body'); }
}

export async function sha256(text) {
  const buf = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export function randomHex(bytes) {
  return [...crypto.getRandomValues(new Uint8Array(bytes))].map((b) => b.toString(16).padStart(2, '0')).join('');
}

export const now = () => Math.floor(Date.now() / 1000);

// Games ruled as cheating, and banned players, don't count publicly.
export const COUNTS = `g.verdict IS NOT 'cheat' AND p.banned = 0`;
