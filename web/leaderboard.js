// Leaderboard client: nickname sign-up, rated games and the live leaderboard.
// Talks to the Worker in worker/ at API_URL (config.js).
import { API_URL } from './config.js';

const $ = (id) => document.getElementById(id);
const POLL_MS = 10000;
export const LEVEL_POINTS = { casual: 1, club: 2, expert: 4, master: 8 };
const LEVEL_LABEL = { casual: 'Casual', club: 'Club', expert: 'Expert', master: 'Master' };

export const enabled = !!API_URL;

const store = {
  get(k) { try { return JSON.parse(localStorage.getItem('nags.' + k)); } catch { return null; } },
  set(k, v) { try { localStorage.setItem('nags.' + k, JSON.stringify(v)); } catch { /* private mode */ } },
  del(k) { try { localStorage.removeItem('nags.' + k); } catch { /* private mode */ } },
};

let player = store.get('player'); // { id, name, key }
let ratedPref = store.get('rated') ?? true;
let me = null;
let lastBoard = null;
let tab = 'winners';
let onChange = () => {};

export const currentPlayer = () => player;
export const ratedOn = () => enabled && !!player && ratedPref;

async function api(method, path, body) {
  const res = await fetch(API_URL.replace(/\/$/, '') + path, {
    method,
    headers: {
      'Content-Type': 'application/json',
      ...(player ? { Authorization: `Bearer ${player.id}.${player.key}` } : {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.error ?? `HTTP ${res.status}`), { status: res.status });
  return data;
}

// ------------------------------------------------------------ rated games
let current = null; // { promise of id, level }
let settling = null; // wait for the previous result before starting a rematch

function settle(promise) {
  settling = promise;
  promise.then(() => { if (settling === promise) settling = null; });
  return promise;
}

export function startRated(level, color, onError) {
  if (!ratedOn() || current) return;
  const game = { level, id: null };
  current = game;
  const open = () => {
    return api('POST', '/api/games', { level, color }).then((r) => r.id);
  };
  game.id = settling ? settling.then(open) : open();
  game.id.catch((error) => {
    if (current !== game) return;
    current = null;
    onError?.(error);
  });
}
export const ratedInProgress = () => !!current;
export const ratedLevel = () => current?.level;

export async function finishRated(moves, times, blurs) {
  const g = current;
  current = null;
  if (!g) return null;
  return settle(recordFinish(g, { moves, times, blurs }));
}

async function recordFinish(g, record) {
  try {
    const r = await api('POST', `/api/games/${await g.id}/finish`, record);
    refreshSoon();
    return { ...r, gameId:await g.id, eloDelta: r.elo_delta ?? null, points: r.result === 'win' ? LEVEL_POINTS[g.level] : r.result === 'draw' ? LEVEL_POINTS[g.level] / 2 : 0 };
  } catch (e) {
    toast(`Result not recorded: ${e.message}`);
    return null;
  }
}

export async function resignRated(moves, times, blurs) {
  const g = current;
  current = null;
  if (!g) return false;
  return settle(recordResignation(g, { moves, times, blurs }));
}

async function recordResignation(g, record) {
  try {
    return { ...await api('POST', `/api/games/${await g.id}/resign`, record), gameId:await g.id };
  } catch {
    return false;
  } finally {
    refreshSoon();
  }
}

// ------------------------------------------------------------ profile card
function renderProfile() {
  const card = $('profile');
  card.hidden = false;
  if (!player) {
    // Preserve nickname input and validation errors across leaderboard refreshes.
    if (card.querySelector('#joinForm')) return;
    card.innerHTML = `
      <div class="label">Join the leaderboard</div>
      <form class="join" id="joinForm">
        <input id="joinName" maxlength="16" placeholder="Pick a nickname" autocomplete="nickname" required>
        <button class="btn primary" type="submit">Join</button>
      </form>
      <div class="join-err" id="joinErr"></div>
      <a href="account.html">Create a profile or sign in →</a>`;
    $('joinForm').onsubmit = async (e) => {
      e.preventDefault();
      const btn = e.submitter ?? $('joinForm').querySelector('button');
      btn.disabled = true;
      try {
        const r = await api('POST', '/api/players', { name: $('joinName').value });
        player = r;
        store.set('player', r);
        toast(`Welcome, ${r.name}! Your games are now rated.`);
        renderProfile(); refreshSoon(); onChange();
      } catch (err) {
        $('joinErr').textContent = err.message;
        btn.disabled = false;
      }
    };
    return;
  }
  const s = me ?? { wins: 0, losses: 0, draws: 0, points: 0 };
  const rank = (lastBoard?.ratings ?? []).findIndex((r) => r.name === player.name);
  card.innerHTML = `
    <div class="me">
      <div class="me-avatar">${esc(player.name[0].toUpperCase())}</div>
      <div class="me-info">
        <div class="me-name">${esc(player.name)}${rank >= 0 ? `<span class="badge">#${rank + 1}</span>` : ''}</div>
        <div class="me-stats"><b>${s.elo == null ? fmtPts(s.points) : Math.round(s.elo)}</b> ${s.elo == null ? 'pts' : 'Elo'} · <b class="w">${s.wins}</b>W · <b class="l">${s.losses}</b>L · <b>${s.draws}</b>D</div>
      </div>
      <label class="switch" title="Rated games count on the leaderboard">
        <input type="checkbox" id="ratedToggle" ${ratedPref ? 'checked' : ''}><span></span><em>Rated</em>
      </label>
    </div>
    <a href="account.html">${player.member?'View dashboard':'Save nickname across devices'} →</a>`;
  $('ratedToggle').onchange = (e) => {
    ratedPref = e.target.checked;
    store.set('rated', ratedPref);
    toast(ratedPref ? 'Rated games on (from your next game)' : 'Casual practice: Elo stays the same');
    onChange();
  };
}

// ------------------------------------------------------------ leaderboard
async function poll() {
  try {
    const [board, mine] = await Promise.all([
      api('GET', '/api/leaderboard'),
      player ? api('GET', '/api/me').catch((e) => { if (e.status === 401) forget(); return null; }) : null,
    ]);
    me = mine;
    renderBoard(board);
    lastBoard = board;
    renderProfile();
  } catch {
    $('lbUpdated').textContent = 'Leaderboard offline. Retrying…';
  }
}
let pollTimer = null;
function refreshSoon() { clearTimeout(pollTimer); pollTimer = setTimeout(loop, 600); }
function loop() { poll().finally(() => { clearTimeout(pollTimer); pollTimer = setTimeout(loop, POLL_MS); }); }

function forget() {
  player = null;
  store.del('player');
  onChange();
}

function renderBoard(b) {
  const t = b.totals;
  $('scoreline').innerHTML = `
    <div class="sl-side"><span>Humans</span><b>${t.player_wins ?? 0}</b></div>
    <div class="sl-bar"><i class="h" style="width:${pct(t.player_wins, t.games)}%"></i><i class="d" style="width:${pct(t.draws, t.games)}%"></i><i class="e"></i></div>
    <div class="sl-side right"><b>${t.engine_wins ?? 0}</b><span>NAGS</span></div>
    <div class="sl-meta dim">${t.games} games · ${t.players} players${t.draws ? ` · ${t.draws} draws` : ''}</div>`;
  $('lbLive').textContent = t.live ? `${t.live} playing now` : '';
  $('lbUpdated').textContent = 'Updated just now';

  const usingElo = Array.isArray(b.ratings);
  const ratings = usingElo ? b.ratings : b.winners;
  $('lbRankingTab').textContent = $('lbRankingTitle').textContent = usingElo ? 'Top rated' : 'Top by points';
  $('lbRankingUnit').textContent = usingElo ? 'Elo' : 'points';
  const prevRanks = new Map((lastBoard?.ratings ?? lastBoard?.winners ?? []).map((r, i) => [r.name, i]));
  setHtml('lbWinners', ratings.length ? ratings.map((r, i) => {
    const prev = prevRanks.get(r.name);
    const move = prev === undefined ? 'new' : prev > i ? 'up' : prev < i ? 'down' : '';
    return row(r, i, usingElo ? String(Math.round(r.elo)) : fmtPts(r.points), `${r.wins}W ${r.losses}L${r.draws ? ` ${r.draws}D` : ''}${usingElo ? ` · ${fmtPts(r.points)} pts` : ''}${r.best_level ? ` · best win ${LEVEL_LABEL[r.best_level]}` : ''}`, move);
  }).join('') : empty(!usingElo && t.games ? 'No wins or draws yet.' : 'No rated games yet. Play one to get a rating.'));

  setHtml('lbLosers', b.losers.length ? b.losers.map((r, i) =>
    row(r, i, r.losses, `${plural(r.games, 'game')} · ${winRate(r)}% won`, '')).join('') : empty('Nobody has lost yet.'));

  const seen = new Set((lastBoard?.recent ?? []).map(key));
  setHtml('lbFeed', b.recent.length ? b.recent.map((g) => {
    // Scored as on a crosstable: 1 for a win, ½ for a draw, 0 for a loss.
    const icon = g.result === 'win' ? '1' : g.result === 'draw' ? '½' : '0';
    const verb = g.result === 'win' ? 'beat NAGS' : g.result === 'draw' ? 'drew with NAGS'
      : g.reason === 'resign' ? 'resigned to NAGS' : g.reason === 'abandon' ? 'abandoned a game vs NAGS' : 'lost to NAGS';
    const how = g.result === 'draw' ? ` (${g.reason})` : g.reason === 'checkmate' && g.plies ? ` in ${Math.ceil(g.plies / 2)} moves` : '';
    return `<li class="${g.result}${lastBoard && !seen.has(key(g)) ? ' fresh' : ''}">
      <span class="fi" aria-hidden="true">${icon}</span>
      <span class="ft"><b>${esc(g.name)}</b> ${verb}${how}${g.elo_delta != null ? ` <em class="ed">${fmtDelta(g.elo_delta)}</em>` : ''}<small>${LEVEL_LABEL[g.level]} · ${ago(g.finished_at, b.updated)}</small></span></li>`;
  }).join('') : empty('No games yet.'));
}

// Re-renders only when the content changed, so rows don't replay their
// entrance animation on every poll.
function setHtml(id, html) {
  const el = $(id);
  if (el.dataset.h === html) return;
  el.dataset.h = html;
  el.innerHTML = html;
}
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;

function row(r, i, value, sub, move) {
  const mine = player && r.name === player.name ? ' mine' : '';
  const medal = i < 3 ? ` m${i + 1}` : '';
  return `<li class="${move}${mine}" style="--i:${i}">
    <span class="rk${medal}">${i + 1}</span>
    <span class="nm"><b>${esc(r.name)}</b><small>${sub}</small></span>
    <span class="vl">${value}</span></li>`;
}

const empty = (text) => `<li class="empty">${text}</li>`;
const key = (g) => `${g.name}|${g.finished_at}|${g.result}`;
const pct = (n, d) => (d ? ((n ?? 0) / d) * 100 : 0).toFixed(1);
const winRate = (r) => Math.round((r.wins / Math.max(1, r.games)) * 100);
export const fmtDelta = (d) => (d >= 0 ? '+' : '−') + Math.abs(Math.round(d));
const fmtPts = (p) => (Number.isInteger(+p) ? String(+p) : (+p).toFixed(1));
function ago(t, now) {
  const s = Math.max(0, now - t);
  return s < 60 ? 'just now' : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : `${Math.floor(s / 86400)} d ago`;
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export function toast(text) {
  const t = document.createElement('div');
  t.className = 'toast';
  t.textContent = text;
  document.body.append(t);
  setTimeout(() => t.classList.add('out'), 3200);
  setTimeout(() => t.remove(), 3700);
}

export function init(changed) {
  onChange = changed;
  if (!enabled) return;
  $('leaderboard').hidden = false;
  $('lbTabs').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    tab = b.dataset.tab;
    $('lbTabs').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
    document.querySelectorAll('.lb-col').forEach((c) => c.classList.toggle('show', c.dataset.col === tab));
  });
  document.querySelector('.lb-col[data-col="winners"]').classList.add('show');
  renderProfile();
  loop();
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refreshSoon(); });
}
