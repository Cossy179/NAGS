import { initVault } from './vault.js';
import { API_URL } from './config.js';

export function load(key, fallback = null) {
  try {
    return JSON.parse(localStorage.getItem('nags.' + key)) ?? fallback;
  } catch {
    return fallback;
  }
}
export function save(key, value) {
  try {
    if (value == null) localStorage.removeItem('nags.' + key);
    else localStorage.setItem('nags.' + key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}
export const randomId = (bytes = 16) =>
  Array.from(crypto.getRandomValues(new Uint8Array(bytes)), (n) => n.toString(16).padStart(2, '0')).join('');
export const viewer = () => load('player');
const initialKey = viewer()?.key;
export async function request(path, data, player = viewer()) {
  const res = await fetch(API_URL.replace(/\/$/, '') + '/api/platform/' + path, {
    method: data ? 'POST' : 'GET',
    credentials: 'omit',
    referrerPolicy: 'no-referrer',
    headers: {
      ...(data ? { 'Content-Type': 'application/json' } : {}),
      ...(player ? { Authorization: 'Bearer ' + player.id + '.' + player.key } : {}),
    },
    body: data ? JSON.stringify(data) : undefined,
    signal: AbortSignal.timeout(10000),
    keepalive: !!data && JSON.stringify(data).length < 24000,
  });
  const value = await res.json().catch(() => ({}));
  if (!res.ok)
    throw Object.assign(new Error(value.error || 'Service unavailable. Please try again.'), {
      status: res.status,
      value,
    });
  return value;
}

const ref = new URLSearchParams(location.search).get('ref');
if (ref && /^[a-f0-9]{16}$/.test(ref)) save('invite', ref);
function source() {
  if (ref) return 'referral';
  if (!document.referrer) return 'direct';
  let url;
  try {
    url = new URL(document.referrer);
  } catch {
    return 'other';
  }
  if (url.origin === location.origin) return load('source', 'direct');
  if (/google|bing|duckduckgo/.test(url.hostname)) return 'search';
  if (/reddit|twitter|facebook|instagram|tiktok|youtube|^x\.com/.test(url.hostname)) return 'social';
  return 'other';
}
export function track(event) {
  if (!load('metrics') || navigator.globalPrivacyControl) return;
  const visitor = load('visitor') || randomId();
  save('visitor', visitor);
  if (event === 'visit') save('source', source());
  request('event', { event, visitor, source: load('source', 'direct') }, null).catch(() => {});
}

// Every public page shares this footer. Load the games only on discovery.
function initArcade() {
  const footer = document.querySelector('.foot');
  if (!footer) return;
  const trigger = document.createElement('button');
  trigger.id = 'arcadeCoin';
  trigger.type = 'button';
  trigger.title = 'Insert coin';
  trigger.setAttribute('aria-label', 'Open Night Arcade');
  trigger.setAttribute('aria-haspopup', 'dialog');
  footer.append(trigger);
  const theme = () => document.body.classList.toggle('aurora', load('arcade.aurora') === true);
  theme();
  window.addEventListener('pageshow', theme);
  window.addEventListener('storage', event => {
    if (event.key === 'nags.arcade.aurora') theme();
  });

  const busy = () => document.querySelector('dialog[open], .modal:not([hidden]), .bv-promo:not([hidden])');
  async function open() {
    if (busy() || trigger.hasAttribute('aria-busy')) return;
    trigger.setAttribute('aria-busy', 'true');
    trigger.textContent = '';
    try {
      const arcade = await import('./arcade.js');
      if (!busy()) await arcade.open();
    } catch {
      trigger.textContent = 'Arcade offline · Retry';
    } finally {
      trigger.removeAttribute('aria-busy');
    }
  }
  trigger.onclick = open;
  const code = 'arcade';
  let matched = 0;
  window.addEventListener('keydown', event => {
    if (event.key === 'Shift') return;
    if (event.defaultPrevented || event.isComposing || event.repeat || event.ctrlKey || event.metaKey ||
        event.altKey || event.target.isContentEditable || event.target.closest?.('input, textarea, select, dialog, [role=textbox]') ||
        busy()) {
      matched = 0;
      return;
    }
    const key = event.key.toLowerCase();
    matched = key === code[matched] ? matched + 1 : Number(key === code[0]);
    if (matched === code.length) { matched = 0; open(); }
  });
  if (location.hash === '#arcade') {
    // Consume the fragment before the puzzle router reads it as a puzzle ID.
    history.replaceState(history.state, '', location.pathname + location.search);
    open();
  }
}

function initSite() {
  const link = document.querySelector('.member-link');
  if (link && viewer()?.member) link.textContent = 'Dashboard';
  const toggle = document.querySelector('#metrics');
  if (toggle) {
    toggle.checked = !!load('metrics') && !navigator.globalPrivacyControl;
    toggle.disabled = !!navigator.globalPrivacyControl;
    toggle.onchange = () => {
      save('metrics', toggle.checked);
      if (toggle.checked) track('visit');
      else {
        save('source', null);
        save('visitor', null);
      }
    };
  }
  track('visit');
  initArcade();
  initVault(load, save, viewer);
  // A second tab must not upload a previous player's progress under a new name.
  window.addEventListener('storage', (e) => {
    if (e.key === 'nags.player' && viewer()?.key !== initialKey) location.reload();
  });
  window.addEventListener('pageshow', (e) => {
    if (e.persisted && viewer()?.key !== initialKey) location.reload();
  });
}
initSite();

const fields = { puzzles: 'puzzles.progress', contracts: 'contracts.completions' };
function snapshot(id) {
  return Object.fromEntries(
    Object.entries(fields).map(([k, name]) => [k, load('user.' + id + '.' + name, {})])
  );
}
function write(id, value) {
  return Object.entries(fields).every(([k, name]) => save('user.' + id + '.' + name, value[k]));
}
export function mergeProgress(left, right) {
  const a = left.puzzles || {},
    b = right.puzzles || {};
  const puzzles = { ...a, ...b };
  for (const key of ['solved', 'failed', 'daily', 'revealed', 'dailyRevealed'])
    puzzles[key] = { ...a[key], ...b[key] };
  for (const [id, result] of Object.entries(a.solved || {}))
    if (result === 'clean') puzzles.solved[id] = 'clean';
  puzzles.best = Math.max(a.best || 0, b.best || 0);
  puzzles.changed = Math.max(a.changed || 0, b.changed || 0);
  puzzles.streak = (a.changed || 0) > (b.changed || 0) ? a.streak : (b.streak ?? a.streak);
  const l = left.contracts || {},
    r = right.contracts || {};
  const contracts = { ...l.contracts };
  for (const [key, item] of Object.entries(r.contracts || {})) {
    const old = contracts[key];
    if (!old || item.count > old.count || (item.count === old.count && item.last > old.last))
      contracts[key] = item;
  }
  return { puzzles, contracts: { contracts, daily: { ...l.daily, ...r.daily } } };
}
let syncing = Promise.resolve();
export function sync() {
  const player = viewer();
  if (!player?.member) return Promise.resolve();
  const task = async () => {
    let remote = await request('progress', null, player);
    for (let retry = 0; retry < 4; retry++) {
      const merged = mergeProgress(remote.progress, snapshot(player.id));
      write(player.id, merged);
      if (JSON.stringify(merged) === JSON.stringify(remote.progress)) return;
      try {
        await request('progress', { revision: remote.revision, progress: merged }, player);
        return;
      } catch (e) {
        if (e.status !== 409) throw e;
        remote = e.value;
      }
    }
    throw new Error('Sync busy. Try again.');
  };
  syncing = syncing.catch(() => {}).then(task);
  return syncing;
}

export function storageForPlay() {
  const player = viewer();
  try {
    if (!player?.member) return localStorage;
    const prefix = 'nags.user.' + player.id + '.';
    return {
      getItem: (k) => localStorage.getItem(prefix + k.slice(5)),
      removeItem: (k) => localStorage.removeItem(prefix + k.slice(5)),
      setItem(k, v) {
        // safeStorage() probes availability with a non-object sentinel.
        if (k === 'nags.puzzles.probe') return localStorage.setItem(prefix + k.slice(5), v);
        const value = JSON.parse(v);
        value.changed = Date.now();
        localStorage.setItem(prefix + k.slice(5), JSON.stringify(value));
        sync().catch(() => {}); // retained locally for the next sync
      },
    };
  } catch {
    return null;
  }
}

export async function restoreProgress() {
  if (viewer()?.member)
    await Promise.race([sync().catch(() => {}), new Promise((resolve) => setTimeout(resolve, 1800))]);
  return storageForPlay();
}

export function importGuest(id) {
  const guest = { puzzles: load(fields.puzzles, {}), contracts: load(fields.contracts, {}) };
  if (write(id, mergeProgress(guest, snapshot(id)))) {
    for (const name of Object.values(fields)) save(name, null);
  }
  const game = load('guestGame');
  if (game && save('outbox.' + id + '.' + game.id, game)) save('guestGame', null);
}

export async function flushGames(player = viewer()) {
  if (!player?.member) return;
  const prefix = 'nags.outbox.' + player.id + '.';
  for (const key of Object.keys(localStorage).filter((k) => k.startsWith(prefix))) {
    const raw = localStorage.getItem(key);
    if (!raw) continue;
    await request('practice', JSON.parse(raw), player);
    if (raw === localStorage.getItem(key)) localStorage.removeItem(key);
  }
}
