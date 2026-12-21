// Admin panel: review rated games and anti-cheat flags. Talks to /api/admin on the
// Worker. Everything from the server is inserted as text, never as HTML.
import { API_URL } from './config.js';

if (window.top !== window.self) document.documentElement.textContent = ''; // refuse to run framed

const $ = (id) => document.getElementById(id);
const KEY = 'nags.adminToken';
let token = sessionStorage.getItem(KEY);
let flagInfo = {};
let offset = 0;
const PAGE = 50;

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') e.className = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? '' : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k instanceof Node ? k : String(k));
  return e;
}

async function api(method, path, body) {
  const res = await fetch(API_URL.replace(/\/$/, '') + '/api/admin' + path, {
    method,
    headers: { Authorization: `Admin ${token}`, ...(body ? { 'Content-Type': 'application/json' } : {}) },
    body: body ? JSON.stringify(body) : undefined,
    credentials: 'omit',
    referrerPolicy: 'no-referrer',
  });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401) { signOut('Your token was rejected.'); throw new Error('signed out'); }
  if (!res.ok) throw new Error(data.error ?? `HTTP ${res.status}`);
  return data;
}

const when = (t) => (t ? new Date(t * 1000).toLocaleString() : '—');
const susClass = (s) => (s >= 60 ? 'hi' : s >= 40 ? 'mid' : 'lo');

// ------------------------------------------------------------------ sign-in
$('signinForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  token = $('token').value.trim();
  $('token').value = '';
  $('signinError').textContent = '';
  try {
    await start();
    sessionStorage.setItem(KEY, token);
  } catch (err) {
    if (err.message !== 'signed out') signOut(err.message === 'not found' ? 'Admin access is not enabled on the server.' : err.message);
  }
});

function signOut(message = '') {
  token = null;
  sessionStorage.removeItem(KEY);
  $('panel').hidden = true;
  $('signin').hidden = false;
  $('signinError').textContent = message;
}
$('signoutBtn').onclick = () => signOut();

async function start() {
  const s = await api('GET', '/session');
  flagInfo = s.flags;
  $('signin').hidden = true;
  $('panel').hidden = false;
  await Promise.all([loadStats(), loadGames()]);
}

// -------------------------------------------------------------------- lists
async function loadStats() {
  const s = await api('GET', '/stats');
  loadGrowth().catch(()=>{ $('growth').textContent='Growth data unavailable.'; });
  const items = [['Rated games', s.games], ['Player wins', s.wins], ['Draws', s.draws], ['To review', s.to_review],
    ['Ruled cheating', s.cheats], ['Ruled clean', s.cleared], ['Players', s.players], ['Banned', s.banned]];
  $('stats').replaceChildren(...items.map(([k, v]) => el('div', { class: 'stat' }, el('b', {}, v ?? 0), el('span', {}, k))));
}

async function loadGames() {
  const q = new URLSearchParams({ status: $('fStatus').value, sort: $('fSort').value, limit: PAGE, offset });
  if ($('fLevel').value) q.set('level', $('fLevel').value);
  if ($('fPlayer').value.trim()) q.set('player', $('fPlayer').value.trim());
  const { games, more } = await api('GET', '/games?' + q);
  $('games').replaceChildren(...(games.length ? games.map(gameRow)
    : [el('tr', {}, el('td', { colspan: 8, class: 'muted' }, 'No games match.'))]));
  $('prevBtn').disabled = offset === 0;
  $('nextBtn').disabled = !more;
}

function gameRow(g) {
  return el('tr', { onclick: () => openGame(g.id) },
    el('td', {}, when(g.finished_at)),
    el('td', {}, g.name, g.banned ? el('span', { class: 'tag v-cheat' }, 'banned') : null),
    el('td', {}, g.level),
    el('td', {}, `${g.result} (${g.reason})`),
    el('td', {}, g.plies ?? '—'),
    el('td', { class: `sus ${susClass(g.suspicion)}` }, g.suspicion, g.analysed ? ' ⚙' : ''),
    el('td', {}, g.flags.map((f) => el('span', { class: 'tag', title: flagInfo[f]?.label ?? f }, f))),
    el('td', { class: g.verdict ? `v-${g.verdict}` : 'muted' }, g.verdict ?? '—'));
}

const reload = () => { offset = 0; loadGames().catch(show); };
for (const id of ['fStatus', 'fLevel', 'fSort']) $(id).onchange = reload;
$('fPlayer').onkeydown = (e) => { if (e.key === 'Enter') reload(); };
$('refreshBtn').onclick = () => { loadStats().catch(show); loadGames().catch(show); };
$('prevBtn').onclick = () => { offset = Math.max(0, offset - PAGE); loadGames().catch(show); };
$('nextBtn').onclick = () => { offset += PAGE; loadGames().catch(show); };

function show(err) { if (err.message !== 'signed out') alert(err.message); }

// ------------------------------------------------------------------- detail
async function openGame(id) {
  const g = await api('GET', '/games/' + id).catch(show);
  if (!g) return;
  const moves = g.moves ? g.moves.split(' ') : [];
  const humanFirst = g.color === 'w';
  const note = el('textarea', { placeholder: 'Review note (optional)' });
  note.value = g.review_note ?? '';
  const verdict = (v) => async () => {
    await api('POST', `/games/${id}/review`, { verdict: v, note: note.value }).catch(show);
    $('detail').close();
    loadStats().catch(show); loadGames().catch(show);
  };
  const banBtn = el('button', { class: g.banned ? 'ghost' : 'danger', onclick: async () => {
    if (!confirm(g.banned ? `Unban ${g.name}?` : `Ban ${g.name} from rated play and hide them from the leaderboard?`)) return;
    await api('POST', `/players/${g.player_id}/ban`, { banned: !g.banned }).catch(show);
    $('detail').close();
    loadStats().catch(show); loadGames().catch(show);
  } }, g.banned ? 'Unban player' : 'Ban player');

  $('detailBody').replaceChildren(
    el('h2', {}, `${g.name} — ${g.level}, played ${g.color === 'w' ? 'White' : 'Black'}`),
    el('dl', {},
      el('dt', {}, 'Result'), el('dd', {}, `${g.result} by ${g.reason} in ${g.plies ?? '?'} plies`),
      el('dt', {}, 'Started'), el('dd', {}, when(g.started_at)),
      el('dt', {}, 'Finished'), el('dd', {}, `${when(g.finished_at)} (${g.finished_at - g.started_at}s)`),
      el('dt', {}, 'Suspicion'), el('dd', { class: `sus ${susClass(g.suspicion)}` }, g.suspicion),
      el('dt', {}, 'Tab left on own turn'), el('dd', {}, g.blurs ?? 'not reported'),
      el('dt', {}, 'Verdict'), el('dd', {}, g.verdict ? `${g.verdict} (${when(g.reviewed_at)})` : 'unreviewed')),
    el('h2', {}, 'Flags'),
    g.flags.length ? el('ul', {}, g.flags.map((f) => el('li', {}, el('b', {}, f), ' — ', flagInfo[f]?.label ?? '')))
      : el('p', { class: 'muted' }, 'None.'),
    el('h2', {}, 'Engine analysis'),
    g.analysis ? el('pre', {}, JSON.stringify(g.analysis, null, 2))
      : el('p', { class: 'muted' }, 'Not analysed yet. Run tools/anticheat.py to check engine moves and player accuracy.'),
    el('h2', {}, 'Moves (player in green, time on the move)'),
    moves.length ? el('div', { class: 'moves' }, moves.map((m, i) => {
      const mine = (i % 2 === 0) === humanFirst;
      const t = g.times?.[i];
      return el('span', { class: mine ? 'me' : '' }, `${Math.floor(i / 2) + 1}${i % 2 ? '…' : '.'} ${m}`,
        t != null ? ` ${(t / 1000).toFixed(1)}s` : '');
    })) : el('p', { class: 'muted' }, 'Not recorded (game finished before move recording was added).'),
    el('h2', {}, 'Review'),
    note,
    el('div', { class: 'actions' },
      el('button', { class: 'danger', onclick: verdict('cheat') }, 'Rule: cheating (removes from leaderboard)'),
      el('button', { onclick: verdict('clean') }, 'Rule: clean'),
      el('button', { class: 'ghost', onclick: verdict(null) }, 'Clear verdict'),
      banBtn,
      el('button', { class: 'ghost', onclick: () => openPlayer(g.player_id) }, 'All games by this player')));
  if (!$('detail').open) $('detail').showModal();
}

async function openPlayer(pid) {
  const p = await api('GET', '/players/' + pid).catch(show);
  if (!p) return;
  const w = p.games.filter((g) => g.result === 'win').length;
  $('detailBody').replaceChildren(
    el('h2', {}, `${p.name}${p.banned ? ' (banned)' : ''}`),
    el('p', { class: 'muted' }, `Joined ${when(p.created_at)} · ${p.games.length} games · ${w} wins`),
    el('table', {}, el('tbody', {}, p.games.map((g) => el('tr', { onclick: () => openGame(g.id) },
      el('td', {}, when(g.finished_at)), el('td', {}, g.level), el('td', {}, `${g.result} (${g.reason})`),
      el('td', { class: `sus ${susClass(g.suspicion)}` }, g.suspicion),
      el('td', {}, g.flags.map((f) => el('span', { class: 'tag' }, f))),
      el('td', { class: g.verdict ? `v-${g.verdict}` : 'muted' }, g.verdict ?? '—'))))));
}

$('logBtn').onclick = async () => {
  const { log } = await api('GET', '/log').catch(show) ?? {};
  if (!log) return;
  $('detailBody').replaceChildren(el('h2', {}, 'Audit log (latest 100)'),
    el('table', {}, el('tbody', {}, log.map((r) => el('tr', {},
      el('td', {}, when(r.at)), el('td', {}, r.action), el('td', {}, r.detail ?? ''), el('td', { class: 'muted' }, r.ip_hash ?? ''))))));
  $('detail').showModal();
};

if (token) start().catch((e) => { if (e.message !== 'signed out') signOut(e.message); });

async function loadGrowth() {
  const m=await api('GET','/metrics');
  const totals=Object.fromEntries(m.totals.map(row=>[row.event,row]));
  const fraction=(a,b)=>b?(100*a/b).toFixed(1)+'%':'—';
  const items=[
    ['Profiles',m.registrations],['Invited',m.referrals],['Browsers',totals.visit?.visitors||0],
    ['Started',totals.play?.hits||0],['Finished',totals.finish?.hits||0],['Shared',totals.share?.hits||0],
    ['Puzzles solved',totals.puzzle?.hits||0],
    ['Registration rate',fraction(totals.signup?.visitors||0,totals.visit?.visitors)],
    ['Day 7 return',fraction(m.retention.retained,m.retention.eligible)],
  ];
  const summary=(label,rows)=>el('p',{},label+' · '+(rows.join(' / ')||'No data yet'));
  $('growth').replaceChildren(
    el('div',{class:'stats'},items.map(([k,v])=>el('div',{class:'stat'},el('b',{},v),el('span',{},k)))),
    summary('Sources',m.sources.map(s=>s.source+' '+s.visitors)),
    summary('Founder votes',m.votes.map(v=>v.vote+' '+v.votes)),
    el('table',{},el('thead',{},el('tr',{},['UTC day','Active browsers','Starts','Finishes'].map(k=>el('th',{},k)))),
      el('tbody',{},m.days.map(d=>el('tr',{},[new Date(d.day*86400000).toISOString().slice(0,10),d.visitors,d.plays,d.finishes].map(v=>el('td',{},v)))))),
  );
}

async function reports() {
  const result = await api('GET','/rapid');
  const list = $('reports');
  list.replaceChildren();
  if (!result.reports.length) list.textContent='No open reports.';
  for (const r of result.reports) {
    const action=(label,path,data)=>el('button',{onclick:async()=>{
      if (!confirm(label+'?')) return;
      try { await api('POST',path,data); await reports(); } catch (err) { show(err); }
    }},label);
    const item = el('section',{class:'card'},el('h3',{},r.name+' · '+r.category),
      el('p',{},r.white+' vs '+r.black+' · '+when(r.created)+' · '+(r.rated?'Ranked':'Unrated')),
      el('p',{},r.reason || 'In progress. Refresh after the game for the full record.'));
    if (r.finished) {
      const times=JSON.parse(r.times);
      const decision={match:r.match,reporter:r.reporter};
      item.append(el('p',{},r.moves.split(' ').map((m,i)=>m+' ('+times[i]+'ms)').join(' ')),
        action('Close report','/rapid',{...decision,voidGame:false}));
      if (!r.voided) item.append(action('Void result and reverse rating change','/rapid',{...decision,voidGame:true}));
    }
    item.append(action((r.banned?'Unban ':'Ban ')+r.name,'/players/'+r.target+'/ban',{banned:!r.banned}));
    list.append(item);
  }
}
$('refreshReports').onclick=()=>reports().catch(show);
