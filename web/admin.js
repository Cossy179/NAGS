// Admin panel: how the site is doing, who plays, and what needs a decision.
// Talks to /api/admin on the Worker. Everything from the server is inserted as
// text, never as HTML.
import { API_URL } from './config.js';
import { CONTRACTS } from './contracts.js';
import { el, icon, num, share, sum, columns, lines, board, hourName, ranked, splits, legend, ramp, spark, table, OUTCOMES } from './admin-charts.js';
import { LEVELS, REASONS, connect, setFlags, flagName, when, ago, lasted, fullMoves, plural, gameTable,
  openGame, openPlayer, openMatch, confirmed, act, setBan, closeSheets, report } from './admin-case.js';

if (window.top !== window.self) document.documentElement.textContent = ''; // refuse to run framed

const $ = (id) => document.getElementById(id);
const KEY = 'nags.adminToken', RANGE = 'nags.adminRange';
const view = $('view');
let token = sessionStorage.getItem(KEY);
let days = sessionStorage.getItem(RANGE) ?? '28';
let live = null;    // the latest /live answer
let older = false;  // the Worker is a version from before the dashboard
let cache = new Map();
let ticket = 0;

async function api(path, data) {
  // A request without a token counts as a failed sign-in, and a few of those lock the panel.
  if (!token) throw new Error('signed out');
  const used = token;
  let res;
  try {
    res = await fetch(API_URL.replace(/\/$/, '') + '/api/admin' + path, {
      method: data ? 'POST' : 'GET',
      headers: { Authorization: `Admin ${used}`, ...(data ? { 'Content-Type': 'application/json' } : {}) },
      body: data ? JSON.stringify(data) : undefined, credentials: 'omit', referrerPolicy: 'no-referrer',
    });
  } catch { throw new Error('The server couldn’t be reached.'); }
  const answer = await res.json().catch(() => ({}));
  if (used !== token) throw new Error('signed out');
  if (res.status === 401) { signOut('That token was rejected.'); throw new Error('signed out'); }
  if (!res.ok) throw Object.assign(new Error(answer.error ?? `The server answered ${res.status}.`), { status: res.status });
  return answer;
}

// ---------------------------------------------------------------- sign in
$('signinForm').addEventListener('submit', async (ev) => {
  ev.preventDefault();
  token = $('token').value.trim();
  $('signinError').textContent = '';
  if (!token) return;
  const button = ev.submitter ?? $('signinForm').querySelector('button');
  button.disabled = true;
  await start();
  button.disabled = false;
});

function signOut(message = '') {
  token = live = null;
  cache = new Map();
  ticket++;
  sessionStorage.removeItem(KEY);
  closeSheets();
  view.replaceChildren();
  $('panel').hidden = true;
  $('signin').hidden = false;
  $('signinError').textContent = message;
  document.title = 'NAGS admin';
  $('token').select(); // so the next try replaces a rejected one
}
$('signoutBtn').onclick = () => signOut();

// The token is checked once, on its own, before anything else asks for data.
async function start() {
  try {
    const session = await api('/session');
    setFlags(session.flags);
    sessionStorage.setItem(KEY, token);
    $('token').value = '';
    $('signin').hidden = true;
    $('panel').hidden = false;
    poll();
    draw();
  } catch (err) {
    if (err.message !== 'signed out') signOut(err.status === 404 ? 'Admin access isn’t switched on at the server.' : err.message);
  }
}

// ------------------------------------------------------------ right now
let polled = 0;
async function poll() {
  if (!token || older || document.hidden) return;
  polled = Date.now();
  try { live = await api('/live'); } catch { return; }
  paintLive();
}
setInterval(poll, 60e3);
document.addEventListener('visibilitychange', () => {
  if (document.hidden || !token || Date.now() - polled < 60e3) return;
  poll();
  if (!cache.has(days) || Date.now() - cache.get(days).read > STALE) draw();
});

function paintLive() {
  const due = live ? live.to_review + live.reports : 0;
  $('waiting').hidden = !due;
  $('waiting').textContent = num(due);
  $('waiting').title = plural(due, 'thing') + ' waiting for a decision';
  document.title = (due ? `(${due}) ` : '') + $('where').textContent + ' · NAGS admin';
  for (const node of view.querySelectorAll('[data-live]')) node.replaceWith(LIVE[node.dataset.live]());
}
// Pieces of the page that follow /live. Each redraws itself in place.
const LIVE = {
  now: () => el('dl', { class: 'now', 'data-live': 'now' }, [
    [live?.playing, 'rated games in play'], [live && live.boards * 2 + live.queue, 'people in human rapid'],
    [live?.signed_in, 'profiles signed in'], [live && live.to_review + live.reports, 'waiting for you', '#fair'],
  ].map(([n, text, href]) => el('div', { class: href && n ? 'due' : null }, el('dt', {}, text), el('dd', {}, n == null ? '–' : href && n ? el('a', { href }, num(n)) : num(n))))),
  due: () => el('span', { 'data-live': 'due' }, due()),
};
function due() {
  if (!live) return '';
  const parts = [live.to_review && plural(live.to_review, 'game'), live.reports && plural(live.reports, 'report')].filter(Boolean);
  if (!parts.length) return ' Nothing is waiting for you.';
  return [' ', el('a', { href: '#fair' }, parts.join(' and ')), live.to_review + live.reports === 1 ? ' is' : ' are', ' waiting for your decision.'];
}

// --------------------------------------------------------------- numbers
const STALE = 5 * 60e3;
async function numbers(fresh) {
  const kept = cache.get(days);
  if (kept && !fresh && Date.now() - kept.read < STALE) return kept;
  const asked = days, data = await api('/analytics?days=' + asked);
  data.read = Date.now();
  cache.set(asked, data);
  return data;
}
const day = (n, options = { day: 'numeric', month: 'short' }) => new Date(n * 864e5).toLocaleDateString('en-GB', { timeZone: 'UTC', ...options });
const SPAN = { 7: '7 days', 28: '28 days', 84: '12 weeks', 364: '52 weeks' };
const within = (a) => (a.range.compare ? 'in the last ' + SPAN[a.range.days] : a.lifetime.since ? 'since ' + day(Math.floor(a.lifetime.since / 86400), { day: 'numeric', month: 'long', year: 'numeric' }) : 'so far');
const earlier = (a) => 'the ' + SPAN[a.range.days] + ' before';
const all = (t) => t.rated + t.casual + t.rapid;
const tally = (rows, key = 'games') => Object.fromEntries(['win', 'draw', 'loss'].map((r) => [r, sum(rows.filter((x) => x.result === r).map((x) => x[key]))]));
const three = (t) => [t.win, t.draw, t.loss];

// One entry per bar, named by its first day.
function slots(a) {
  const { from, step, count } = a.range;
  return Array.from({ length: count }, (_, i) => {
    const first = from + i * step, last = first + step - 1, final = i === count - 1;
    return { name: step === 1 && final ? 'Today' : day(first), partial: step === 1 && final,
      full: step === 1 ? day(first, { weekday: 'long', day: 'numeric', month: 'long' }) : `${day(first)} to ${day(last)}`, note: final ? 'So far' : null };
  });
}
const each = (a) => (a.range.step === 1 ? 'day' : a.range.step === 7 ? 'week' : 'four weeks');

function moved(now, then) {
  if (!then && now) return el('span', { class: 'change even' }, 'none before');
  const gap = now - then, name = gap > 0 ? 'up' : gap < 0 ? 'down' : 'same';
  const text = !gap ? 'no change' : `${num(Math.abs(gap))} ${gap > 0 ? 'more' : 'fewer'}${then >= 20 ? ` (${Math.round((100 * Math.abs(gap)) / then)}%)` : ''}`;
  return el('span', { class: 'change ' + { up: 'up', down: 'fell', same: 'even' }[name] }, icon(name), text);
}

// ---------------------------------------------------------------- pieces
const headline = (first, second) => el('h2', {}, first, ' ', el('span', {}, second));
const figuresOf = (rows) => el('dl', { class: 'facts' }, rows.map(([v, k]) => el('div', {}, el('dt', {}, k), el('dd', {}, v))));
// A headline from the numbers, a sentence about it, and up to four figures beside it.
const hero = (first, second, story, figures) => el('header', { class: figures ? 'hero beside' : 'hero' }, el('div', {}, headline(first, second), el('p', { class: 'story' }, story)), figures ? figuresOf(figures) : null);
const nothing = (text) => el('div', { class: 'empty' }, el('p', {}, text));
const grid = (...cards) => el('div', { class: 'grid' }, cards);
function card(title, note, body, { size = '', rows, key } = {}) {
  const head = el('div', { class: 'head' }, el('div', {}, el('h3', {}, title), note ? el('p', {}, note) : null), key ? legend(key) : null);
  if (rows) head.append(swap(body, rows));
  return el('section', { class: 'card ' + size }, head, body);
}
// Every chart can be read as a table instead.
function swap(chart, rows) {
  let list;
  const button = el('button', { type: 'button', class: 'iconbtn swap', 'aria-pressed': 'false', 'aria-label': 'Show as a table', title: 'Show as a table', onclick() {
    const on = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', String(on));
    list ??= el('div', { class: 'scroll', tabindex: 0 }, rows());
    (on ? chart : list).replaceWith(on ? list : chart);
  } }, icon('table'));
  return button;
}
const byDay = (a, names, value) => () => table([a.range.step === 1 ? 'Day (UTC)' : 'From (UTC)', ...names], slots(a).map((s, i) => [s.full, ...value(i)]).reverse());

// -------------------------------------------------------------- overview
const FIGURES = [
  { id: 'games', name: 'Games finished', unit: 'games', at: (s, i) => s.rated[i] + s.casual[i] + s.rapid[i], total: all,
    note: 'Rated, casual and human rapid. Casual games are only recorded for players with a profile.' },
  { id: 'active', name: 'Active players', unit: 'players', note: 'Everyone who finished at least one game.' },
  { id: 'back', name: 'Returning players', unit: 'players', note: 'Played on a later day than the one they joined.' },
  { id: 'players', name: 'New players', unit: 'players', note: 'Picked a name and started their first rated game.' },
  { id: 'profiles', name: 'New profiles', unit: 'profiles', note: 'Saved a profile to keep their progress.' },
].map((f) => ({ at: (s, i) => s[f.id][i], total: (t) => t[f.id], ...f }));
let figure = 'games';

function figures(a) {
  const comparable = a.totals.then && a.lifetime.since && a.lifetime.since < a.range.from * 86400;
  const panel = el('div', { class: 'figure', id: 'figure', role: 'tabpanel', 'aria-labelledby': 'fig-' + figure });
  const tabs = FIGURES.map((f) => el('button', { type: 'button', role: 'tab', id: 'fig-' + f.id, 'aria-controls': 'figure', onclick: () => choose(f) },
    el('span', {}, f.name), el('strong', {}, num(f.total(a.totals.now))), comparable ? moved(f.total(a.totals.now), f.total(a.totals.then)) : null,
    spark(a.series.rated.map((_, i) => f.at(a.series, i)))));
  const list = el('div', { class: 'figtabs', role: 'tablist', 'aria-label': 'Choose a number to chart', onkeydown(ev) {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[ev.key];
    if (!step) return;
    ev.preventDefault();
    const next = (FIGURES.findIndex((f) => f.id === figure) + step + FIGURES.length) % FIGURES.length;
    choose(FIGURES[next]);
    tabs[next].focus();
  } }, tabs);
  function choose(f) {
    figure = f.id;
    tabs.forEach((tab, i) => { const on = FIGURES[i] === f; tab.setAttribute('aria-selected', String(on)); tab.tabIndex = on ? 0 : -1; });
    panel.setAttribute('aria-labelledby', 'fig-' + f.id);
    const before = a.before && ((i) => f.at(a.before, i)), title = `${f.name} per ${each(a)}`;
    const bars = slots(a).map((s, i) => ({ ...s, values: [f.at(a.series, i)], before: before?.(i),
      note: [f.id === 'games' && f.at(a.series, i) ? [a.series.rated[i] + ' rated', a.series.casual[i] + ' casual', a.series.rapid[i] + ' rapid'].join(', ') : null, s.note].filter(Boolean).join('. ') || null }));
    const chart = columns({ name: title, slots: bars, series: [{ name: f.unit, color: 'var(--lime)' }], before: a.before && SPAN[a.range.days] + ' earlier', height: 300 });
    const key = a.before && sum(bars.map((b) => b.before)) ? legend([{ name: 'Last ' + SPAN[a.range.days], color: 'var(--lime)' }, { name: 'The ' + SPAN[a.range.days] + ' before', color: 'var(--ghost)' }]) : null;
    panel.replaceChildren(el('div', { class: 'head' }, el('div', {}, el('h3', {}, title), el('p', {}, f.note)), key,
      swap(chart, byDay(a, [f.name, ...(before ? [SPAN[a.range.days] + ' earlier'] : [])], (i) => [num(f.at(a.series, i)), ...(before ? [num(before(i))] : [])]))), chart);
  }
  choose(FIGURES.find((f) => f.id === figure));
  return el('section', { class: 'figures', 'aria-label': 'Main numbers' }, list, panel);
}

function story(a) {
  const { now, then } = a.totals, games = all(now), out = [];
  if (then) {
    const before = all(then), gap = games - before;
    out.push(!games && !before ? `It was quiet in ${earlier(a)} too.` : !before ? (a.lifetime.since >= a.range.from * 86400 ? `The first player joined on ${day(Math.floor(a.lifetime.since / 86400), { day: 'numeric', month: 'long' })}.` : `Nobody finished a game in ${earlier(a)}.`) : !gap ? `Exactly as many as in ${earlier(a)}.`
      : [el('b', {}, `${num(Math.abs(gap))} ${gap > 0 ? 'more' : 'fewer'}`), ` than in ${earlier(a)}`, before >= 20 ? `, ${gap > 0 ? 'up' : 'down'} ${Math.round((100 * Math.abs(gap)) / before)}%.` : '.']);
  } else out.push(`Everything ${within(a)}.`);
  const r = tally(a.levels), rated = sum(three(r));
  if (rated) out.push(' ', !r.win ? [el('b', {}, 'NAGS is unbeaten'), ` in ${plural(rated, 'rated game')}.`] : ['Players won ', el('b', {}, `${num(r.win)} of ${num(rated)}`), ' rated games against NAGS.']);
  return [...out, LIVE.due()];
}

const levelRows = (a) => LEVELS.map(([key, name]) => ({ name, values: three(tally(a.levels.filter((x) => x.level === key))) }));
function levelNote(rows) {
  const fair = rows.filter((r) => sum(r.values) >= 20).sort((a, b) => b.values[0] / sum(b.values) - a.values[0] / sum(a.values));
  const played = sum(rows.flatMap((r) => r.values));
  if (!played) return 'Rated games only.';
  if (fair.length > 1) return ['Players do best at ', el('b', {}, fair[0].name), ` (${share(fair[0].values[0], sum(fair[0].values))} won) and worst at ${fair.at(-1).name} (${share(fair.at(-1).values[0], sum(fair.at(-1).values))}).`];
  const wins = sum(rows.map((r) => r.values[0]));
  return wins ? `Players have won ${num(wins)} of ${num(played)} rated games.` : `Nobody has beaten NAGS in ${plural(played, 'rated game')} yet.`;
}
function rush(a) {
  const most = Math.max(...a.hours);
  if (sum(a.hours) < 20 || most < 3) return 'Too few games for a pattern yet. Every finished game lights up its hour (UTC).';
  const i = a.hours.indexOf(most), [name, hours] = hourName(i).split(' ');
  return ['Busiest: ', el('b', {}, `${name}, ${hours}`), ` UTC, with ${plural(most, 'game')}.`];
}
function rushRows(a) {
  return () => table(['Hour (UTC)', 'Games'], a.hours.map((n, i) => [hourName(i), num(n), n]).filter((r) => r[2]).sort((x, y) => y[2] - x[2]).map((r) => r.slice(0, 2)));
}

async function overview(fresh) {
  const [a, latest] = await Promise.all([numbers(fresh), api('/games?status=all&limit=8')]);
  const games = all(a.totals.now), rows = levelRows(a), entering = LIVE.now();
  entering.classList.add('enter');
  return [
    el('header', { class: 'hero wide' }, headline(games ? plural(games, 'game') : 'No games', games ? `from ${plural(a.totals.now.active, 'player')}.` : a.range.compare ? within(a) + '.' : 'yet.'),
      el('p', { class: 'story' }, story(a)),
      el('div', { class: 'scene' }, el('img', { class: 'knight', src: 'knight.webp', width: 1254, height: 1254, alt: '' }), entering)),
    figures(a),
    grid(
      card('Players against NAGS', levelNote(rows), a.totals.now.rated ? el('div', {}, splits(rows), el('div', { class: 'after' }, legend(OUTCOMES))) : nothing(`No rated games ${within(a)}.`), { size: 'w5 fill' }),
      card('When people play', rush(a), el('div', {}, board({ name: 'Games by hour of the week', values: a.hours, unit: (n) => (n === 1 ? 'game' : 'games') }), ramp('No games', plural(Math.max(1, ...a.hours), 'game') + ' in that hour')), { size: 'w7', rows: rushRows(a) }),
      card('Latest rated games', latest.games.length ? ['Open one to replay it. ', el('button', { type: 'button', class: 'plain', onclick: () => { Object.assign(cases, { status: 'all', level: '', player: '', sort: 'recent', offset: 0, chosen: true }); location.hash = '#fair'; } }, 'See them all')] : null,
        latest.games.length ? gameTable(latest.games, { who: true }) : nothing('No finished rated games yet.'), { size: 'w7' }),
      card('Most active players', `Every kind of game ${within(a)}.`, a.top.length ? el('div', { class: 'people' }, splits(a.top.map((p) => ({ name: p.name, sub: p.banned ? 'banned' : p.rated_games ? 'rated ' + p.elo : 'unrated', values: [p.wins, p.draws, p.losses], pick: () => openPlayer(p.id).catch(report) }))),
        el('div', { class: 'after' }, legend(OUTCOMES))) : nothing('Nobody has finished a game in this time.'), { size: 'w5 fill' }),
    ),
  ];
}

// --------------------------------------------------------------- players
const people = { q: '', sort: 'recent', offset: 0 };
async function playersView(fresh) {
  const [a, list] = await Promise.all([numbers(fresh), peopleTable()]);
  const { now } = a.totals, life = a.lifetime, starts = slots(a);
  let running = life.players - sum(a.series.players);
  const growth = a.series.players.map((n) => (running += n));
  const amounts = ['1', '2–4', '5–9', '10–24', '25+'].map((name, i) => ({ name, full: ['One game', '2 to 4 games', '5 to 9 games', '10 to 24 games', '25 games or more'][i], values: [a.depth[i]] }));
  return [
    hero(!life.players ? 'No players' : plural(life.players, 'player') + (a.range.compare ? ',' : ''), !life.players ? 'yet.' : a.range.compare ? (!now.players ? 'none of them new.' : now.players === life.players && now.players > 1 ? 'all of them new.' : `${num(now.players)} of them new.`) : within(a) + '.',
      ['Everyone who has picked a name and started a rated game. ', now.active ? [el('b', {}, num(now.active)), ` finished a game ${within(a)}.`] : `Nobody finished a game ${within(a)}.`],
      [[num(now.active), 'active'], [num(now.back), 'came back another day'], [num(life.profiles), 'saved a profile'], [num(life.banned), 'banned']]),
    grid(
      card('Players over time', !a.range.compare ? 'Everyone who has picked a name.' : now.players ? `Up ${num(now.players)} ${within(a)}.` : `Nobody new ${within(a)}.`, lines({ name: 'Total players over time', slots: starts, height: 280, low: 0, series: [{ name: 'players', color: 'var(--lime)', values: growth, area: true }] }),
        { size: 'w7', rows: byDay(a, ['Players', 'New'], (i) => [num(growth[i]), num(a.series.players[i])]) }),
      card('How much they play', !now.active ? null : a.depth[0] ? [el('b', {}, num(a.depth[0])), ` of ${plural(now.active, 'active player')} stopped after one game.`] : 'Everyone who played finished more than one game.',
        now.active ? columns({ name: 'Players by games finished', slots: amounts, series: [{ name: 'players', color: 'var(--lime)' }], height: 280, across: 'Games finished' }) : nothing('Nobody has finished a game in this time.'),
        { size: 'w5', rows: () => table(['Games finished', 'Players'], amounts.map((x) => [x.full, num(x.values[0])])) }),
      returning(a), ratings(a), founders(a),
      card('What founders want next', 'Votes from the first 100 profiles.', a.accounts.votes.length ? shares(ranked(a.accounts.votes.map((v) => ({ name: v.vote, value: v.votes })), { total: sum(a.accounts.votes.map((v) => v.votes)) })) : nothing('No votes yet.'), { size: 'w4' }),
      card('Invitations', life.profiles ? [el('b', {}, num(a.accounts.invited)), ` of ${plural(life.profiles, 'profile')} came from an invite link.`] : null,
        a.accounts.inviters.length ? ranked(a.accounts.inviters.map((p) => ({ name: p.name, value: p.invited, pick: () => openPlayer(p.id).catch(report) }))) : nothing('Nobody has joined from an invite yet.'), { size: 'w4 fill' }),
      el('section', { class: 'card w12' }, el('div', { class: 'head' }, el('div', {}, el('h3', {}, 'Everyone'), el('p', {}, 'Open a player to see their games and rating, or to ban them.'))), list),
    ),
  ];
}
const shares = (node) => { node.classList.add('shares'); return node; };

function returning(a) {
  const weeks = a.cohorts, few = Math.max(...weeks.map((c) => c.players)) < 10;
  const measured = weeks.filter((c) => c.players && c.back.length > 1), base = sum(measured.map((c) => c.players)), came = sum(measured.map((c) => c.back[1]));
  const cell = (c, n, i) => el('td', { class: !n ? (i % 2 ? 'zero alt' : 'zero') : 'q' + Math.ceil((n / c.players) * 5),
    title: c.players ? `${num(n)} of ${plural(c.players, 'player')} played ${plural(i + 1, 'week')} later` : null }, !c.players ? '' : few ? num(n) : share(n, c.players));
  return card('Do they come back?', base ? [el('b', {}, few ? `${num(came)} of ${num(base)}` : share(came, base)), ' of new players came back the week after they joined.'] : 'New players by the week they joined, and how many played again.',
    el('div', { class: 'scroll' }, el('table', { class: 'cohorts' },
      el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'Joined'), weeks.slice(1).map((_, i) => el('th', { scope: 'col' }, '+' + (i + 1), i ? null : el('span', { class: 'extra' }, ' week'))))),
      el('tbody', {}, weeks.slice(0, -1).map((c) => el('tr', {}, el('th', { scope: 'row' }, day(c.day), el('small', {}, c.players ? plural(c.players, 'player') : 'nobody')), c.back.slice(1).map((n, i) => cell(c, n, i))))))),
    { size: 'w7' });
}

function ratings(a) {
  const total = sum(a.ratings.map((r) => r.players));
  if (!total) return card('Ratings', null, nothing('Nobody has a rating yet.'), { size: 'w5' });
  const low = a.ratings[0].elo - 50, high = a.ratings.at(-1).elo + 50, count = new Map(a.ratings.map((r) => [r.elo, r.players]));
  const bars = Array.from({ length: (high - low) / 50 + 1 }, (_, i) => ({ name: String(low + i * 50), full: `Rated ${low + i * 50} to ${low + i * 50 + 49}`, values: [count.get(low + i * 50) ?? 0] }));
  const best = [...a.ratings].sort((x, y) => y.players - x.players)[0];
  return card('Ratings', total > 9 ? ['The most common rating is ', el('b', {}, `${best.elo} to ${best.elo + 49}`), '. New players start at 1200.'] : `${plural(total, 'player')} with a rating. New players start at 1200.`,
    columns({ name: 'Players by rating', slots: bars, series: [{ name: 'players', color: 'var(--lime)' }], height: 290, across: 'Rating',
      marks: [['Casual level', 1400], ['Club level', 1800], ['Expert level', 2200], ['Master level', 2500]].map(([name, elo]) => ({ name, at: (elo - low) / 50 })).filter((m) => m.at > 0 && m.at < bars.length) }),
    { size: 'w5', rows: () => table(['Rating', 'Players'], a.ratings.map((r) => [`${r.elo} to ${r.elo + 49}`, num(r.players)])) });
}

function founders(a) {
  const taken = a.accounts.founders;
  return card('Founder places', taken < 100 ? [el('b', {}, num(100 - taken)), ' of the first 100 places are left.'] : 'All 100 places are taken.',
    el('div', { class: 'pair' }, el('div', { class: 'places', role: 'img', 'aria-label': `${taken} of 100 founder places taken` }, Array.from({ length: 100 }, (_, i) => el('i', { class: i < taken ? 'on' : (i + Math.floor(i / 10)) % 2 ? 'alt' : null }))),
      figuresOf([[num(taken), 'taken'], [num(100 - taken), 'left']])), { size: 'w4' });
}

const SORTS = [['recent', 'Played most recently'], ['newest', 'Newest'], ['rating', 'Highest rated'], ['games', 'Most games'], ['suspicion', 'Most suspicious']];
async function peopleTable() {
  const rows = el('div'), pages = el('div', { class: 'pager' });
  let wait, asked = 0;
  const seek = el('input', { type: 'search', placeholder: 'Find a player', 'aria-label': 'Find a player', oninput() { clearTimeout(wait); wait = setTimeout(() => { people.q = seek.value.trim(); people.offset = 0; load().catch(report); }, 250); } });
  seek.value = people.q;
  const order = picker('Sort players', SORTS, people.sort, (v) => { people.sort = v; people.offset = 0; load().catch(report); });
  async function load() {
    const mine = ++asked, { total, players } = await api('/players?' + new URLSearchParams(people));
    if (mine !== asked) return;
    if (!players.length && people.offset) { people.offset = 0; return load(); }
    rows.replaceChildren(players.length ? el('table', { class: 'data who' }, el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'Player'), ...['Rating', 'Games', 'Won'].map((h, i) => el('th', { scope: 'col', class: i ? 'n extra' : 'n' }, h)),
      el('th', { scope: 'col', class: 'n extra spare' }, 'Casual'), el('th', { scope: 'col', class: 'n extra spare' }, 'Rapid'), el('th', { scope: 'col', class: 'n' }, 'Last game'), el('th', { scope: 'col', class: 'n mid' }, 'Joined'), el('th', { scope: 'col', class: 'extra' }, 'Notes'))),
    el('tbody', {}, players.map((p) => {
      const open = () => openPlayer(p.id).catch(report);
      return el('tr', { 'data-open': '', onclick: (ev) => { if (!ev.target.closest('button')) open(); } },
        el('th', { scope: 'row' }, el('button', { type: 'button', class: 'plain', onclick: open }, p.name), el('small', { class: 'narrow' }, `${plural(p.games, 'game')}, ${num(p.wins)} won${p.banned ? ' · banned' : ''}`)),
        el('td', { class: 'n' }, p.rated_games ? String(p.elo) : '–'), el('td', { class: 'n extra' }, num(p.games)), el('td', { class: 'n extra' }, p.games ? `${num(p.wins)}${p.games >= 20 ? ` (${share(p.wins, p.games)})` : ''}` : '–'),
        el('td', { class: 'n extra spare' }, num(p.casual)), el('td', { class: 'n extra spare' }, num(p.rapid)),
        el('td', { class: 'n' }, p.last ? ago(p.last) : 'never'), el('td', { class: 'n mid' }, day(Math.floor(p.created_at / 86400), { day: 'numeric', month: 'short', year: 'numeric' })),
        el('td', { class: 'extra' }, el('div', { class: 'chips' }, p.banned ? el('span', { class: 'chip bad' }, icon('ban'), 'Banned') : null, p.member ? el('span', { class: 'chip' }, p.member <= 100 ? 'Founder ' + p.member : 'Profile') : null,
          p.suspicion >= 40 ? el('span', { class: 'chip warn' }, icon('flag'), 'Suspicion ' + p.suspicion) : null)));
    }))) : nothing(people.q ? 'No player has that name.' : 'Nobody has joined yet.'));
    pager(pages, people.offset, 25, people.offset + players.length, total, (to) => { people.offset = to; return load(); });
  }
  await load();
  return el('div', {}, el('div', { class: 'filters' }, el('div', { class: 'seek' }, icon('search'), seek), order), rows, pages);
}
const picker = (name, options, value, change) => {
  const node = el('select', { 'aria-label': name, onchange: () => change(node.value) }, options.map(([v, text]) => el('option', { value: v }, text)));
  node.value = value;
  return node;
};
function pager(box, offset, size, end, total, go) {
  const turn = (to) => (ev) => { ev.currentTarget.disabled = true; go(to).catch(report); };
  const more = total == null ? end - offset > 0 && box.dataset.more === '1' : end < total;
  box.replaceChildren(...(!offset && !more ? [] : [el('p', {}, `${num(offset + 1)} to ${num(end)}${total == null ? '' : ' of ' + num(total)}`),
    el('button', { type: 'button', class: 'btn', disabled: !offset, onclick: turn(Math.max(0, offset - size)) }, icon('back'), 'Previous'), el('button', { type: 'button', class: 'btn', disabled: !more, onclick: turn(offset + size) }, 'Next', icon('go'))]));
}

// ----------------------------------------------------------------- games
async function gamesView(fresh) {
  const a = await numbers(fresh), { now } = a.totals, r = tally(a.levels), rated = sum(three(r)), names = Object.fromEntries(CONTRACTS.map((c) => [c.id, c.title]));
  const KINDS = [['rated', 'Rated', 'var(--rated)'], ['casual', 'Casual', 'var(--casual)'], ['rapid', 'Human rapid', 'var(--rapid)']];
  const kinds = KINDS.map(([, name, color]) => ({ name, color }));
  const mixed = columns({ name: `Games per ${each(a)} by kind`, height: 290, series: kinds, slots: slots(a).map((s, i) => ({ ...s, values: KINDS.map(([k]) => a.series[k][i]) })) });
  const ends = Object.entries(a.levels.reduce((out, x) => ({ ...out, [x.reason]: (out[x.reason] ?? 0) + x.games }), {})).sort((x, y) => y[1] - x[1]);
  const left = (a.levels.filter((x) => x.reason === 'abandon').reduce((n, x) => n + x.games, 0)) + a.dropped;
  const colour = (c) => three(tally(a.levels.filter((x) => x.color === c)));
  const bots = [...new Set(a.casual.map((c) => c.opponent))].map((name) => ({ name, values: three(tally(a.casual.filter((c) => c.opponent === name))) })).sort((x, y) => sum(y.values) - sum(x.values)).slice(0, 8);
  const finished = sum(a.rapid.map((x) => x.games)), wonBy = (w) => sum(a.rapid.filter((x) => (x.winner ?? '') === w).map((x) => x.games));
  const long = a.lengths.map((n, i) => ({ name: i === 6 ? '61+' : `${i * 10 + 1}–${i * 10 + 10}`, full: i === 6 ? '61 moves or more' : `${i * 10 + 1} to ${i * 10 + 10} moves`, values: [n] }));
  const usual = a.lengths.indexOf(Math.max(...a.lengths));
  const quiet = [[num(now.rated), 'rated'], [num(now.casual), 'casual'], [num(now.rapid), 'human rapid'], [num(left), 'started, never finished']];
  return [
    !rated ? hero(now.casual + now.rapid ? 'No rated games' : 'No games', within(a) + '.', now.casual + now.rapid ? 'Only casual and human rapid games were finished.' : 'They’ll show up here as soon as someone finishes one.', quiet)
      : hero('NAGS won', `${num(r.loss)} of ${num(rated)}.`, r.win ? ['Players won ', el('b', {}, num(r.win)), ' and drew ', el('b', {}, num(r.draw)), ` of the rated games ${within(a)}.`] : [el('b', {}, 'Nobody has beaten NAGS'), ` ${within(a)}. ${r.draw ? plural(r.draw, 'game') + ' ended in a draw.' : ''}`], quiet),
    grid(
      card(`Games per ${each(a)}`, null, mixed, { size: 'w12', key: kinds, rows: byDay(a, kinds.map((k) => k.name), (i) => KINDS.map(([k]) => num(a.series[k][i]))) }),
      card('Level by level', levelNote(levelRows(a)), levelTable(a), { size: 'w12', key: OUTCOMES }),
      card('How rated games end', ends[0] ? ['Usually by ', el('b', {}, (REASONS[ends[0][0]] ?? ends[0][0]).toLowerCase()), '.'] : null, ends.length ? shares(ranked(ends.map(([k, n]) => ({ name: REASONS[k] ?? k, value: n })), { total: rated })) : nothing('No rated games in this time.'), { size: 'w5' }),
      card('How long they last', sum(a.lengths) > 9 ? ['Most often ', el('b', {}, long[usual].full), '.'] : 'Full moves in a rated game.', sum(a.lengths) ? columns({ name: 'Rated games by length in moves', slots: long, series: [{ name: 'games', color: 'var(--lime)' }], height: 282, across: 'Moves' }) : nothing('No finished games to measure.'),
        { size: 'w7', rows: () => table(['Moves', 'Games'], long.map((l) => [l.full, num(l.values[0])])) }),
      card('Casual opponents', 'Only players with a profile. Guests’ casual games stay on their own device.', bots.length ? el('div', {}, splits(bots), el('div', { class: 'after' }, legend(OUTCOMES))) : nothing('No casual games in this time.'), { size: 'w7' }),
      card('Contracts', 'Profiles that have completed each one, ever.', a.contracts.length ? ranked(a.contracts.map((c) => ({ name: names[c.id] ?? c.id, value: c.players }))) : nothing('Nobody has completed a contract yet.'), { size: 'w5' }),
      card('White or Black', 'How players do with each colour in rated games.', rated ? el('div', {}, splits([{ name: 'White', values: colour('w') }, { name: 'Black', values: colour('b') }]), el('div', { class: 'after' }, legend(OUTCOMES))) : nothing('No rated games in this time.'), { size: 'w4' }),
      card('Human rapid', a.switches.ranked ? 'Ranked play is on.' : 'Ranked play is off, so ratings don’t change.', finished ? el('div', {}, splits([{ name: '', heard: 'Human rapid results', values: [wonBy('w'), wonBy(''), wonBy('b')] }], SIDES), el('div', { class: 'after' }, legend(SIDES)),
        el('p', { class: 'quiet after' }, `A game takes about ${lasted(sum(a.rapid.map((x) => x.secs)) / finished)} and ${num(fullMoves(sum(a.rapid.map((x) => x.plies)) / finished))} moves.`)) : nothing('No games between people in this time.'), { size: 'w4' }),
      card('Puzzles', a.puzzles.players ? [el('b', {}, share(a.puzzles.clean, a.puzzles.solved)), ' of them solved without help.'] : null, a.puzzles.players ? figuresOf([[num(a.puzzles.solved), 'solved in all'], [num(a.puzzles.players), 'people solving them'], [num(a.puzzles.solved / a.puzzles.players), 'each, on average']]) : nothing('No puzzles solved yet.'), { size: 'w4 fill' }),
    ),
  ];
}
const SIDES = [{ name: 'White won', color: 'var(--win)' }, { name: 'Drawn', color: 'var(--draw)' }, { name: 'Black won', color: 'var(--loss)', light: true }];

function levelTable(a) {
  if (!a.levels.length) return nothing('No rated games in this time.');
  const elo = { casual: 1400, club: 1800, expert: 2200, master: 2500 };
  return el('table', { class: 'data levels' }, el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'Level'), el('th', { scope: 'col' }, 'Results'), el('th', { scope: 'col', class: 'n' }, 'Player accuracy'), el('th', { scope: 'col', class: 'n extra' }, 'Usual length'), el('th', { scope: 'col', class: 'n extra' }, 'Usual time'))),
    el('tbody', {}, levelRows(a).map((row, i) => {
      const [key, name] = LEVELS[i], rows = a.levels.filter((x) => x.level === key), checked = sum(rows.map((x) => x.reviewed)), usual = a.typical.find((t) => t.level === key);
      return el('tr', {}, el('th', { scope: 'row' }, name, el('small', {}, 'plays at ' + elo[key])), el('td', {}, splits([{ ...row, name: '', heard: name }])),
        el('td', { class: 'n' }, checked ? (sum(rows.map((x) => x.accuracy ?? 0)) / checked).toFixed(1) + '%' : '–', checked ? el('small', {}, plural(checked, 'reviewed game')) : null),
        el('td', { class: 'n extra' }, usual ? plural(fullMoves(usual.plies), 'move') : '–'), el('td', { class: 'n extra' }, usual ? lasted(usual.secs) : '–'));
    })));
}

// -------------------------------------------------------------- visitors
const SOURCES = { direct: 'Typed or bookmarked', search: 'Search engines', social: 'Social media', referral: 'Links on other sites', other: 'Everything else' };
async function visitorsView(fresh) {
  const { visitors: v, today } = await numbers(fresh), seen = sum(v.sources.map((s) => s.visitors)), add = (k) => sum(v.sources.map((s) => s[k]));
  const bars = v.days.map((d) => ({ name: d.day === today ? 'Today' : day(d.day), full: day(d.day, { weekday: 'long', day: 'numeric', month: 'long' }), partial: d.day === today, values: [d.visitors],
    note: [`${plural(d.plays, 'game')} started, ${num(d.finishes)} finished`, d.day === today ? 'So far' : null].filter(Boolean).join('. ') }));
  const week = v.returns[6], rate = (r) => (r.visitors ? (100 * r.back) / r.visitors : null);
  const steps = [['play', 'Started a game'], ['finish', 'Finished a game'], ['puzzle', 'Solved a puzzle'], ['share', 'Shared something'], ['signup', 'Saved a profile']].map(([k, name]) => ({ name, value: add(k), of: seen }));
  return [
    hero(seen ? plural(seen, 'browser') : 'No visits', seen ? 'in 30 days.' : 'recorded yet.', 'Only browsers that agreed to analytics are counted, so real traffic is higher. Visits are kept for 30 days and then deleted.',
      seen ? [[num(v.days.at(-1).visitors), 'so far today'], [num(v.days.at(-2).visitors), 'yesterday'], [num(add('play')), 'started a game'], [num(add('signup')), 'saved a profile']] : null),
    grid(
      card('Browsers per day', seen ? ['Busiest day: ', el('b', {}, bars.reduce((x, y) => (y.values[0] >= x.values[0] ? y : x)).full), `, with ${plural(Math.max(...v.days.map((d) => d.visitors)), 'browser')}.`] : null, columns({ name: 'Browsers per day', slots: bars, series: [{ name: 'browsers', color: 'var(--lime)' }], height: 280 }),
        { size: 'w12', rows: () => table(['Day (UTC)', 'Browsers', 'Games started', 'Games finished'], [...v.days].reverse().map((d) => [day(d.day, { weekday: 'short', day: 'numeric', month: 'short' }), num(d.visitors), num(d.plays), num(d.finishes)])) }),
      card('What visitors do', seen ? [el('b', {}, share(add('play'), seen)), ' of browsers start a game.'] : null, seen ? shares(ranked(steps)) : nothing('No visits to follow yet.'), { size: 'w5 fill' }),
      card('Do they come back?', week.visitors ? [el('b', {}, `${num(week.back)} of ${num(week.visitors)}`), ' came back exactly a week after their first visit.'] : 'Share of browsers seen again, by days since their first visit.',
        v.returns[0].visitors ? lines({ name: 'Browsers that came back, by days since the first visit', height: 270, across: 'Days since the first visit', format: (n) => Math.round(n) + '%', slots: v.returns.map((r) => ({ name: String(r.day), full: `${plural(r.day, 'day')} after the first visit`, note: `${num(r.back)} of ${num(r.visitors)} browsers` })), series: [{ name: 'came back', color: 'var(--lime)', values: v.returns.map(rate), area: true }] }) : nothing('Nobody’s first visit is old enough to measure yet.'),
        { size: 'w7', rows: () => table(['Days after the first visit', 'Came back', 'Of'], v.returns.map((r) => [num(r.day), num(r.back), num(r.visitors)])) }),
      card('Where they come from', 'Each browser counts once, for the first place it came from.', v.sources.length ? el('table', { class: 'data' }, el('thead', {}, el('tr', {}, ['Source', 'Browsers', 'Played', 'Finished', 'Solved a puzzle', 'Saved a profile'].map((h, i) => el('th', { scope: 'col', class: i ? (i > 3 ? 'n extra' : 'n') : null }, h)))),
        el('tbody', {}, v.sources.map((s) => el('tr', {}, el('th', { scope: 'row' }, SOURCES[s.source] ?? s.source), [s.visitors, s.play, s.finish, s.puzzle, s.signup].map((n, i) => el('td', { class: i > 2 ? 'n extra' : 'n' }, num(n), i && s.visitors >= 20 ? el('small', {}, share(n, s.visitors)) : null)))))) : nothing('No visits recorded yet.'), { size: 'w12' }),
    ),
  ];
}

// ------------------------------------------------------------- fair play
const cases = { status: 'flagged', level: '', player: '', sort: 'recent', offset: 0, chosen: false };
const STATUS = [['flagged', 'Waiting for review'], ['unreviewed', 'Not reviewed'], ['wins', 'Player wins'], ['cheat', 'Ruled cheating'], ['clean', 'Ruled clean'], ['all', 'All rated games']];
async function fairView(fresh) {
  const [a, { reports }, list] = await Promise.all([older ? null : numbers(fresh), api('/rapid'), caseTable()]);
  const waiting = list.stats.to_review ?? 0, open = reports.length;
  counted(list.stats, reports);
  const parts = [waiting && plural(waiting, 'game'), open && plural(open, 'report')].filter(Boolean), { stats } = list;
  const record = [waiting && live?.oldest ? [ago(live.oldest).replace(' ago', ''), 'longest wait'] : [num(a ? sum(a.fair.scores) : stats.wins + stats.draws), 'wins and draws checked'], [num(stats.cheats), 'ruled cheating'], [num(stats.cleared), 'ruled clean'], [num(stats.banned), 'banned players']];
  return [
    parts.length ? hero(parts.join(', '), 'to review.', 'These are automatic hints, not proof. Replay the game, look at the timing, then decide.', record)
      : hero('All clear.', 'Nothing to review.', 'Games that look unusual and reports from players will wait here for your decision.', record),
    grid(
      open ? card('Reports from human rapid', 'A report never changes a result by itself.', el('div', {}, reports.map(reportRow)), { size: 'w12' }) : null,
      el('section', { class: 'card w12', id: 'cases' }, el('div', { class: 'head' }, el('div', {}, el('h3', {}, 'Rated games'), list.said)), list.node),
      a ? card('What the checks found', `Unusual signs in rated games ${within(a)}.`, a.fair.flags.length ? ranked(a.fair.flags.map((f) => ({ name: flagName(f.flag), value: f.games, color: 'var(--amber)', note: [f.cheat && `${num(f.cheat)} ruled cheating`, f.clean && `${num(f.clean)} ruled clean`].filter(Boolean).join(', ') || null }))) : nothing('No game set off a check in this time.'), { size: 'w6 checksfound' }) : null,
      a ? card('How suspicious games look', 'Players’ wins and draws only. Games at 40 or more wait for review.', sum(a.fair.scores) ? columns({ name: 'Wins and draws by suspicion score', height: 290, across: 'Suspicion score', series: [{ name: 'games', color: 'var(--lime)' }],
        slots: a.fair.scores.map((n, i) => ({ name: `${i * 20}–${i === 4 ? 100 : i * 20 + 19}`, full: `Suspicion ${i * 20} to ${i === 4 ? 100 : i * 20 + 19}`, values: [n], color: i > 2 ? 'var(--red)' : i === 2 ? 'var(--amber)' : 'var(--ghost)' })), marks: [{ at: 2, name: 'Review from 40' }] }) : nothing('No wins or draws to check in this time.'),
      { size: 'w6', rows: () => table(['Suspicion', 'Games'], a.fair.scores.map((n, i) => [`${i * 20} to ${i === 4 ? 100 : i * 20 + 19}`, num(n)])) }) : null,
    ),
  ];
}

function reportRow(r) {
  const by = r.name === r.white ? r.black : r.white, target = { id: r.target, name: r.name }, decision = { match: r.match, reporter: r.reporter };
  const settle = (voidGame) => async (ev) => {
    const button = ev.currentTarget;
    const ok = !voidGame || await confirmed('Void this result?', r.rated ? 'Both players’ rating changes from this game are reversed. This can’t be undone.' : 'The game is marked as void. This can’t be undone.', 'Void result', true);
    if (ok) await act(button, '/rapid', { ...decision, voidGame });
  };
  const state = r.finished ? `${r.voided ? 'Voided' : r.reason}, ${when(r.finished)}` : r.live === 0 ? 'The board was lost, so there’s no result.' : 'Still being played. Decide once it has ended.';
  return el('article', { class: 'report' }, el('div', {}, el('h4', {}, `${by} reported ${r.name}`), el('p', {}, el('span', { class: 'chip warn' }, icon('flag'), r.category), el('span', {}, `${r.rated ? 'Ranked' : 'Unranked'} game, reported ${ago(r.created)}`), el('span', {}, state))),
    el('div', { class: 'acts' },
      r.finished && r.moves ? el('button', { type: 'button', class: 'btn', onclick: () => openMatch(r).catch(report) }, 'Replay') : null,
      r.finished || r.live === 0 ? el('button', { type: 'button', class: 'btn', onclick: settle(false) }, icon('check'), 'Close report') : null,
      r.finished && !r.voided ? el('button', { type: 'button', class: 'btn', onclick: settle(true) }, 'Void result') : null,
      el('button', { type: 'button', class: r.banned ? 'btn' : 'btn bad', onclick: (ev) => setBan(ev.currentTarget, target, !r.banned) }, r.banned ? 'Unban ' + r.name : 'Ban ' + r.name)));
}

async function caseTable() {
  const rows = el('div'), pages = el('div', { class: 'pager' }), out = { node: null, stats: null, said: el('p') };
  let wait, asked = 0;
  const again = () => { cases.offset = 0; cases.chosen = true; load().catch(report); };
  const seek = el('input', { type: 'search', placeholder: 'Find a player', 'aria-label': 'Find games by player', oninput() { clearTimeout(wait); wait = setTimeout(() => { cases.player = seek.value.trim(); again(); }, 250); } });
  seek.value = cases.player;
  async function load() {
    const mine = ++asked, query = new URLSearchParams({ status: cases.status, sort: cases.sort, limit: 25, offset: cases.offset });
    if (cases.level) query.set('level', cases.level);
    if (cases.player) query.set('player', cases.player);
    const { games, more } = await api('/games?' + query);
    if (mine !== asked) return;
    if (!games.length && cases.offset) { cases.offset = 0; return load(); }
    rows.replaceChildren(games.length ? gameTable(games, { who: true, why: true, ...(cases.status === 'flagged' ? { status: false } : {}) }) : nothing(cases.status === 'flagged' && !cases.level && !cases.player ? 'Nothing is waiting for review. Choose another list to look through past games.' : cases.status === 'all' && !cases.level && !cases.player ? 'No finished rated games yet.' : 'No games match.'));
    pages.dataset.more = more ? '1' : '';
    out.said.textContent = (cases.chosen || out.stats.to_review ? '' : 'Nothing is waiting, so this is every rated game. ') + 'Open a game to replay it and decide.';
    pager(pages, cases.offset, 25, cases.offset + games.length, null, (to) => { cases.offset = to; return load(); });
  }
  // Until a list is chosen, show what is waiting, or every game when nothing is.
  out.stats = await api('/stats');
  if (!cases.chosen) cases.status = out.stats.to_review ? 'flagged' : 'all';
  await load();
  out.node = el('div', {}, el('div', { class: 'filters' }, picker('Which games', STATUS, cases.status, (v) => { cases.status = v; again(); }), picker('Level', [['', 'Every level'], ...LEVELS], cases.level, (v) => { cases.level = v; again(); }),
    picker('Sort games', [['recent', 'Newest first'], ['suspicion', 'Most suspicious']], cases.sort, (v) => { cases.sort = v; again(); }), el('div', { class: 'seek' }, icon('search'), seek)), rows, pages);
  return out;
}

// ------------------------------------------------------------------- log
function logEntry({ action, detail, name }) {
  const review = /^([0-9a-f]{24}) -> (\w+)$/.exec(detail ?? ''), check = /^([0-9a-f]{24}) suspicion (\d+)$/.exec(detail ?? '');
  const game = (id) => el('button', { type: 'button', class: 'plain', onclick: () => openGame(id).catch(report) }, name ? `a game by ${name}` : 'a game'), player = () => el('button', { type: 'button', class: 'plain', onclick: () => openPlayer(detail).catch(report) }, name ?? 'player ' + detail);
  if (action === 'review' && review) return { cheat: ['stop', 'ban', ['Ruled ', game(review[1]), ' as cheating']], clean: ['fine', 'check', ['Ruled ', game(review[1]), ' as clean']] }[review[2]] ?? ['', 'same', ['Cleared the decision on ', game(review[1])]];
  if (action === 'analysis' && check) return ['', 'chart', ['Engine check saved for ', game(check[1]), `, suspicion ${check[2]}`]];
  if (action === 'ban') return ['stop', 'ban', ['Banned ', player()]];
  if (action === 'unban') return ['fine', 'check', ['Unbanned ', player()]];
  if (action === 'void rapid') return ['stop', 'close', ['Voided a human rapid result']];
  if (action === 'close rapid report') return ['fine', 'check', ['Closed a human rapid report']];
  if (action === 'failed sign-in') return ['alarm', 'ban', ['Someone tried to sign in with a wrong token']];
  return ['', 'log', [action, detail ? ': ' + detail : '']];
}
async function logView() {
  const { log } = await api('/log'), failed = log.filter((r) => r.action === 'failed sign-in' && r.at > Date.now() / 1000 - 86400).length;
  const groups = new Map(), key = (t) => new Date(t * 1000).toDateString(), today = key(Date.now() / 1000), before = key(Date.now() / 1000 - 86400);
  for (const row of log) groups.set(key(row.at), [...(groups.get(key(row.at)) ?? []), row]);
  return [
    log.length ? hero(failed ? plural(failed, 'failed sign-in') : 'Every decision,', failed ? 'since yesterday.' : 'on the record.', `${log.length === 100 ? 'The latest 100 decisions' : 'Every decision'} made in this panel, and every attempt to sign in with a wrong token. Five wrong tokens lock that network out for 15 minutes.`)
      : hero('Nothing yet.', 'The log is empty.', 'Reviews, bans and failed sign-ins will be listed here.'),
    log.length ? el('div', { class: 'grid' }, el('div', { class: 'card w12' }, [...groups].map(([name, rows]) => el('section', { class: 'day' }, el('h3', {}, name === today ? 'Today' : name === before ? 'Yesterday' : new Date(rows[0].at * 1000).toLocaleDateString('en-GB', { weekday: 'long', day: 'numeric', month: 'long' })),
      el('ul', {}, rows.map((r) => {
        const [tone, picture, text] = logEntry(r);
        return el('li', { class: tone }, el('time', {}, new Date(r.at * 1000).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })), icon(picture), el('span', {}, text), r.ip_hash ? el('span', { title: 'A scrambled network address, so repeats can be spotted' }, 'network ' + r.ip_hash) : null);
      })))))) : null,
  ];
}

// ---------------------------------------- a Worker older than this page
function counted(stats, reports) {
  if (!older) return;
  live = { to_review: stats.to_review ?? 0, reports: reports.length };
  paintLive();
}
async function basics(name) {
  const [s, latest, { reports }] = await Promise.all([api('/stats'), name === 'overview' ? api('/games?status=all&limit=8') : { games: [] }, api('/rapid')]);
  counted(s, reports);
  return [
    hero(plural(s.games ?? 0, 'rated game'), `from ${plural(s.players, 'player')}.`, [s.wins ? `Players have won ${num(s.wins)} and drawn ${num(s.draws)}.` : 'NAGS is unbeaten so far.', s.to_review ? [' ', el('a', { href: '#fair' }, plural(s.to_review, 'game')), s.to_review === 1 ? ' is' : ' are', ' waiting for your decision.'] : ''],
      [[num(s.wins), 'player wins'], [num(s.draws), 'draws'], [num(s.to_review), 'to review'], [num(s.banned), 'banned players']]),
    latest.games.length ? grid(card('Latest rated games', 'Open one to replay it.', gameTable(latest.games, { who: true }), { size: 'w12' })) : null,
  ];
}

// --------------------------------------------------------------- the page
const VIEWS = { overview: ['Overview', overview], players: ['Players', playersView], games: ['Games', gamesView], visitors: ['Visitors', visitorsView, 'fixed'], fair: ['Fair play', fairView], log: ['Log', logView, 'fixed'] };
let shown = null;

async function draw(fresh = false) {
  if (!token) return;
  const mine = ++ticket, name = Object.hasOwn(VIEWS, location.hash.slice(1)) ? location.hash.slice(1) : 'overview', [title, make, fixed] = VIEWS[name];
  $('where').textContent = title;
  for (const link of $('nav').children) link.hash === '#' + name ? link.setAttribute('aria-current', 'page') : link.removeAttribute('aria-current');
  $('range').toggleAttribute('data-off', !!fixed || older);
  $('range').disabled = !!fixed || older;
  for (const input of $('range').querySelectorAll('input')) input.checked = input.value === days;
  paintLive();
  document.body.classList.add('busy');
  view.classList.add('stale');
  try {
    let nodes;
    try { nodes = await (older && !['fair', 'log'].includes(name) ? basics(name) : make(fresh)); } catch (err) {
      if (err.status !== 404 || older || name === 'log') throw err;
      older = true; // no /analytics: fall back to what every version has
      return draw();
    }
    if (mine !== ticket) return;
    view.replaceChildren(...nodes.filter(Boolean));
    if (shown !== name) scrollTo(0, 0);
    shown = name;
    $('updated').textContent = 'Updated ' + new Date(fixed === undefined && cache.has(days) && !older ? cache.get(days).read : Date.now()).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' });
    notice(older ? 'The charts need the newest server version, which isn’t deployed yet. Until then you can still review games, handle reports and read the log.' : null);
  } catch (err) {
    if (mine === ticket && err.message !== 'signed out') notice(err.message, () => draw(true));
  } finally {
    if (mine === ticket) { document.body.classList.remove('busy'); view.classList.remove('stale'); }
  }
}
function notice(text, retry) {
  $('notice').hidden = !text;
  $('notice').replaceChildren(...(text ? [icon('flag'), el('p', {}, text), ...(retry ? [el('button', { type: 'button', class: 'btn', onclick: retry }, 'Try again')] : [])] : []));
}

connect({ api, changed: () => { cache = new Map(); poll(); draw(); } });
addEventListener('admin-error', (ev) => notice(ev.detail, () => draw(true)));
addEventListener('hashchange', () => draw());
// The address names the view, so this link moves the focus and leaves the address alone.
document.querySelector('.skip-link').addEventListener('click', (ev) => { ev.preventDefault(); view.focus(); });
$('range').addEventListener('change', (ev) => { days = ev.target.value; sessionStorage.setItem(RANGE, days); draw(); });
$('refreshBtn').onclick = () => { poll(); draw(true); };

if (token) start(); else $('signin').hidden = false;
