// The review sheet of the admin panel: one game or one player, with the evidence
// in plain words and the decisions next to it. Also the wording the panel shares.
import { el, icon, num, sum, columns, lines, splits, legend } from './admin-charts.js';

export const LEVELS = [['casual', 'Casual'], ['club', 'Club'], ['expert', 'Expert'], ['master', 'Master']];
export const levelName = Object.fromEntries(LEVELS);
export const REASONS = { checkmate: 'Checkmate', resign: 'Resignation', abandon: 'Left unfinished', stalemate: 'Stalemate',
  repetition: 'Threefold repetition', fifty: 'Fifty-move rule', material: 'Not enough material' };
export const RESULTS = { win: 'Won', draw: 'Drew', loss: 'Lost' };
const BEAT = { win: 'beat', draw: 'drew with', loss: 'lost to' };

// What each automatic check means. Anything the server adds later falls back to its own label.
const FLAGS = {
  no_timing: ['No move times sent', 'The browser sent no time for each move. A changed copy of the site often leaves them out.'],
  engine_too_fast: ['NAGS moved too fast', 'Many of NAGS’s replies took under half the time this level thinks for. The engine may have been weakened.'],
  clock_mismatch: ['The clock doesn’t add up', 'The move times don’t match how long the game really took.'],
  robotic_timing: ['Robotic move timing', 'The player took almost the same time on every move. People speed up and slow down.'],
  focus_loss: ['Kept leaving the tab', 'The player often switched to something else on their own turn.'],
  short_strong_win: ['Quick win against a strong level', 'Expert or Master beaten in under 25 moves.'],
  hot_streak: ['Winning streak at the top levels', 'Already had three or more Expert or Master wins in the last 24 hours.'],
};
let api, changed, info = {};
export function connect(options) { ({ api, changed } = options); }
export const setFlags = (flags) => { info = flags ?? {}; };
export const flagName = (id) => FLAGS[id]?.[0] ?? info[id]?.label ?? id;

// ---------------------------------------------------------------- wording
const local = (t, options) => new Date(t * 1000).toLocaleString('en-GB', options);
export const when = (t) => (t ? local(t, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }) : 'unknown');
export function ago(t, time = Date.now() / 1000) {
  const s = Math.max(0, time - t);
  if (s < 90) return 'just now';
  if (s < 3570) return Math.round(s / 60) + ' min ago';
  if (s < 86400) { const h = Math.round(s / 3600); return h + (h === 1 ? ' hour ago' : ' hours ago'); }
  if (s < 7 * 86400) { const d = Math.round(s / 86400); return d === 1 ? 'yesterday' : d + ' days ago'; }
  return local(t, { day: 'numeric', month: 'short', ...(s > 300 * 86400 ? { year: 'numeric' } : {}) });
}
export const lasted = (s) => (s < 60 ? Math.round(s) + ' s' : s < 3600 ? Math.round(s / 60) + ' min' : (s / 3600).toFixed(1) + ' h');
export const fullMoves = (plies) => Math.ceil((plies ?? 0) / 2);
export const plural = (n, one, many = one + 's') => num(n) + ' ' + (n === 1 ? one : many);
// Facts in a row, each kept in one piece when the row wraps.
const dotted = (...facts) => facts.filter(Boolean).flatMap((fact, i) => [i ? ' · ' : '', el('span', { class: 'fact' }, fact)]);
export const result = (kind, text = RESULTS[kind]) => el('span', { class: 'result' }, el('i', { class: kind }), text);
export const suspicion = (n) => el('span', { class: 'meter' }, num(n), el('i', { vars: { '--v': n + '%', '--c': n >= 60 ? 'var(--red)' : n >= 40 ? 'var(--amber)' : 'var(--ghost)' } }));
export function verdict(g) {
  if (g.verdict === 'cheat') return el('span', { class: 'chip bad' }, icon('ban'), 'Cheating');
  if (g.verdict === 'clean') return el('span', { class: 'chip good' }, icon('check'), 'Clean');
  return g.suspicion >= 40 ? el('span', { class: 'chip warn' }, icon('flag'), 'To review') : null;
}

// --------------------------------------------------------------- dialogs
const sheet = document.getElementById('sheet'), ask = document.getElementById('ask');
let stop = () => {}, visit = 0;
sheet.addEventListener('close', () => {
  visit++;
  stop();
  sheet.replaceChildren();
  // A decision redraws the page behind, and takes the button that opened the sheet with it.
  if (document.activeElement === document.body) document.getElementById('view').focus({ preventScroll: true });
});
sheet.addEventListener('click', (ev) => { if (ev.target === sheet) sheet.close(); });
export const closeSheets = () => { ask.close(); sheet.close(); };

function show(title, sub, ...body) {
  stop();
  stop = () => {};
  sheet.replaceChildren(el('header', { class: 'sheet-top' }, el('div', {}, el('h2', { id: 'sheetTitle', tabindex: -1 }, title), el('p', {}, sub)),
    el('button', { type: 'button', class: 'iconbtn', 'aria-label': 'Close', onclick: () => sheet.close() }, icon('close'))), ...body);
  if (!sheet.open) sheet.showModal();
  sheet.scrollTop = 0;
  sheet.querySelector('h2').focus();
}
async function load(path, draw) {
  const mine = ++visit;
  const data = await api(path);
  if (mine === visit) return draw(data);
}

// A failure is shown where the reader is looking: in the open sheet, or on the page.
export function report(err) {
  if (err.message === 'signed out') return;
  if (!sheet.open) return void dispatchEvent(new CustomEvent('admin-error', { detail: err.message }));
  sheet.querySelector('.sheet-top .wrong')?.remove();
  sheet.querySelector('.sheet-top > div').append(el('p', { class: 'wrong', role: 'alert' }, err.message));
}

// A decision that is hard to miss and hard to make by accident.
export function confirmed(title, text, action, bad = false) {
  return new Promise((resolve) => {
    let answer = false;
    ask.replaceChildren(el('h2', { id: 'askTitle' }, title), el('p', {}, text), el('div', { class: 'acts' },
      el('button', { type: 'button', class: 'btn', onclick: () => ask.close() }, 'Cancel'),
      el('button', { type: 'button', class: bad ? 'btn bad' : 'go', onclick: () => { answer = true; ask.close(); } }, action)));
    ask.addEventListener('close', () => resolve(answer), { once: true });
    ask.showModal();
  });
}
// Runs one change and has the page behind reload its numbers, which replaces the
// buttons. After a failure they work again, with the reason beside them.
export async function act(button, path, data) {
  const box = button.closest('.choice') ?? button.closest('.acts');
  if (box.nextElementSibling?.matches('.wrong')) box.nextElementSibling.remove();
  const others = [...box.querySelectorAll('button')];
  others.forEach((b) => { b.disabled = true; });
  try {
    await api(path, data);
    changed();
    return true;
  } catch (err) {
    others.forEach((b) => { b.disabled = false; });
    box.after(el('p', { class: 'wrong', role: 'alert' }, 'That didn’t work: ' + err.message));
    return false;
  }
}
export async function setBan(button, player, banned) {
  const ok = banned
    ? await confirmed(`Ban ${player.name}?`, 'They can’t play rated games and disappear from the leaderboard. You can undo this at any time.', 'Ban player', true)
    : await confirmed(`Unban ${player.name}?`, 'They can play rated games again and return to the leaderboard.', 'Unban player');
  return ok && act(button, `/players/${player.id}/ban`, { banned });
}

// ---------------------------------------------------------------- replay
// The board, the moves and the thinking times, all pointing at the same move.
async function replay(moves, times, { side = 'w', names }) {
  const [{ createBoard }, { Chess }] = await Promise.all([import('./board-view.js'), import('./vendor/chess-1.0.0/chess.js')]);
  const chess = new Chess(), fens = [chess.fen()], spoken = [];
  for (const m of moves) {
    spoken.push(chess.move({ from: m.slice(0, 2), to: m.slice(2, 4), promotion: m[4] }).san);
    fens.push(chess.fen());
  }
  const frame = el('div', { class: 'replay' }), count = el('p', { 'aria-live': 'polite' });
  const view = createBoard(frame, { Chess, orientation: side, movable: null, label: 'Position after the selected move' });
  let at = moves.length, timer = 0;
  const pace = (i) => (times?.[i] == null ? null : (times[i] / 1000).toFixed(1) + ' s');
  const cells = spoken.map((san, i) => el('button', { type: 'button', onclick: () => { pause(); go(i + 1); } }, san, pace(i) ? el('small', {}, pace(i)) : null));
  const list = el('div', { class: 'moves', role: 'group', 'aria-label': 'Moves' },
    cells.map((cell, i) => (i % 2 ? cell : [el('span', {}, i / 2 + 1 + '.'), cell])));
  const chart = times && moves.length ? columns({
    name: 'Seconds spent on each move', height: 190, least: 2, format: (v) => (v < 10 ? (+v).toFixed(1) : num(v)) + ' s', axis: (v) => num(v) + ' s',
    series: [{ name: names[0], color: 'var(--win)' }, { name: names[1], color: 'var(--draw)' }],
    slots: moves.map((m, i) => ({ name: i % 2 ? '' : String(i / 2 + 1), full: `${Math.floor(i / 2) + 1}${i % 2 ? '…' : '.'} ${spoken[i]}`, sparse: true,
      values: (i % 2 === 0) === (side === 'w') ? [times[i] / 1000, 0] : [0, times[i] / 1000] })),
    pick: (i) => { pause(); go(i + 1); },
  }) : null;

  const follow = () => { const cell = cells[at - 1]; list.scrollTop = cell ? cell.offsetTop - list.offsetTop - list.clientHeight / 2 : 0; };
  function go(to) {
    const next = Math.max(0, Math.min(moves.length, to));
    // One step forward glides the piece; anything else sets the position.
    if (next === at + 1) view.playMove(moves[at]);
    else view.setPosition(fens[next], next ? moves[next - 1] : null);
    at = next;
    cells.forEach((cell, i) => (i === at - 1 ? cell.setAttribute('aria-current', 'step') : cell.removeAttribute('aria-current')));
    follow();
    count.textContent = at ? `Move ${Math.ceil(at / 2)} of ${fullMoves(moves.length)}` : 'Start';
    chart?.current(at ? at - 1 : null);
    back.disabled = first.disabled = !at;
    on.disabled = last.disabled = at === moves.length;
  }
  const step = (name, label, fn) => el('button', { type: 'button', class: 'iconbtn', 'aria-label': label, onclick: fn }, icon(name));
  const pause = () => { clearInterval(timer); timer = 0; play.replaceChildren(icon('play')); play.setAttribute('aria-label', 'Play the game'); };
  const first = step('start', 'First position', () => { pause(); go(0); }), back = step('back', 'Back one move', () => { pause(); go(at - 1); });
  const on = step('go', 'Forward one move', () => { pause(); go(at + 1); }), last = step('end', 'Final position', () => { pause(); go(moves.length); });
  const play = step('play', 'Play the game', () => {
    if (timer) return pause();
    if (at === moves.length) go(0);
    play.replaceChildren(icon('pause'));
    play.setAttribute('aria-label', 'Pause');
    timer = setInterval(() => { go(at + 1); if (at === moves.length) pause(); }, 750);
  });
  at = -2;
  go(moves.length);
  return { chart, follow, destroy: () => { pause(); view.destroy(); }, node: el('div', {}, frame, el('div', { class: 'steps' }, first, back, play, on, last, count), list) };
}
const timing = (chart, names) => chart && el('section', {}, el('h3', {}, 'Time on each move'), chart,
  el('div', { class: 'after' }, legend([{ name: names[0], color: 'var(--win)' }, { name: names[1], color: 'var(--draw)' }])));
const facts = (rows) => el('dl', { class: 'checks' }, rows.filter(Boolean).map(([k, v]) => el('div', {}, el('dt', {}, k), el('dd', {}, v))));
const lostBoard = (err) => ({ chart: null, follow() {}, destroy() {}, node: el('p', { class: 'none' }, 'The board couldn’t be shown: ' + err.message) });

// ------------------------------------------------------------ one game
// tools/anticheat.py replays a game with the engine and stores what it found.
function engineCheck(a) {
  if (!a) return el('p', { class: 'quiet' }, 'Not checked with the engine yet. Run tools/anticheat.py to compare the moves with what NAGS and a strong engine would play.');
  const rate = (v) => (v == null ? 'not measured' : Math.round(v * 100) + '%'), odd = a.engine_moves_implausible;
  const known = 'engine_moves_checked' in a;
  return [a.reasons?.length ? el('p', { class: 'after' }, a.reasons.map((r) => r[0].toUpperCase() + r.slice(1)).join('. ') + '.') : null,
    known ? facts([
      ['Player’s moves that match a strong engine', a.player_top1_rate == null ? 'not measured' : `${rate(a.player_top1_rate)} of ${num(a.player_moves_scored)}`],
      ['Average loss per move by the player', a.player_acpl == null ? 'not measured' : (a.player_acpl / 100).toFixed(2) + ' pawns'],
      ['Moves NAGS wouldn’t have played itself', `${num(odd)} of ${num(a.engine_moves_checked)}`],
      a.worst_engine_moves?.length && ['Strangest engine move', a.worst_engine_moves.slice(0, 2).map((w) => `${w.move} (move ${fullMoves(w.ply)}, ${(w.loss_cp / 100).toFixed(1)} pawns)`).join(', ')],
    ]) : el('p', { class: 'quiet' }, 'A check was saved in a format this page doesn’t know.')];
}

export const openGame = (id) => load('/games/' + id, async (g) => {
  const moves = g.moves ? g.moves.split(' ') : [], me = g.name, names = [me, 'NAGS'];
  const mine = ++visit;
  const board = moves.length ? await replay(moves, g.times, { side: g.color, names }).catch(lostBoard) : null;
  if (mine !== visit) return board?.destroy();

  const note = el('textarea', { 'aria-label': 'Note', placeholder: 'Note to yourself (optional)', maxlength: 1000, rows: 1 });
  note.value = g.review_note ?? '';
  const rule = (value) => async (ev) => { if (await act(ev.currentTarget, `/games/${id}/review`, { verdict: value, note: note.value })) openGame(id).catch(report); };
  const player = { id: g.player_id, name: me };
  const total = g.flags.reduce((n, f) => n + (info[f]?.weight ?? 0), 0);

  show(`${me} ${BEAT[g.result]} NAGS at ${levelName[g.level] ?? g.level}`,
    dotted(REASONS[g.reason] ?? g.reason, g.plies && plural(fullMoves(g.plies), 'move'), 'played ' + (g.color === 'w' ? 'White' : 'Black'), when(g.finished_at),
      el('button', { type: 'button', class: 'plain', onclick: () => openPlayer(g.player_id).catch(report) }, 'See all their games')),
    el('div', { class: moves.length ? 'sheet-body' : 'sheet-body one' },
      board?.node,
      el('div', {},
        el('section', {}, el('div', { class: 'verdict' }, el('strong', {}, num(g.suspicion)),
          el('div', {}, el('b', {}, g.suspicion >= 60 ? 'Very suspicious' : g.suspicion >= 40 ? 'Worth a look' : g.suspicion ? 'Slightly unusual' : 'Nothing unusual'),
            el('p', {}, 'Suspicion out of 100. Games at 40 or more wait for review.'))),
        g.flags.length ? el('ul', { class: 'why' }, g.flags.map((f) => el('li', {}, icon('flag'), el('div', {}, el('b', {}, flagName(f)),
          el('p', {}, FLAGS[f]?.[1] ?? '', f === 'focus_loss' && g.blurs ? ` Counted ${plural(g.blurs, 'time')} in this game.` : '')), info[f] ? el('span', {}, '+' + info[f].weight) : null)))
          : el('p', { class: 'quiet' }, g.result === 'loss' ? 'Only wins and draws are checked.' : 'No automatic check was triggered.'),
        g.suspicion > total && g.flags.length + (g.analysis ? 1 : 0) ? el('p', { class: 'quiet after' }, 'The engine check raised this score.') : null),
        timing(board?.chart, names),
        el('section', {}, el('h3', {}, 'Engine check'), engineCheck(g.analysis)),
        el('section', {}, el('h3', {}, 'Details'), facts([
          ['Game lasted', lasted(g.finished_at - g.started_at)],
          ['Tab left on own turn', g.blurs == null ? 'not reported' : plural(g.blurs, 'time')],
          g.accuracy != null && ['Accuracy in the game review', g.accuracy.toFixed(1) + '%'],
          g.elo_delta != null && ['Rating change', (g.elo_delta > 0 ? '+' : '') + Number(g.elo_delta).toFixed(1)]])),
        moves.length ? null : el('p', { class: 'quiet after' }, 'The moves weren’t recorded. Older games and games left unfinished have none.'))
    ),
    el('footer', { class: 'decide' },
      el('p', {}, el('b', {}, g.verdict ? `You ruled this ${g.verdict === 'cheat' ? 'cheating' : 'clean'} on ${when(g.reviewed_at)}.` : 'Your decision.'), ' Cheating takes the game off the leaderboard. You can change your mind later.'),
      el('div', { class: 'choice' }, note, el('div', { class: 'acts' },
        el('button', { type: 'button', class: 'go', onclick: rule('clean') }, icon('check'), 'Clean'),
        el('button', { type: 'button', class: 'btn bad', onclick: rule('cheat') }, icon('ban'), 'Cheating'),
        g.verdict ? el('button', { type: 'button', class: 'btn', onclick: rule(null) }, 'Clear') : null,
        el('button', { type: 'button', class: g.banned ? 'btn' : 'btn bad', onclick: async (ev) => { if (await setBan(ev.currentTarget, player, !g.banned)) openGame(id).catch(report); } }, g.banned ? 'Unban player' : 'Ban player')))));
  if (board) { stop = board.destroy; board.follow(); }
});

// ---------------------------------------------------------- one player
export const openPlayer = (id) => load('/players/' + id, (p) => {
  const rated = p.games.length, wins = p.games.filter((g) => g.result === 'win').length;
  // Walk back from today's rating through each game's change.
  let elo = p.elo;
  const steps = [];
  for (const g of p.games) {
    if (g.elo_delta == null || elo == null) break;
    steps.unshift({ g, elo });
    elo -= g.elo_delta;
  }
  const values = steps.length ? [elo, ...steps.map((s) => s.elo)] : [];
  const low = Math.floor((Math.min(...values) - 20) / 100) * 100;
  show([p.name, p.banned ? ' (banned)' : ''].join(''), dotted(`Joined ${when(p.created_at)}`, p.member && `profile number ${num(p.member)}`),
    el('div', { class: 'sheet-body one' },
      el('div', {},
        el('section', {}, el('dl', { class: 'facts' }, [
          p.rated_games ? [String(Math.round(p.elo)), 'rating'] : null, [num(rated), rated === 200 ? 'latest rated games' : 'rated games'], [num(wins), 'rated wins'],
          p.casual != null ? [num(p.casual), 'casual games'] : null, p.rapid != null ? [num(p.rapid), 'rapid games'] : null, p.invited ? [num(p.invited), 'players invited'] : null,
        ].filter(Boolean).map(([v, k]) => el('div', {}, el('dt', {}, k), el('dd', {}, v))))),
        steps.length > 1 ? el('section', {}, el('h3', {}, 'Rating after each rated game'), lines({ name: 'Rating after each rated game', height: 220, low, format: (v) => String(Math.round(v)),
          slots: values.map((v, i) => ({ name: i ? String(i) : 'Start', full: i ? `Game ${i}, ${when(steps[i - 1].g.finished_at)}` : 'Before these games',
            note: i ? `${RESULTS[steps[i - 1].g.result]} at ${levelName[steps[i - 1].g.level]}` : null })),
          series: [{ name: 'rating', color: 'var(--lime)', values, area: true }] })) : null,
        rated ? el('section', {}, el('h3', {}, 'Results by level'), splits(LEVELS.map(([key, name]) => {
          const at = p.games.filter((g) => g.level === key);
          return { name, values: ['win', 'draw', 'loss'].map((r) => at.filter((g) => g.result === r).length) };
        }).filter((row) => sum(row.values)))) : null,
        el('section', {}, el('h3', {}, 'Rated games'), rated ? el('div', { class: 'scroll' }, gameTable(p.games)) : el('p', { class: 'none' }, 'No finished rated games.')),
      )),
    el('footer', { class: 'decide' }, el('div', { class: 'choice' }, el('p', {}, p.banned ? 'Banned from rated games and hidden from the leaderboard.' : 'A ban stops rated games and hides them from the leaderboard. You can undo it.'), el('div', { class: 'acts' },
      el('button', { type: 'button', class: p.banned ? 'go' : 'btn bad', onclick: async (ev) => { if (await setBan(ev.currentTarget, p, !p.banned)) openPlayer(id).catch(report); } }, p.banned ? 'Unban player' : 'Ban player')))));
});

// Used in the sheet and on the dashboard. `who` adds the player's name, `why` what
// the checks found. On a phone that leaves no room for the time, so it joins the name.
export function gameTable(games, { who = false, why = false, status = games.some(verdict) } = {}) {
  const cell = (cls, ...kids) => el('td', cls ? { class: cls } : {}, ...kids), late = why ? 'n extra' : 'n';
  return el('table', { class: who ? 'data who' : 'data' }, el('thead', {}, el('tr', {}, [who ? 'Player' : 'Level', 'Result', why ? 'Suspicion' : null].filter(Boolean).map((h) => el('th', { scope: 'col' }, h)),
    why ? el('th', { scope: 'col', class: 'extra' }, 'Why') : null, el('th', { scope: 'col', class: 'n extra' }, 'Moves'), el('th', { scope: 'col', class: late }, 'When'), status ? el('th', { scope: 'col', class: 'extra' }, 'Status') : null)),
    el('tbody', {}, games.map((g) => {
      const level = levelName[g.level] ?? g.level, open = () => openGame(g.id).catch(report);
      return el('tr', { 'data-open': '', onclick: (ev) => { if (!ev.target.closest('button')) open(); } },
        el('th', { scope: 'row' }, el('button', { type: 'button', class: 'plain', onclick: open }, who ? g.name : level),
          who ? el('small', {}, level + (g.banned ? ' · banned' : ''), why ? el('span', { class: 'tail' }, ' · ' + ago(g.finished_at)) : null) : null),
        cell('', result(g.result), el('small', {}, REASONS[g.reason] ?? g.reason)),
        why ? cell('', suspicion(g.suspicion)) : null,
        why ? cell('extra', el('div', { class: 'chips' }, g.flags.map((f) => el('span', { class: 'chip' }, flagName(f))))) : null,
        cell('n extra', g.plies ? num(fullMoves(g.plies)) : ''), cell(late, el('time', { datetime: new Date(g.finished_at * 1000).toISOString(), title: when(g.finished_at) }, ago(g.finished_at))),
        status ? cell('extra', verdict(g)) : null);
    })));
}

// ----------------------------------------------- a rapid game between people
export async function openMatch(r) {
  const mine = ++visit;
  const moves = r.moves ? r.moves.split(' ') : [], times = r.times ? JSON.parse(r.times) : null, names = [r.white, r.black];
  const board = moves.length ? await replay(moves, times, { names }).catch(lostBoard) : null;
  if (mine !== visit) return board?.destroy();
  show(`${r.white} against ${r.black}`, dotted(r.reason, moves.length ? plural(fullMoves(moves.length), 'move') : 'no moves played', r.rated ? 'ranked' : 'unranked', when(r.finished)),
    el('div', { class: board ? 'sheet-body' : 'sheet-body one' }, board?.node,
      el('div', {}, el('section', {}, el('h3', {}, 'The report'), facts([['Reported player', r.name], ['Reason given', r.category], ['Reported', when(r.created)],
        r.winner !== undefined && ['Winner', r.winner ? (r.winner === 'w' ? r.white : r.black) : 'Draw'], r.voided && ['Result', 'Voided']])),
      timing(board?.chart, names))));
  if (board) { stop = board.destroy; board.follow(); }
}
