import { request, viewer, load, save, sync, importGuest, flushGames, track, randomId } from './platform.js';

if (window.top !== window.self) {
  document.body.replaceChildren(
    Object.assign(document.createElement('a'), {
      href: location.href,
      target: '_blank',
      rel: 'noopener',
      textContent: 'Open NAGS profile in a separate tab',
    })
  );
  throw new Error('Open your profile outside the frame.');
}
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls = '') =>
  Object.assign(document.createElement(tag), { textContent: text, className: cls });
const error = (message) => {
  $('feedback').hidden = false;
  $('feedback').textContent = message;
  $('feedback').scrollIntoView({ block: 'nearest' });
};
const show = (id) => {
  for (const section of ['loading', 'unavailable', 'welcome', 'dashboard', 'recovery'])
    $(section).hidden = section !== id;
};
const player = viewer();
const legacy = player && !player.member;
const params = new URLSearchParams(location.search);
const fragment = new URLSearchParams(location.hash.slice(1));
if (params.has('code') || params.has('error') || fragment.has('verify'))
  history.replaceState({}, '', location.pathname);
if (location.hash === '#privacy') $('privacy').open = true;
$('bring').checked = location.hash === '#save' && !!load('guestGame');
$('measureOption').hidden = !!navigator.globalPrivacyControl || !!load('metrics');
let proof = null;
let page = 0;
function action(node, fn) {
  $(node).addEventListener($(node).tagName === 'FORM' ? 'submit' : 'click', async (e) => {
    e.preventDefault();
    $('feedback').hidden = true;
    const button = e.submitter || e.currentTarget;
    button.disabled = true;
    try {
      await fn();
    } catch (e) {
      error(e.message);
    } finally {
      button.disabled = false;
    }
  });
}
function tab(login) {
  $('register').hidden = login;
  $('login').hidden = !login;
  $(login ? 'login' : 'register')
    .querySelector('button')
    .before($('guestOption'));
  $('newTab').setAttribute('aria-pressed', !login);
  $('loginTab').setAttribute('aria-pressed', login);
}
$('newTab').onclick = () => tab(false);
$('loginTab').onclick = () => tab(true);
if (legacy) {
  $('nickname').value = player.name;
  $('nickname').readOnly = true;
  $('about').textContent =
    'Keep your current nickname, Elo and rated games. Save the new key to use them across devices.';
  $('loginTab').hidden = true;
  $('skip').textContent = 'Keep playing on this device';
}
$('guestOption').hidden = !(load('guestGame') || load('puzzles.progress') || load('contracts.completions'));
function recovery(key) {
  $('newKey').textContent = key;
  show('recovery');
  window.scrollTo(0, 0);
}
action('copyKey', async () => {
  await navigator.clipboard.writeText($('newKey').textContent);
  $('copyKey').textContent = 'Copied';
});
$('saved').onclick = () => location.replace('account.html');
function entered(data, registration = false) {
  if (!save('player', data.player)) {
    if (data.loginKey) recovery(data.loginKey);
    throw new Error('Enable browser storage to stay signed in.');
  }
  if (!legacy) save('rated', false);
  if (registration) {
    save('invite', null);
    if ($('measure').checked && !$('metrics').checked) $('metrics').click();
    track('signup');
  }
  if ($('bring').checked) importGuest(data.player.id);
  if (data.loginKey) recovery(data.loginKey);
  else location.replace('account.html');
}
action('register', async () => {
  if (!save('storageTest', true)) throw new Error('Enable storage before creating a profile.');
  entered(await request('register', { name: $('nickname').value, ref: load('invite'), ...proof }), true);
});
action('login', async () =>
  entered(await request('login', { key: $('loginKey').value.trim().toLowerCase() }, null))
);
function signOutHere() {
  save('player', null);
  save('rated', false);
  save('theme', null);
  location.replace('account.html');
}
$('retry').onclick = () => location.reload();
$('forget').onclick = signOutHere;
action('logout', async () => {
  try {
    await request('logout', {});
  } finally {
    signOutHere();
  }
});
action('rotate', async () => {
  if (confirm('Invalidate your old key and sign out every other device?'))
    recovery((await request('rotate', {})).loginKey);
});
async function start(provider) {
  const secret = randomId(32);
  if (!save('proof.' + provider, secret)) throw new Error('Enable browser storage to continue.');
  save('flow.' + provider, { bring: $('bring').checked, name: $('nickname').value, id: player?.id ?? null });
  const result = await request('start', { provider, secret, email: $('email').value }, null);
  if (result.url) location.assign(result.url);
  else error('Open your email link in this browser within ten minutes.');
}
action('emailForm', () => start('email'));
action('google', () => start('google'));
async function callback() {
  if (params.has('error')) throw new Error('Google sign-in cancelled.');
  if (!params.get('code') && !fragment.get('verify')) return;
  const provider = params.has('code') ? 'google' : 'email';
  const secret = load('proof.' + provider);
  const requested = load('flow.' + provider, {});
  const result = await request('verify', {
    provider,
    secret,
    token: params.get('state') || fragment.get('verify'),
    code: params.get('code'),
  });
  save('proof.' + provider, null);
  save('flow.' + provider, null);
  if (requested.id !== (player?.id ?? null))
    throw new Error('The active player changed. Start sign-in again.');
  if (!legacy) $('nickname').value = requested.name || '';
  $('bring').checked = !!requested.bring;
  if (result.player) return entered(result);
  proof = { provider, secret, proof: result.proof };
  if (player?.member) {
    await request('link', proof);
    location.replace('account.html');
    return;
  }
  $('providers').hidden = $('loginTab').hidden = true;
  tab(false);
  $('about').textContent = 'Verified. Confirm your player name to finish registration.';
}
async function community() {
  const data = await request('community', null, null);
  if (!Array.isArray(data.leaders) || !Number.isInteger(data.total))
    throw new Error('Invalid community data');
  $('slots').textContent = Math.min(data.total, 100) + ' / 100 founders';
  $('google').hidden = !data.google;
  $('emailForm').hidden = !data.email;
  $('providers').hidden = !!proof || !(data.google || data.email);
  if (!data.leaders.length) $('standings').append(el('p', 'No rated founders yet.'));
  for (const p of data.leaders) {
    const li = el('li', '');
    li.append(el('strong', p.name), el('span', p.elo + ' Elo'));
    $('standings').append(li);
  }
}

const pretty = (x) => x[0].toUpperCase() + x.slice(1);
async function games() {
  const data = await request('history?page=' + page);
  $('matches').replaceChildren();
  if (!data.games.length) $('matches').append(el('p', 'Finish a game to see your moves here.'));
  for (const g of data.games) {
    const button = el('button', '', 'match');
    const detail = el('span', pretty(g.opponent));
    detail.append(el('small', new Date(g.finished_at * 1000).toLocaleDateString() + ' · ' + pretty(g.mode)));
    const score = el('span', g.accuracy == null ? '—' : g.accuracy.toFixed(1) + '%');
    score.append(el('small', 'Accuracy'));
    const result = el('b', pretty(g.result), g.result);
    if (g.delta != null) result.append(el('small', (g.delta > 0 ? '+' : '') + g.delta + ' Elo'));
    button.append(result, detail, score, el('span', g.moves ? '→' : ''));
    button.disabled = !g.moves;
    if (g.moves) button.title = 'Replay game';
    button.onclick = () => replay(g).catch((e) => error(e.message));
    $('matches').append(button);
  }
  $('prev').disabled = !page;
  $('next').disabled = !data.more;
  $('pager').hidden = !page && !data.more;
}
action('prev', () => {
  page--;
  return games();
});
action('next', () => {
  page++;
  return games();
});
async function replay(g) {
  const [{ Chess }, { createBoard }] = await Promise.all([
    import('./vendor/chess-1.0.0/chess.js'),
    import('./board-view.js'),
  ]);
  const board = createBoard($('replayBoard'), {
    Chess,
    orientation: g.color,
    label: 'Game replay',
    onMove() {},
  });
  const chess = new Chess(),
    frames = [{ fen: chess.fen() }];
  for (const u of g.moves.split(' ')) {
    const move = chess.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
    frames.push({ fen: chess.fen(), move });
  }
  let index = frames.length - 1;
  function render() {
    const frame = frames[index];
    board.setPosition(frame.fen, frame.move);
    $('ply').textContent = index + ' / ' + (frames.length - 1) + ' ' + (frame.move?.san || '');
    $('back').disabled = !index;
    $('forward').disabled = index === frames.length - 1;
  }
  $('back').onclick = () => {
    index--;
    render();
  };
  $('forward').onclick = () => {
    index++;
    render();
  };
  $('closeReplay').onclick = () => $('replay').close();
  $('replay').onkeydown = (event) => {
    if (event.target.closest('#replayBoard')) return;
    if (event.key === 'ArrowLeft') $('back').click();
    if (event.key === 'ArrowRight') $('forward').click();
  };
  $('replay').onclose = () => {
    board.destroy();
    $('replay').onkeydown = $('back').onclick = $('forward').onclick = null;
  };
  $('replay').showModal();
  render();
}

function trends(values) {
  if (!values.length) return;
  const last = values.at(-1);
  $('trendTitle').textContent = last.toFixed(1) + '% on your latest review';
  if (values.length === 1) {
    $('trendText').textContent = 'Review one more game to compare your accuracy.';
    return;
  }
  const points = values.map((v, i) => [(500 * i) / (values.length - 1), 100 - v].join(',')).join(' ');
  $('line').setAttribute('points', points);
  $('fill').setAttribute('d', 'M0,100 L' + points + ' L500,100 Z');
  $('trend').hidden = false;
  for (const [i, n] of values.entries()) {
    const tip = el('span', '', 'marker');
    tip.style.left = (100 * i) / (values.length - 1) + '%';
    tip.style.bottom = n + '%';
    tip.title = n.toFixed(1) + '%';
    $('trend').append(tip);
  }
  $('trendText').textContent = 'Oldest to newest · ' + values.map((n) => Math.round(n) + '%').join('  /  ');
}

async function dashboard() {
  show('dashboard');
  $('name').textContent = player.name;
  try {
    await Promise.all([sync(), flushGames()]);
  } catch {
    error('Some progress is pending. Reload to retry.');
  }
  const p = await request('profile');
  trends(p.reviews);
  const founder = p.member <= 100;
  if (founder && p.opponents.length) {
    $('opponents').hidden = false;
    for (const item of p.opponents) {
      const row = el('div', '', 'row');
      row.append(
        el('strong', item.opponent),
        el('span', item.wins + ' W  /  ' + item.draws + ' D  /  ' + item.losses + ' L')
      );
      $('report').append(row);
    }
  }
  $('number').textContent =
    (founder ? '★ Founding member' : 'Member') + ' / ' + String(p.member).padStart(3, '0');
  $('dashboard').classList.toggle('founder', founder);
  const avatar = (code) => ($('avatar').firstElementChild.src = 'pieces/w' + code + '.svg');
  avatar(p.avatar);
  $('avatar').onclick = () => {
    $('avatars').hidden = !$('avatars').hidden;
  };
  for (const [code, name] of Object.entries({
    P: 'Pawn',
    N: 'Knight',
    B: 'Bishop',
    R: 'Rook',
    Q: 'Queen',
    K: 'King',
  })) {
    const b = el('button', ''),
      img = new Image(36, 36);
    img.src = 'pieces/w' + code + '.svg';
    img.alt = name;
    b.append(img);
    b.onclick = async () => {
      try {
        await request('avatar', { avatar: code });
        avatar(code);
        $('avatars').hidden = true;
      } catch (e) {
        error(e.message);
      }
    };
    $('avatars').append(b);
  }
  for (const [name, value, info] of [
    ['Rating', p.elo, p.rank ? 'Rank #' + p.rank : 'Provisional Elo'],
    ['Games', p.games, p.rated_games + ' rated'],
    ['Accuracy', p.accuracy == null ? '—' : p.accuracy + '%', 'Reviewed games'],
    ['Day streak', p.streak, 'Best · ' + p.bestStreak + (p.bestStreak === 1 ? ' day' : ' days')],
  ]) {
    const item = el('div', '');
    item.append(el('small', name), el('strong', value), el('small', info));
    $('stats').append(item);
  }
  $('record').textContent = p.wins + ' wins  /  ' + p.draws + ' draws  /  ' + p.losses + ' losses';
  for (const [count, cls] of [
    [p.wins, 'win'],
    [p.draws, 'draw'],
    [p.losses, 'loss'],
  ]) {
    const segment = el('span', '', cls);
    segment.style.flex = count;
    $('bar').append(segment);
  }
  const solved = Object.keys(load('user.' + player.id + '.puzzles.progress', {}).solved || {}).length;
  const contracts = Object.keys(
    load('user.' + player.id + '.contracts.completions', {}).contracts || {}
  ).length;
  for (const [name, done] of [
    ['First victory', p.wins > 0],
    ['Three days running', p.bestStreak >= 3],
    ['Puzzle solver · ' + solved + '/100', solved > 0],
    ['Contracts · ' + contracts + '/6', contracts > 0],
  ]) {
    $('awards').append(el('p', (done ? '✓  ' : '○  ') + name, done ? 'earned' : ''));
  }
  $('referrals').textContent =
    p.referrals === 1
      ? '1 player joined from your invite'
      : p.referrals + ' players joined from your invites';
  action('invite', async () => {
    await navigator.clipboard.writeText(new URL('challenge.html?ref=' + p.invite, location.href).href);
    track('share');
    $('invite').textContent = 'Link copied';
  });
  $('perks').hidden = !founder;
  if (founder)
    for (const vote of ['Openings', 'Endgames', 'Tournaments']) {
      const b = el('button', vote);
      b.setAttribute('aria-pressed', p.vote === vote);
      b.onclick = async () => {
        try {
          await request('vote', { vote });
          for (const item of $('votes').children) item.setAttribute('aria-pressed', item === b);
        } catch (e) {
          error(e.message);
        }
      };
      $('votes').append(b);
    }
  $('linked').textContent = p.provider
    ? 'Linked to ' + pretty(p.provider)
    : 'You can sign in with your private key.';
  if (!p.provider) $('connections').append($('providers'));
  await games();
}

async function init() {
  try {
    await community();
  } catch {
    // Do not offer a broken registration form against an old or offline Worker.
    $('forget').hidden = !player?.member;
    show('unavailable');
    return;
  }
  $('founders').hidden = false;
  if (location.hash === '#founders') requestAnimationFrame(() => $('founders').scrollIntoView());
  if (params.get('session') === 'expired') {
    tab(true);
    error('Session expired. Sign in again to continue.');
  }
  // Do not allow a key-only registration while a provider is being verified.
  try {
    await callback();
  } catch (e) {
    error(e.message);
  }
  if (player?.member) await dashboard();
  else show('welcome');
}
init().catch((e) => {
  if (e.status === 401 && player?.member) {
    save('player', null);
    location.replace('account.html?session=expired');
    return;
  }
  error(e.message);
});
