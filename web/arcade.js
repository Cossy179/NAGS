import { find } from './vault.js';
import { closeSecret } from './shortcuts.js';
// A self-contained game per public page. The arcade never touches the live board.
import { load, save } from './platform.js';

const rooms = [
  ['index', 'Home', 'Knight shift', 'Reach the star in four knight jumps. The dots show where you can land.', knight, '#a6ff89'],
  ['play', 'Play', 'Double agent', 'Drop the white knight on a square that attacks both the king and queen.', fork, '#ffb97d'],
  ['puzzles', 'Puzzles', 'Royal truce', 'Place four queens. No two can share a row, column or diagonal. Tap a queen to lift it.', queens, '#c2a2ff'],
  ['challenges', 'Contracts', 'Safecracker', 'Enter the usual value of each piece in pawns, from left to right.', safe, '#ffe475'],
  ['challenge', 'Challenge', 'Impostor', 'One piece is different. Find the intruder in all three lineups.', impostor, '#ff99b2'],
  ['training', 'Training', 'Afterimage', 'Memorise the four stars, hide them, then find their squares in any order.', recall, '#78dfff'],
  ['account', 'Profile', 'Twins', 'Turn over two tiles at a time. Pair each white piece with its black twin.', twins, '#65f4d7'],
];
const page = location.pathname.split('/').pop().replace(/\.html$/, '') || 'index';
const current = rooms.findIndex(([id]) => id === page);
const [id, label, title, rules, start, colour] = rooms[current];
const stamp = room => 'arcade.stamp.' + room;
const url = room => (room === 'index' ? './' : room + '.html') + '#arcade';
const dialog = document.createElement('dialog');
dialog.id = 'nightArcade';
dialog.style.setProperty('--accent', colour);
dialog.setAttribute('aria-labelledby', 'arcTitle');
dialog.setAttribute('aria-describedby', 'arcRules');
dialog.innerHTML = `
  <header><span class="arcade-emblem"></span> Night Arcade <span class="arc-dots"></span>
    <button type="button" aria-label="Close arcade" autofocus>×</button>
  </header>
  <section>
    <div class="arc-info">
      <div class="arc-code">${label} &nbsp; / &nbsp; 0${current + 1}</div>
      <h2 id="arcTitle">${title}</h2>
      <p id="arcRules">${rules}</p>
      <p id="arcStatus" role="status" aria-live="polite"></p>
    </div>
    <div class="arc-field" role="group" aria-label="${title}"></div>
    <div class="arc-actions">
      <button id="arcAction"></button>
      <button id="arcReset">Restart</button>
      <a id="arcNext"></a>
    </div>
  </section>
  <footer>
    <details>
      <summary><span id="arcCount"></span><span class="arc-lights" aria-hidden="true"></span> Map</summary>
      <nav aria-label="Arcade map"></nav>
    </details>
    <p id="arcReward"></p>
    <button id="arcTheme">Aurora theme</button>
  </footer>`;
const $ = selector => dialog.querySelector(selector);
const field = $('.arc-field');
const status = $('#arcStatus');
const action = $('#arcAction');
const next = $('#arcNext');
const theme = $('#arcTheme');

let solved = false;
let localStamp = false;
let stored = true;
let press, cells, size;

function collection() {
  const won = rooms.map(([key]) => (key === id && localStamp) || load(stamp(key)) === true);
  const count = won.filter(Boolean).length;
  $('#arcCount').textContent = count + ' / ' + rooms.length + ' stamps';
  $('.arc-lights').innerHTML = rooms.map((r, i) => `<i style="--lit:${won[i] ? r[5] : 'transparent'}"></i>`).join('');
  $('nav').innerHTML = rooms.map(([key, name, game], i) =>
    `<a href="${url(key)}" ${i === current ? 'aria-current="page"' : ''}>${name} · ${game}
      <span>${won[i] ? '✓ Cleared' : 'Open'}</span></a>`).join('');
  $('nav [aria-current]').onclick = event => { event.preventDefault(); $('details').open = false; };
  const remaining = rooms.findIndex((_, i) => !won[(current + i + 1) % rooms.length]);
  theme.hidden = remaining !== -1;
  const enabled = document.body.classList.contains('aurora');
  theme.setAttribute('aria-pressed', enabled);
  theme.textContent = enabled ? 'Disable Aurora' : 'Enable Aurora';
  $('#arcReward').textContent = !stored ? 'Storage unavailable. Stamps last only on this page.'
    : remaining === -1 ? 'All seven found. Aurora unlocked on this browser.'
    : 'Collect all seven on this browser to unlock Aurora.';
  next.hidden = !solved || remaining === -1;
  if (!next.hidden) {
    const [key, name] = rooms[(current + remaining + 1) % rooms.length];
    next.href = url(key);
    next.textContent = 'Next · ' + name + ' →';
  }
}

function win(message) {
  solved = true;
  stored = save(stamp(id), true);
  localStamp = !stored;
  status.textContent = message;
  dialog.classList.add('cleared');
  action.hidden = true;
  $('#arcReset').textContent = 'Replay';
  collection();
  if (!theme.hidden) theme.scrollIntoView({ block: 'nearest' });
}

function reset() {
  solved = false;
  dialog.classList.remove('cleared');
  field.replaceChildren();
  action.hidden = true;
  action.onclick = null;
  $('#arcReset').textContent = 'Restart';
  $('details').open = false;
  press = start();
  collection();
  dialog.scrollTop = 0;
}

// Refresh an open map when returning from another page or tab.
window.addEventListener('pageshow', () => { if (dialog.open) collection(); });
window.addEventListener('storage', event => {
  if (dialog.open && event.key?.startsWith('nags.arcade.')) collection();
});

$('header button').onclick = () => closeSecret(dialog);
$('#arcReset').onclick = reset;
theme.onclick = () => {
  const enabled = document.body.classList.toggle('aurora');
  stored = save('arcade.aurora', enabled);
  collection();
};
$('details').ontoggle = () => {
  if ($('details').open) $('nav').scrollIntoView({ block: 'nearest' });
};
dialog.onkeydown = event => {
  event.stopPropagation(); // Arrow keys and Escape belong to this dialog.
  if (event.key === 'Escape') {
    event.preventDefault();
    closeSecret(dialog);
    return;
  }
  if (id === 'challenges' && /^[1-9]$/.test(event.key) && !event.repeat &&
      !event.ctrlKey && !event.metaKey && !event.altKey) {
    cells[Number(event.key) - 1].click();
    return;
  }
  const index = cells.indexOf(event.target);
  if (index < 0) return;
  const step = { ArrowUp: -size, ArrowDown: size, ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (step) {
    event.preventDefault();
    cells[index + step]?.focus();
  }
};

let styles;
export async function open() {
  if (!styles) {
    styles = new Promise((resolve, reject) => {
      const link = document.createElement('link');
      link.rel = 'stylesheet';
      link.href = 'arcade.css';
      link.onload = resolve;
      link.onerror = () => { link.remove(); styles = null; reject(new Error('Arcade styles unavailable')); };
      document.head.append(link);
    });
  }
  await styles;
  if (document.querySelector('dialog[open], .modal:not([hidden]), .bv-promo:not([hidden])')) return;
  if (!dialog.isConnected) document.body.append(dialog);
  reset();
  dialog.showModal();
  find("arcade");
}

const pieces = { K: 'king', Q: 'queen', B: 'bishop', R: 'rook', N: 'knight', P: 'pawn' };
const file = i => i % size;
const row = i => Math.floor(i / size);
const square = i => 'abcde'[file(i)] + (size - row(i));
const jump = (a, b) => Math.abs((file(a) - file(b)) * (row(a) - row(b))) === 2;
const image = piece => `<img src="pieces/${piece}.svg" alt="" draggable="false">`;
function grid(width, height = width) {
  size = width;
  field.style.setProperty('--columns', size);
  cells = Array.from({ length: width * height }, (_, i) => {
    const button = document.createElement('button');
    button.onclick = () => { if (!solved) press(i); };
    field.append(button);
    return button;
  });
}
function tile(i, piece = '', state = '', description = '') {
  const cell = cells[i];
  cell.className = ((file(i) + row(i)) % 2 ? 'dark ' : '') + state;
  cell.innerHTML = piece ? image(piece) : '';
  const name = piece ? (piece[0] === 'w' ? 'White ' : 'Black ') + pieces[piece[1]] : '';
  cell.setAttribute('aria-label', [square(i), name, description].filter(Boolean).join(' · '));
}
function shuffle(items) {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [items[i], items[j]] = [items[j], items[i]];
  }
  return items;
}

function knight() {
  grid(5);
  let position = 20, left = 4;
  function draw() {
    cells.forEach((_, i) => {
      const legal = jump(position, i);
      tile(i, i === position ? 'wN' : '', i === 4 && position !== 4 ? 'star' : legal ? 'jump' : '',
        [i === 4 ? 'Goal' : '', legal ? 'Legal jump' : ''].join(' ').trim());
    });
    status.textContent = left ? left + (left === 1 ? ' jump left' : ' jumps left') : 'Out of jumps. Restart to try again.';
  }
  draw();
  return i => {
    if (!left || !jump(position, i)) return;
    position = i;
    left--;
    draw();
    if (i === 4) win('Perfect landing. The rook is watching.');
  };
}

function fork() {
  grid(5);
  cells.forEach((_, i) => tile(i, i === 1 ? 'bK' : i === 19 ? 'bQ' : ''));
  status.textContent = 'One knight. Two targets.';
  return i => {
    if (i === 1 || i === 19) return;
    cells.forEach((_, j) => {
      const hit = jump(i, j) && (j === 1 || j === 19);
      tile(j, i === j ? 'wN' : j === 1 ? 'bK' : j === 19 ? 'bQ' : '', hit ? 'lit' : '', hit ? 'Attacked' : '');
    });
    const hits = Number(jump(i, 1)) + Number(jump(i, 19));
    if (hits === 2) win('Royal fork. The queen is yours.');
    else status.textContent = hits + ' of 2 attacked. Try again.';
  };
}

function queens() {
  grid(4);
  const placed = new Set();
  cells.forEach((_, i) => tile(i));
  status.textContent = '0 of 4 queens placed';
  return i => {
    const blocked = [...placed].some(j => file(j) === file(i) || row(j) === row(i) ||
      Math.abs(file(j) - file(i)) === Math.abs(row(j) - row(i)));
    if (placed.has(i)) placed.delete(i);
    else if (blocked) { status.textContent = square(i) + ' is under attack.'; return; }
    else placed.add(i);
    tile(i, placed.has(i) ? 'wQ' : '');
    status.textContent = placed.size + ' of 4 queens placed';
    if (placed.size === 4) win('Four queens. A fragile peace.');
  };
}

function safe() {
  grid(3);
  const lock = document.createElement('div');
  lock.className = 'arc-lock';
  lock.setAttribute('role', 'img');
  lock.setAttribute('aria-label', 'Rook, bishop, queen');
  lock.innerHTML = ['wR','wB','wQ'].map(p => '<span>' + image(p) + '</span>').join('');
  field.prepend(lock);
  cells.forEach((button, i) => { button.textContent = i + 1; });
  let digits = '';
  status.textContent = 'Enter three digits.';
  return i => {
    digits += String(i + 1);
    status.textContent = digits.padEnd(3, '·').split('').join('  ');
    if (digits === '539') win('539 accepted. The vault is open.');
    else if (digits.length === 3) {
      status.textContent = digits + ' rejected. Bishop = knight.';
      digits = '';
    }
  };
}

function impostor() {
  grid(4);
  const rounds = [['bK','bQ'], ['wB','wP'], ['bQ','bK']];
  let target, round = 0;
  function deal() {
    const [base, odd] = rounds[round];
    target = Math.floor(Math.random() * cells.length);
    cells.forEach((_, i) => tile(i, i === target ? odd : base));
    status.textContent = 'Lineup ' + (round + 1) + ' of 3';
  }
  deal();
  return i => {
    if (i !== target) { status.textContent = 'Look closer.'; return; }
    if (++round < rounds.length) deal();
    else { cells[i].classList.add('lit'); win('Three impostors caught.'); }
  };
}

function recall() {
  grid(4);
  const stars = shuffle(cells.map((_, i) => i)).slice(0, 4);
  const found = new Set();
  function show() {
    cells.forEach((_, i) => tile(i, '', stars.includes(i) ? 'star' : '', stars.includes(i) ? 'Star' : ''));
    action.textContent = 'Hide stars';
    action.hidden = false;
    status.textContent = 'Study the pattern.';
  }
  show();
  action.onclick = () => {
    found.clear();
    action.hidden = true;
    cells.forEach((_, i) => tile(i));
    status.textContent = 'Find the four stars.';
    cells[0].focus();
  };
  return i => {
    if (!action.hidden || found.has(i)) return;
    if (!stars.includes(i)) { show(); status.textContent = 'Missed one. Try again.'; return; }
    found.add(i);
    tile(i, '', 'star', 'Star');
    status.textContent = found.size + ' of 4 found';
    if (found.size === 4) win('Perfect recall.');
  };
}

function twins() {
  grid(4, 2);
  const deck = shuffle(['K','N','R','B'].flatMap(p => ['w' + p, 'b' + p]));
  const paired = new Set();
  let open = [];
  const hide = i => tile(i, '', 'back', 'Face down');
  cells.forEach((_, i) => hide(i));
  status.textContent = '0 of 4 pairs';
  return i => {
    if (paired.has(i)) return;
    if (open.length === 2) { open.forEach(hide); open = []; }
    if (open.includes(i)) return;
    tile(i, deck[i]);
    open.push(i);
    if (open.length !== 2) return;
    if (deck[open[0]][1] !== deck[i][1]) { status.textContent = 'No match. Try again.'; return; }
    for (const j of open) { paired.add(j); tile(j, deck[j], 'lit', 'Matched'); }
    open = [];
    status.textContent = paired.size / 2 + ' of 4 pairs';
    if (paired.size === deck.length) win('All four pairs reunited.');
  };
}
