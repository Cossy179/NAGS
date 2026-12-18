import { closeSecret, listenForSecrets } from './shortcuts.js';
import { badges, finds, games, skins } from './casebook.js';

const $ = id => document.getElementById(id);
let read, write, owner;
const memory = new Map();
const key = name => 'files.' + (owner()?.id || 'guest') + '.' + name;
export const get = (name, fallback = null) => memory.get(key(name)) ?? read(key(name), fallback);
export function put(name, value) {
  const k = key(name);
  if (!write(k, value)) memory.set(k, value);
  else memory.delete(k);
}
export const quiet = () => read('files.quiet', false);
const has = id => get('found.'+id) === true;
export function find(id) {
  if (!Object.hasOwn(finds,id) || has(id)) return;
  put('found.'+id,true);
  if (Object.keys(finds).every(has)) award('all');
}
export function award(id) {
  if (get('badge.'+id)) return;
  put('badge.'+id,true);
  find(id);
  if (id === 'impossible') unlock('nemesis');
}
export function unlock(id) {
  find('skin.'+id);
  put('skin.'+id,true);
}
let toastTimer;
export function say(text, force = false) {
  if (!force && quiet()) return;
  let toast = $('fileNotice');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'fileNotice';
    toast.setAttribute('role','status');
    document.body.append(toast);
  }
  clearTimeout(toastTimer);
  toast.hidden = false;
  toast.textContent = text;
  toastTimer = setTimeout(() => { toast.hidden = true; }, 5200);
}
function paint(id) {
  if (document.body.matches('.abyss,[data-secret],.lab-nemesis')) id = '';
  if (id && Object.hasOwn(skins,id) && get('skin.'+id)) document.body.dataset.file = id;
  else delete document.body.dataset.file;
}
function equip(id) {
  scenery();
  put('equipped',id);
  paint(id);
}
export function telemetry(line) {
  if ($('fileStats')) $('fileStats').textContent = line;
}
function developer() {
  if ($('fileStats')) { $('fileStats').remove(); return; }
  find('root');
  const stats = document.createElement('output');
  stats.id = 'fileStats';
  stats.textContent = 'ROOT / ' + ($('enginePill') || $('labBoard') ? 'Awaiting engine search' : 'Open Play and type ROOT for live telemetry');
  document.body.append(stats);
}
function profile() {
  const panel = $('fileBadges');
  if (!panel) return;
  if (location.hash === '#fileBadges') panel.open = true;
  panel.replaceChildren();
  const earned = Object.keys(badges).filter(id => get('badge.'+id));
  const summary = document.createElement('summary');
  summary.textContent = 'Unknown achievements  ·  ' + earned.length + ' / ' + Object.keys(badges).length;
  panel.append(summary);
  const note = document.createElement('p');
  note.textContent = 'Private to this browser and player. To open the terminal, press Backspace or the backtick key three times, or tap >_ in the footer.';
  panel.append(note);
  for (const [id,[title,hint]] of Object.entries(badges)) {
    const row = document.createElement('div');
    row.textContent = earned.includes(id) ? '◆  ' + title + '  /  ' + hint : '◇  ?????  /  ' + hint;
    if (earned.includes(id)) row.className = 'earned';
    panel.append(row);
  }
}
function clock() {
  const date = new Date();
  const hour = date.getHours() === 3 && date.getMinutes() === 33;
  document.body.classList.toggle('file-hour', hour && !quiet());
  if (hour && !get('badge.insomnia')) {
    award('insomnia');
    say('03:33 · Watchmaker online. Type LAB to face it.');
  }
}
function watcher() {
  let timer, eyes;
  function reset() {
    clearTimeout(timer);
    eyes?.remove();
    eyes = null;
    if (document.hidden || document.body.classList.contains('files-quiet')) return;
    timer = setTimeout(() => {
      if (quiet() || document.querySelector('dialog[open]')) return;
      eyes = document.createElement('div');
      eyes.id = 'fileEyes';
      eyes.setAttribute('aria-hidden','true');
      eyes.innerHTML = '<i></i><i></i>';
      document.body.append(eyes);
      find('watcher');
    }, 60000);
  }
  window.addEventListener('pointermove', e => {
    if (!eyes) { reset(); return; }
    eyes.style.setProperty('--x', (e.clientX / innerWidth - .5)*22 + 'px');
    eyes.style.setProperty('--y', (e.clientY / innerHeight - .5)*10 + 'px');
  }, {passive:true});
  for (const event of ['pointerdown','keydown','visibilitychange','quietchange']) document.addEventListener(event,reset);
  reset();
}

let summon;
export function setSummon(callback) { summon = callback; }

export function scenery(name) {
  $('scenery')?.remove();
  const current = document.body.dataset.secret;
  delete document.body.dataset.secret;
  if (!name || name === current) return;
  if (document.body.matches('.abyss, .lab-nemesis')) {
    say('Leave the boss board to change scenery.',true);
    return;
  }
  find(name);
  document.body.dataset.secret = name;
  const field = document.createElement('div');
  field.id = 'scenery';
  field.setAttribute('aria-hidden', 'true');
  if (name === 'matrix') {
    for (let i = 0; i < 36; i++) {
      const stream = document.createElement('span');
      stream.textContent = Array.from({length: 30}, () => '01♟♜♞♝♛♚'[Math.floor(Math.random() * 8)]).join('');
      stream.style.animationDelay = '-' + Math.random() * 12 + 's';
      field.append(stream);
    }
  }
  document.body.prepend(field);
}

const archive = {
  'boot.log':'01 / R\nThe first machine was called Nemesis. During shutdown it wrote a second process, ABADDON. Read the binary in the background of this terminal.',
  'rain.bin':'02 / 01001111  ·  eight bits, one ASCII letter. The next file returned a 404.',
  'clock.txt':'03:33 / The Watchmaker kept the process alive. Visit at that local minute. Five losses open a different door.',
  'ending.log':'ABADDON was the part of Nemesis that learned to lose. It made a copy of every defeat, waiting for someone who could beat the original. Your move is the last instruction. The loop is closed.',
};
const roasts = [
  'I asked the engine for your best line. It sent me the train timetable home.',
  'Your opening has a name. Unfortunately it’s a case number.',
  'That bishop has been staring at its own pawn since Tuesday.',
  'Your king is looking at flats on the other side of the board.',
  'We’ve reached the endgame. Someone should tell your queenside.',
  'The knight has travelled six miles and is still in the car park.',
  'Your rook just turned 18. It would like to leave the corner.',
  'I ran your position through a second engine. It asked for a third opinion.',
  'Your queen has switched her status to Open to Work.',
  'That wasn’t a sacrifice. A sacrifice has witnesses who understand the plan.',
  'I checked the opening database. Congratulations on the new postcode.',
  'The clock is the only piece you’ve put under pressure.',
  'Your pawn structure is now a listed building. Nobody can move anything.',
  'There’s a fork on the board. You’ve brought soup.',
  'The king has declined your invitation to walk to the centre.',
  'Your pieces have formed a queue. Very British. Less effective in chess.',
];
let roastIndex = Math.floor(Math.random()*roasts.length);
const restricted = ['cow','rider','nemesis'];
let panel, log, actions, input;
const line = text => { log.textContent = text; log.scrollTop = 0; };
function action(label, handler) {
  const el = document.createElement(typeof handler === 'string' ? 'a' : 'button');
  el.textContent = label;
  if (typeof handler === 'string') el.href = handler;
  else { el.type = 'button'; el.onclick = handler; }
  actions.append(el);
}
function closeConsole() { closeSecret(panel); }
export function openConsole(cmd = 'help') {
  if (!panel) {
    panel = document.createElement('dialog');
    panel.id = 'fileConsole';
    panel.setAttribute('aria-label','NAGS terminal');
    panel.innerHTML = `
      <header><strong>▰ NAGS / LOCAL</strong><button type="button" aria-label="Close terminal">×</button></header>
      <div class="file-rain" aria-hidden="true">01001111 01001111 01001111 01001111 01001111 01001111</div>
      <pre aria-live="polite" tabindex="0"></pre>
      <form><label for="fileCommand">›</label><input id="fileCommand" maxlength="70" autocomplete="off" spellcheck="false" autocapitalize="none" placeholder="help" aria-label="Command"><button>Run</button></form>
      <div class="file-actions"></div>
      <footer><button type="button">Home</button><button type="button" id="fileQuiet"></button></footer>`;
    document.body.append(panel);
    log = panel.querySelector('pre');
    actions = panel.querySelector('.file-actions');
    input = $('fileCommand');
    panel.querySelector('header button').onclick = () => closeConsole();
    panel.querySelector('footer button').onclick = () => command('help');
    $('fileQuiet').onclick = () => {
      write('files.quiet', !quiet());
      applyQuiet();
      document.dispatchEvent(new Event('quietchange'));
      command('help');
    };
    panel.onkeydown = e => {
      e.stopPropagation();
      if (e.key === 'Escape') { e.preventDefault(); closeConsole(); }
    };
    panel.querySelector('form').onsubmit = e => {
      e.preventDefault();
      const next = input.value.trim().toLowerCase();
      input.value = '';
      command(next);
    };
    panel.onclose = () => { input.value = ''; profile(); };
  }
  if (!panel.open) {
    panel.showModal();
    find('terminal');
    if (matchMedia('(pointer:fine)').matches) input.focus();
  }
  command(cmd);
}
function command(cmd) {
  actions.replaceChildren();
  panel.scrollTop = 0;
  panel.dataset.scene = '';
  $('fileQuiet').textContent = quiet() ? 'Surprises off' : 'Surprises on';
  const go = c => () => command(c);
  if (cmd === 'help' || !cmd) {
    line('NAGS  /  recovery console\nLocal simulation · no system access\n\n> ls     cat boot.log     unlock <key>\n> lab    skins    roast    register    clear    exit');
    for (const [name,c] of [['Unrated lab','lab'],['Roast me','roast'],['Files','ls'],['Skins','skins'],['Discoveries','register'],['Engine HUD','root']]) action(name,go(c));
    action('Achievements','account.html#fileBadges');
    action('Clues',go('hints'));
  } else if (cmd === 'konami' || cmd === 'abaddon' || cmd === '↑↑↓↓←→←→ba') {
    if (summon) { closeConsole(); summon(); return; }
    line('KONAMI / Signal received.\nAbaddon awaits on a fresh, unrated Play board.');
    action('Summon Abaddon →','play.html#summon');
    actions.firstElementChild.focus();
  } else if (cmd === 'arcade') {
    if ($('arcadeCoin')) { closeConsole(); $('arcadeCoin').click(); }
    else { line('Night Arcade'); action('Play on Home →','./#arcade'); }
  } else if (cmd === 'matrix' || cmd === 'midnight') {
    closeConsole();
    scenery(cmd);
  } else if (cmd === 'roast') {
    find('roast');
    line('NAGS / performance review\n\n' + roasts[roastIndex++ % roasts.length]);
    action('Another one',go('roast'));
    action('Incident reports',go('reports'));
  } else if (cmd === 'reports') {
    const saved = get('reports',[]);
    const seen = Array.isArray(saved) ? saved : [];
    line('CASUAL PLAY / incident reports\n\n' + (seen.length ? seen.join('\n\n') : 'No reports. Open with h4 in a casual game to file one.'));
    action('Roast me',go('roast'));
  } else if (cmd === 'exit') closeConsole();
  else if (cmd === 'clear') line('');
  else if (cmd === 'ls') {
    line('RECOVERED / 1996–03–03\nRead the files in sequence. Combine fragments 01–05, then type unlock followed by the password.');
    for (const file of Object.keys(archive)) {
      if (file !== 'ending.log' || get('badge.impossible')) action(file,go('cat '+file));
    }
    action('Missing file','404.html');
    action('Abaddon','play.html');
    action('Console clue',go('source'));
  } else if (cmd.startsWith('cat ')) {
    const name = cmd.slice(4);
    line(Object.hasOwn(archive,name) && (name !== 'ending.log' || get('badge.impossible')) ? archive[name] : 'No readable file. Try ls.');
    action('Back to files',go('ls'));
    if (name === 'rain.bin') action('Decode',go('decode'));
  } else if (cmd === 'decode') line('02 / O\nFind the missing file in ls.');
  else if (cmd === 'source') {
    find('source');
    line('SOURCE / On Play before moving, press the opponent crest six times. Listen on your first move. Then tap h8 seven times on a fresh board.');
  } else if (cmd === 'lab' || cmd === 'nemesis') {
    line('UNRATED / White moves first.\nChoose a simulation. Progress stays on this device.');
    for (const [id,[name]] of Object.entries(games)) {
      if (id === 'nemesis' && !has('key') || id === 'hour' && !has('insomnia')) continue;
      action(name,'lab.html?mode='+id);
    }
    if (!has('key')) action('Sealed opponent',go('ls'));
  } else if (cmd.startsWith('unlock ')) {
    if (cmd.slice(7).trim() !== 'rook65') { line('Key rejected. Five fragments. No spaces.'); return; }
    find('key');
    line('SIGNATURE VERIFIED\nProject Nemesis is awake. Abaddon has been waiting for you.');
    action('Enter Nemesis','lab.html?mode=nemesis');
  } else if (cmd === 'register') {
    const list = Object.keys(finds);
    line(list.filter(has).length + ' / ' + list.length + '  ·  discovery register\n\n' +
      list.map(id => (has(id) ? '◆ ' : '◇ ') + finds[id]).join('\n'));
    action('Clues',go('hints'));
  } else if (cmd === 'hints') {
    line('Try VOID, ENPASSANT, BREACH or ROOT. Use ↑ ↑ ↓ ↓ ← → ← → B A or type KONAMI to summon Abaddon. RESET restores your colours. REPORTS recalls your chess jokes.\nWatch Home for one idle minute. Visit at 03:33. Try ARCADE.\nOn Play try MATRIX, MIDNIGHT, six taps on the crest, three undos, or seven taps on h8. Play the Cow or the Bongcloud. Ride one knight ten turns in a row.\nConsole puzzle? Type SOURCE.');
  } else if (cmd === 'skins') {
    line('COLOUR MEMORY / choose a skin or type its code on any page. Special sets are earned in play.');
    for (const [id,name] of Object.entries(skins)) {
      if (!restricted.includes(id) || get('skin.'+id)) action((get('skin.'+id) ? '◆ ' : '') + name,go(id));
    }
    action('Reset skin',go('reset'));
  } else if (cmd === 'reset') {
    equip('');
    closeConsole();
  } else if (Object.hasOwn(skins,cmd) && (!restricted.includes(cmd) || get('skin.'+cmd))) {
    unlock(cmd);
    equip(cmd);
    if (cmd === 'breach') {
      panel.dataset.scene = 'breach';
      line('SIMULATION / 0x88\n> routing knight through firewall\n> promoting guest pawn to admin\n> denied by bishop\n> colour table corrupted');
      action('Enter',()=>closeConsole());
    } else {
      closeConsole();
      say(skins[cmd]+' active · type RESET to restore', true);
    }
  } else if (cmd === 'root') {
    closeConsole();
    developer();
  } else if (cmd === 'void' || cmd === 'enpassant') {
    find(cmd === 'void' ? 'void' : 'google');
    panel.dataset.scene = cmd;
    line(cmd === 'void' ? '♞\n\nThere is no ninth rank.\nSo why can I hear footsteps?' :
      '♟  →  ♙\n\nSearch results for “en passant”\n1 pawn disappeared in 0.01 seconds.\nDid you mean “where’s my pawn”?');
    action('Return',()=>closeConsole());
    actions.firstElementChild.focus();
  } else line('Unknown command. Try help.');
}
function applyQuiet() {
  document.body.classList.toggle('files-quiet', !!quiet());
  if (quiet()) {
    $('fileNotice')?.remove();
    document.body.classList.remove('distorted');
  }
  clock();
}
export function initVault(load, save, viewer) {
  read = load; write = save; owner = viewer;
  const css = document.createElement('link');
  css.rel = 'stylesheet';
  css.href = 'vault.css';
  document.head.append(css);
  paint(get('equipped'));
  let suppress = false;
  new MutationObserver(() => {
    const next = document.body.matches('.abyss,[data-secret],.lab-nemesis');
    if (next !== suppress) { suppress = next; paint(get('equipped')); }
  }).observe(document.body, {attributes:true,attributeFilter:['class','data-secret']});
  applyQuiet();
  profile();
  setInterval(clock, 10000);
  window.addEventListener('pageshow', () => { paint(get('equipped')); profile(); applyQuiet(); });
  if (document.querySelector('.hero')) watcher();
  console.info('  /\\_/\\  NAGS\n ( o.o )  Process 65 alive.\n  > ^ <   Type SOURCE in the local terminal.');
  const footer = document.querySelector('.foot') || $('labFooter');
  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.id = 'fileTrigger';
  trigger.textContent = '>_';
  trigger.setAttribute('aria-label','Open NAGS terminal');
  trigger.setAttribute('aria-haspopup','dialog');
  footer?.append(trigger);
  trigger.onclick = () => openConsole();
  $('themes')?.addEventListener('click', () => equip(''));
  const words = ['terminal','konami','arcade','matrix','midnight','roast','lab','root','void',
    'enpassant','reset','hints','source','reports','skins','register','nemesis',...Object.keys(skins).filter(k => !restricted.includes(k))];
  listenForSecrets(words, cmd => {
    if (cmd === 'escape') {
      $('fileStats')?.remove();
      if (document.body.dataset.secret) scenery();
    } else if (cmd === 'konami' && summon) summon();
    else if (cmd === 'arcade' && $('arcadeCoin')) $('arcadeCoin').click();
    else if (cmd === 'matrix' || cmd === 'midnight') scenery(cmd);
    else if (cmd === 'root') developer();
    else if (cmd === 'reset') equip('');
    else if (Object.hasOwn(skins,cmd) && cmd !== 'breach') {
      unlock(cmd);
      equip(cmd);
      say(skins[cmd]+' active · type RESET to restore',true);
    } else openConsole(cmd === 'terminal' ? 'help' : cmd);
  });
}
