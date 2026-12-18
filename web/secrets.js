// Keep the sixth opponent out of the public preset list, URLs and saved preferences.
import { award, find, get, quiet } from './vault.js';
import { botById } from './bots.js';

const max = botById('max');
export const ABADDON = Object.freeze({
  id: 'abaddon', name: 'Abaddon', label: 'Demonic', select: max.select,
  search: Object.freeze({ ...max.search, movetime: 6660 }),
});

const names = { p: 'pawn', n: 'knight', b: 'bishop', r: 'rook', q: 'queen', k: 'king' };
const humanLines = [
  'I heard that move last night.', 'A door opens on {square}.', 'The mirror moves second.',
  'You leave such clear footprints.', 'That {piece} has been here before.', 'The clock forgot a second.',
  'Count the shadows again.', 'Even silence has a file.', 'I buried a key on {square}.',
];
const engineLines = [
  'Now the board remembers.', 'Look beneath {square}.', 'One more thread cut.',
  'I move. The walls move with me.', 'This {piece} casts two shadows.', 'The next square is hollow.',
  'You are playing my echo.', 'The shortest path is a spiral.', 'Listen. The eighth rank is singing.',
];
const oracles = ['Count six turns. Then listen.', 'The rain knows the word MATRIX.', 'Type MIDNIGHT before the first move.', 'You were the sixth piece.'];

function whisperFor(move, yours, ply, choice) {
  if (move.san.endsWith('#')) return yours ? 'At last. The gate is closed.' : 'The last light goes out.';
  if (move.flags.includes('e')) return 'You caught a ghost in passing.';
  if (move.promotion) return 'A crown grows out of the ashes.';
  if (move.san.endsWith('+')) return yours ? 'You found my pulse.' : 'Your king can hear me now.';
  if (move.captured === 'q') return 'The crown has gone silent.';
  if (move.san.startsWith('O-O')) return 'Stone walls keep nothing out.';
  if (move.captured) return yours ? 'Its shadow stays on ' + move.to + '.' : 'I collect the forgotten.';
  if (ply === 6) return 'Six turns. Six locks. One key.';
  const lines = yours ? humanLines : engineLines;
  return lines[choice % lines.length].replace('{square}', move.to).replace('{piece}', names[move.piece]);
}

const sequences = { '↑↑↓↓←→←→ba': 'abaddon', matrix: 'matrix', midnight: 'midnight' };
const arrows = { ArrowUp: '↑', ArrowDown: '↓', ArrowLeft: '←', ArrowRight: '→' };

export function initSecrets({ canStart, start, leave, sound }) {
  const $ = id => document.getElementById(id);
  const dialog = $('summon'), crest = $('crest'), bubble = $('whisper');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const low = matchMedia('(max-height: 560px)');
  const narrow = matchMedia('(max-width: 567px)');
  let active = false, keys = '', taps = 0, lastTap = 0, oracle = 0;
  let fade, choice = 0;

  function clear() {
    clearTimeout(fade);
    bubble.hidden = true;
    bubble.textContent = '';
    document.body.classList.remove('distorted');
  }

  // Keep speech in the opponent strip, or beside the board on short screens.
  function placeVoice() {
    if (low.matches && narrow.matches) document.querySelector('.mast').prepend(bubble);
    else if (low.matches) $('demonPanel').append(bubble);
    else crest.after(bubble);
  }
  narrow.addEventListener('change', placeVoice);
  low.addEventListener('change', placeVoice);
  placeVoice();

  function speak(text) {
    clear();
    bubble.hidden = false;
    void bubble.offsetWidth;
    bubble.textContent = text;
    if (!quiet() && $('glitches').checked && !reduced.matches) document.body.classList.add('distorted');
    fade = setTimeout(clear, 5400);
  }

  function scenery(name) {
    $('scenery')?.remove();
    const current = document.body.dataset.secret;
    delete document.body.dataset.secret;
    if (!name || name === current) return;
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

  $('themes').addEventListener('click', () => scenery());

  function summon() {
    if (!canStart() || dialog.open) return;
    $('summonEffects').checked = !reduced.matches;
    dialog.showModal();
    sound();
  }

  function toggle(on) {
    active = on;
    if (on) award('deal');
    keys = '';
    taps = 0;
    clear();
    scenery();
    document.body.classList.toggle('abyss', active);
    $('demonPanel').hidden = !active;
    crest.setAttribute('aria-label', active ? 'Ask Abaddon for a prophecy' : 'Engine crest');
    crest.querySelector('img').src = active ? 'abaddon.svg' : 'pieces/bN.svg';
  }

  $('dismiss').onclick = () => dialog.close();
  for (const button of dialog.querySelectorAll('[data-side]')) {
    button.onclick = () => {
      dialog.close();
      if (!canStart()) return;
      $('glitches').checked = $('summonEffects').checked;
      toggle(true);
      start(button.dataset.side);
    };
  }
  $('banish').onclick = () => {
    if (!leave()) return;
    toggle(false);
    start('w');
  };
  $('glitches').onchange = () => document.body.classList.remove('distorted');
  function respectMotion() {
    $('glitches').disabled = $('summonEffects').disabled = reduced.matches;
    if (reduced.matches) {
      $('glitches').checked = $('summonEffects').checked = false;
      document.body.classList.remove('distorted');
    }
  }
  respectMotion();
  reduced.addEventListener('change', respectMotion);

  crest.onclick = () => {
    if (active) { speak(oracles[oracle++ % oracles.length]); return; }
    if (!canStart()) return;
    const now = performance.now();
    taps = now - lastTap < 1100 ? taps + 1 : 1;
    lastTap = now;
    if (taps === 6) { taps = 0; summon(); }
  };

  window.addEventListener('keydown', event => {
    if (event.isComposing || event.ctrlKey || event.metaKey || event.altKey ||
        event.target.isContentEditable || event.target.closest?.('input, textarea, select') || dialog.open) {
      keys = '';
      return;
    }
    if (event.key === 'Shift') return;
    if (event.key === 'Escape' && document.body.dataset.secret) scenery();
    if (event.repeat || (event.key.length !== 1 && !arrows[event.key]) || !canStart()) { keys = ''; return; }
    const key = arrows[event.key] || event.key.toLowerCase();
    // Retain only prefixes of the three codes, never arbitrary typed text.
    const previous = keys;
    keys += key;
    while (keys && !Object.keys(sequences).some(code => code.startsWith(keys))) keys = keys.slice(1);
    if (previous && keys.length > 1 && arrows[event.key]) event.preventDefault();
    const name = sequences[keys];
    if (!name) return;
    keys = '';
    if (name === 'abaddon') summon();
    else scenery(name);
  });

  return {
    get active() { return active; },
    clear,
    reset() {
      clear();
      keys = '';
      taps = 0;
      if (!active) return;
      choice = Math.floor(Math.random() * humanLines.length);
      const mate = get('lastMate');
      if (mate) find('memory');
      speak(mate ? 'I remember ' + mate + '. That was the move that killed me.' : 'The board has a ninth rank.');
    },
    move(move, yours, ply) {
      if (!active) return;
      speak(ply === 1 && yours ? '04 / K. Seven knocks on h8. Begin again.' : whisperFor(move, yours, ply, choice++));
    },
  };
}
