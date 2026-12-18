// Keep the sixth opponent out of the public preset list, URLs and saved preferences.
import { closeSecret } from './shortcuts.js';
import { award, find, get, quiet, say, scenery, setSummon } from './vault.js';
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

export function initSecrets({ canStart, start, leave, sound }) {
  const $ = id => document.getElementById(id);
  const dialog = $('summon'), crest = $('crest'), bubble = $('whisper');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const low = matchMedia('(max-height: 560px)');
  const narrow = matchMedia('(max-width: 567px)');
  let active = false, taps = 0, lastTap = 0, oracle = 0;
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

  function summon(withSound = true) {
    if (dialog.open) return;
    if (!canStart()) {
      say(active ? 'Abaddon is already here.' : 'Summon Abaddon on Play before the first move of a new, non-contract game.', true);
      return;
    }
    $('summonEffects').checked = !reduced.matches;
    dialog.showModal();
    if (withSound) sound();
  }

  function toggle(on) {
    active = on;
    if (on) award('deal');
    taps = 0;
    clear();
    scenery();
    document.body.classList.toggle('abyss', active);
    $('demonPanel').hidden = !active;
    crest.setAttribute('aria-label', active ? 'Ask Abaddon for a prophecy' : 'Engine crest');
    crest.querySelector('img').src = active ? 'abaddon.svg' : 'pieces/bN.svg';
  }

  $('dismiss').onclick = () => closeSecret(dialog);
  for (const button of dialog.querySelectorAll('[data-side]')) {
    button.onclick = () => {
      closeSecret(dialog);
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

  dialog.onkeydown = event => {
    if (event.key !== 'Escape') return;
    event.preventDefault();
    event.stopPropagation();
    closeSecret(dialog);
  };
  setSummon(summon);
  if (location.hash === '#summon') {
    history.replaceState(history.state, '', location.pathname + location.search);
    // Let app.js finish binding its game state before calling canStart.
    queueMicrotask(() => summon(false));
  }

  return {
    get active() { return active; },
    clear,
    reset() {
      clear();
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
