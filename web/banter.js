import { reaction, resultBadges, learn } from './casebook.js';
import { award, find, get, put, quiet, say, unlock } from './vault.js';
import { Chess } from './vendor/chess-1.0.0/chess.js';

const $ = id => document.getElementById(id);
const spiral = ['That was five. Did you mean to leave that door open?', 'Why do you always come back?', 'We have played this ending before.', 'Which of us is being trained?'];

export function createBanter(game, atStart) {
  let taps = 0, undos = 0, message = '';
  const used = new Set();
  const glyph = document.createElement('button');
  glyph.id = 'fileSquare';
  glyph.hidden = true;
  glyph.textContent = '◈';
  glyph.setAttribute('aria-label','Read the 65th square');
  glyph.onclick = () => say('05 / 65 · The last fragment. Type unlock and your five fragments in the terminal.',true);
  $('board').parentElement.append(glyph);
  $('squares').addEventListener('click', event => {
    taps = atStart() && event.target.closest('[data-sq]')?.dataset.sq === 'h8' ? taps + 1 : 0;
    if (taps === 7) {
      find('square');
      glyph.hidden = false;
      glyph.click();
    }
  });
  function reset() {
    taps = undos = 0;
    used.clear();
    message = '';
    glyph.hidden = true;
    $('overIcon').classList.remove('disco');
  }
  return {
    reset,
    undo() {
      if (++undos !== 3 || quiet()) return;
      find('undo');
      say('Undo has requested annual leave.');
      if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
        // Only move the artwork. The real target never evades a click.
        $('undoBtn').querySelector('svg')?.animate?.([{transform:'translateX(0)'},{transform:'translateX(14px)'},{transform:'translateX(-9px)'},{transform:'none'}],480);
      }
    },
    move(move, human) {
      glyph.hidden = true;
      if (quiet()) return;
      const ep = move.color === human && !move.flags.includes('e') && move.before.split(' ')[3] !== '-' &&
        new Chess(move.before).moves({verbose:true}).some(m => m.flags.includes('e'));
      const event = reaction(game.history({verbose:true}), human, ep);
      if (!event || used.has(event[0])) return;
      const [id, text] = event;
      used.add(id);
      const saved = get('reports',[]);
      const reports = Array.isArray(saved) ? saved : [];
      if (!reports.includes(text)) put('reports',[text,...reports].slice(0,40));
      find(id);
      if (id === 'cow' || id === 'rider') unlock(id);
      say(text);
    },
    finish(human, bot, won, lost) {
      const history = game.history({verbose:true});
      const mine = history.filter(m => m.color === human);
      const habits = get('habits');
      if (mine.length) put('habits', learn(habits && typeof habits === 'object' ? habits : {},mine));
      for (const id of resultBadges(history,won,lost,bot)) award(id);
      if (won && bot === 'abaddon') put('lastMate', mine.at(-1).san);
      const streak = lost ? get('losses',0)+1 : 0;
      put('losses',streak);
      message = '';
      if (streak >= 5 && !quiet()) {
        find('spiral');
        message = spiral[Math.min(streak-5,spiral.length-1)];
      }
      const disco = !won && !lost && game.board().flat().filter(Boolean).length === 2 && !quiet();
      $('overIcon').classList.toggle('disco',disco);
      if (disco) {
        find('dance');
        message = 'Just the two of us. The kings have booked a dance floor.';
      }
    },
    get message() { return message; },
  };
}
