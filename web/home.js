import { restoreProgress, track } from './platform.js';
// Homepage: today's puzzle, playable on the homepage board, and today's contract.
// No engine and no rated code. Puzzle progress is shared with the puzzle page
// (nags.puzzles.*); the contract row only links to the casual contract game.
import { dailyContract } from './contracts.js';
import { CHESS_URL, createPuzzle, dailyPuzzle, utcDayKey, loadProgress, saveProgress, recordResult, safeStorage } from './puzzles.js';
import { createBoard } from './board-view.js';

const $ = (id) => document.getElementById(id);
const now = new Date();
const today = utcDayKey(now);
const storage = safeStorage(await restoreProgress());
let progress = loadProgress(storage);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const later = (fn, ms) => setTimeout(fn, reduceMotion ? 0 : ms);

// ---------------------------------------------------------------- today's contract
const contract = dailyContract(now);
const emblems = { promotion: 'P', 'bishop-pair': 'B', 'long-castle': 'R', 'knight-finish': 'N', 'clean-sheet': 'Q', 'under-30': 'K' };
$('contractPiece').src = 'pieces/w' + (emblems[contract.id] ?? 'N') + '.svg';
$('contractName').textContent = contract.title;
$('contractObjective').textContent = contract.objective ?? contract.brief;

// ---------------------------------------------------------------- today's puzzle
const status = $('puzzleStatus');
const turn = $('turnLabel');
const hintBtn = $('hintBtn');
const nextLink = $('puzzleNext');
const side = (c) => (c === 'w' ? 'White' : 'Black');
const say = (text, kind = '') => { status.textContent = text; status.dataset.kind = kind; };
const setTurn = (text, state = '') => { turn.textContent = text; turn.dataset.state = state; };
say("Setting up today's puzzle…", 'wait');
setTurn('');

// Solved, now or earlier today: "Puzzle solved" takes the turn line above the
// board and the Hint slot becomes the next action.
function showSolved(text, reveal = false) {
  hintBtn.hidden = true;
  nextLink.hidden = false;
  setTurn('Puzzle solved', 'solved');
  say(text, 'solved');
  // On a short phone the feedback row can sit just below the fold: bring it into
  // view after the winning move, without moving focus.
  const foot = nextLink.parentElement;
  if (reveal && foot.getBoundingClientRect().bottom > innerHeight) {
    foot.scrollIntoView({ block: 'end', behavior: reduceMotion ? 'auto' : 'smooth' });
  }
}

async function startPuzzle() {
  const [{ Chess }, data] = await Promise.all([
    import(CHESS_URL),
    fetch('data/puzzles.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
  ]);
  const p = dailyPuzzle(data.puzzles, now);
  const state = createPuzzle(Chess, p);
  const level = p.difficulty[0].toUpperCase() + p.difficulty.slice(1);
  $('puzzleMeta').textContent = `${level} · ${p.rating}`;

  let busy = 0;
  const board = createBoard($('dailyBoard'), {
    Chess, orientation: state.solver, label: "Today's puzzle", pieceBase: 'pieces/ceramic/', onMove,
  });
  board.setPosition(p.fen);

  if (progress.daily[today]) {
    const end = state.reveal();
    board.setPosition(state.fen(), end.at(-1));
    showSolved('Next one at 00:00 UTC.');
    return;
  }

  // The opponent's setup move plays as soon as the pieces are drawn (two frames,
  // so it can slide), and the board is live at once: no hold for presentation.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    board.playMove(state.start());
    board.setMovable(state.solver);
    hintBtn.disabled = false;
    setTurn(`${side(state.solver)} to move`);
    say('Your move. Find the best one.');
  }));

  function onMove(from, to, promotion) {
    if (busy || state.status !== 'solving') return;
    const before = state.fen();
    const r = state.play(from + to + (promotion ?? ''));
    if (r.result === 'illegal') return;
    board.setHint([]);
    if (r.result === 'wrong') {
      busy++;
      board.setMovable(null);
      board.playMove(r.move);
      board.flash([r.move.to], 'bad');
      say('Not quite. Try again.', 'bad');
      if (!progress.failed[p.id]) { progress.failed[p.id] = true; progress.streak = 0; saveProgress(progress, storage); }
      setTimeout(() => {
        busy--;
        board.setPosition(before, state.lastMove());
        board.setMovable(state.solver);
      }, 650);
      return;
    }
    board.playMove(r.move);
    board.flash([r.move.to], 'good');
    if (r.result === 'solved') {
      board.setMovable(null);
      track('puzzle');
      progress = recordResult(progress, p.id, { clean: !state.failed, dailyKey: today });
      saveProgress(progress, storage);
      showSolved(state.failed ? 'Solved with help. Next one at 00:00 UTC.' : 'Well played. Next one at 00:00 UTC.', true);
      return;
    }
    say('Correct. Keep going.');
    board.setMovable(null);
    busy++;
    later(() => {
      busy--;
      board.playMove(r.reply);
      board.setMovable(state.solver);
      say('Your move again.');
    }, 450);
  }

  hintBtn.onclick = () => {
    const sq = state.hint();
    if (!sq.length) return;
    board.setHint(sq);
    say(sq.length === 1 ? `Hint: move the piece on ${sq[0]}.` : `Hint: ${sq[0]} to ${sq[1]}.`);
  };
}

startPuzzle().catch((err) => {
  console.error(err);
  hintBtn.hidden = true;
  nextLink.hidden = false;
  nextLink.href = 'puzzles.html#daily';
  nextLink.firstChild.textContent = 'Open puzzles';
  setTurn('');
  say("Today's puzzle is unavailable right now.", 'bad');
});

// Keep the puzzle independent of optional canvas and image support.
import('./projection.js').then(({ projectKnight }) => projectKnight()).catch(console.warn);
