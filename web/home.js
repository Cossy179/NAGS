// Homepage: today's puzzle, playable on the homepage board; today's contract; the
// visitor's own record. No engine and no rated code: progress is shared with the
// puzzle page (nags.puzzles.*) and the contracts page (nags.contracts.*).
import { dailyContract, loadCompletions } from './contracts.js';
import { CHESS_URL, createPuzzle, dailyPuzzle, utcDayKey, loadProgress, saveProgress, recordResult, safeStorage } from './puzzles.js';
import { createBoard } from './board-view.js';

const $ = (id) => document.getElementById(id);
const now = new Date();
const today = utcDayKey(now);
const storage = safeStorage();
let progress = loadProgress(storage);

// ---------------------------------------------------------------- date and record
$('todayDate').textContent = new Intl.DateTimeFormat('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' }).format(now);

function renderRecord() {
  const done = loadCompletions();
  $('recStreak').textContent = progress.streak;
  $('recSolved').textContent = Object.keys(progress.solved).length;
  $('recContracts').textContent = Object.values(done.contracts).filter((c) => c.count > 0).length;
}
renderRecord();

// ---------------------------------------------------------------- today's contract
const contract = dailyContract(now);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
$('contractName').textContent = contract.title;
$('contractLinkName').textContent = `: ${contract.title}`;
$('contractBrief').textContent = contract.brief;
$('contractRules').innerHTML = contract.rules.map((r) => `<li>${esc(r)}</li>`).join('');
function untilMidnight() {
  const next = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1);
  const mins = Math.max(1, Math.round((next - Date.now()) / 60000));
  return mins >= 60 ? `${Math.floor(mins / 60)} h ${mins % 60} min` : `${mins} min`;
}
const times = loadCompletions().contracts[contract.id]?.count ?? 0;
$('contractMeta').textContent = `Next contract in ${untilMidnight()} · casual, never rated`
  + (times ? ` · you've completed it ${times === 1 ? 'once' : `${times} times`}` : '');

// ---------------------------------------------------------------- today's puzzle
const status = $('puzzleStatus');
const hintBtn = $('hintBtn');
const side = (c) => (c === 'w' ? 'White' : 'Black');
const say = (text, kind = '') => { status.textContent = text; status.dataset.kind = kind; };

async function startPuzzle() {
  const [{ Chess }, data] = await Promise.all([
    import(CHESS_URL),
    fetch('data/puzzles.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
  ]);
  const p = dailyPuzzle(data.puzzles, now);
  const state = createPuzzle(Chess, p);
  const level = p.difficulty[0].toUpperCase() + p.difficulty.slice(1);
  $('puzzleMeta').textContent = ` · ${level} · ${p.rating}`;

  let busy = 0;
  const board = createBoard($('dailyBoard'), { Chess, orientation: state.solver, label: "Today's puzzle board", onMove });
  board.setPosition(p.fen);
  const pieces = $('dailyBoard').querySelector('.pieces');
  pieces?.classList.add('fadein');
  setTimeout(() => pieces?.classList.remove('fadein'), 900);

  if (progress.daily[today]) {
    const end = state.reveal();
    board.setPosition(state.fen(), end.at(-1));
    say(`Solved today. A new puzzle arrives at 00:00 UTC.`, 'good');
    return;
  }

  setTimeout(() => {
    board.playMove(state.start());
    board.setMovable(state.solver);
    hintBtn.disabled = false;
    say(`${side(state.solver)} to play. Your move.`);
  }, 700);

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
      if (!progress.failed[p.id]) { progress.failed[p.id] = true; progress.streak = 0; saveProgress(progress, storage); renderRecord(); }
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
      hintBtn.disabled = true;
      progress = recordResult(progress, p.id, { clean: !state.failed, dailyKey: today });
      saveProgress(progress, storage);
      renderRecord();
      say(state.failed ? 'Solved, with help. Same time tomorrow?' : 'Solved. Well played.', 'good');
      return;
    }
    say('Correct. Keep going.', 'good');
    board.setMovable(null);
    busy++;
    setTimeout(() => {
      busy--;
      board.playMove(r.reply);
      board.setMovable(state.solver);
      say(`${side(state.solver)} to play. Your move.`);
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
  say("Today's puzzle didn't load. Open the daily puzzle page instead.", 'bad');
});
