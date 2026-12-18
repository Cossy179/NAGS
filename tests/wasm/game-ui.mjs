// Regression coverage for the browser game: node tests/wasm/game-ui.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const read = (name) => readFileSync(new URL('../../web/' + name, import.meta.url), 'utf8');
const app = read('app.js');
const part = (from, to) => {
  const start = app.indexOf(from);
  const end = app.indexOf(to, start + from.length);
  assert.ok(start >= 0 && end > start, 'missing game UI section: ' + from);
  return app.slice(start, end);
};
const turn = () => new Promise(setImmediate);
const elements = () => {
  const nodes = new Map();
  return (id) => {
    if (!nodes.has(id)) nodes.set(id, { dataset: {}, classList: new Set() });
    const node = nodes.get(id);
    node.classList.remove = node.classList.delete;
    return node;
  };
};

// Reject a quick rematch, then serialize the next start behind the prior result.
const requests = [];
let rejectStart = true, finish;
const response = (status, data) => ({ ok: status < 400, status, json: async () => data });
const fetch = async (url) => {
  const path = new URL(url).pathname;
  requests.push(path);
  if (path.endsWith('/finish')) return new Promise((resolve) => { finish = resolve; });
  if (path.endsWith('/resign')) throw new Error('No network');
  return rejectStart ? response(429, { error: 'Slow down' }) : response(201, { id: 'game-1' });
};
const lbCode = read('leaderboard.js').replace(/^import .*$/m, "const API_URL = 'https://example.invalid';")
  .replace(/^export /gm, '');
const lb = runInNewContext(lbCode + '\n({ startRated, finishRated, resignRated, ratedInProgress })', {
  fetch, setTimeout: () => 1, clearTimeout() {},
  localStorage: { getItem: (key) => key === 'nags.player' ? '{"id":1,"key":"test"}' : null },
});
const notices = [];
const state = runInNewContext('let gameRated = true; let gameId = 0; let gameMs = 500; let human = "w";\n'
  + part('function beginRated()', '// ---------------------------------------------------------------- engine')
  + '\n({ beginRated, isRated: () => gameRated })', {
  levelKey: () => 'club', refresh() {},
  lb: { ...lb, toast: (message) => notices.push(message) },
});
state.beginRated();
await turn();
assert.equal(state.isRated(), false);
assert.match(notices[0], /now casual/);
assert.equal(lb.ratedInProgress(), false);

rejectStart = false;
lb.startRated('club', 'w');
await turn();
const save = lb.finishRated(['e2e4']);
lb.startRated('club', 'w');
await turn();
assert.equal(requests.at(-1), '/api/games/game-1/finish', 'do not start a rematch before the finish response');
finish(response(200, { result: 'win' }));
assert.equal((await save).points, 2);
await turn();
assert.equal(requests.at(-1), '/api/games');
assert.equal(await lb.resignRated(), false, 'failed resign must not claim success');

// A terminal game submits immediately, but its delayed dialog cannot touch a new board.
const $ = elements();
let timer;
const events = [];
const game = { isGameOver: () => true, isCheckmate: () => true, turn: () => 'b', history: () => ['#'] };
const gameCtx = runInNewContext('let gameId=0, gameRated=true, human="w", selected=null, resigned=false, plyTimes=[], plyStart=0, blurs=0, countedStart=false, gameBot=null, gameMs=500, contractParam=null, challenge=false;\n'
  + part('function afterMove', 'function maybeEngineMove')
  + part('async function showGameOver', "$('againBtn')")
  + '\n({ afterMove, showGameOver, reset: () => { gameId++; }, resign: () => { resigned=true; } })', {
  $, game, banter: { finish(){}, move(){} }, secrets: { active:false, clear(){}, move(){} }, recap(){},track(){},levelName:()=>"Club",performance: { now: () => 100 }, beginRated(){}, animateMove(){}, playSound(){}, refresh(){}, gameOver: () => true,
  pieceImg(){}, engineColor(){}, confetti(){}, uciMoves: () => ['mate'], contractUi: null, contractState(){},
  setTimeout: (fn) => { timer = fn; },
  lb: { finishRated: (moves, times, blurs) => { assert.equal(times[0], 100); assert.equal(blurs, 0); events.push(moves[0]); return Promise.resolve({ points: 2 }); } },
});
gameCtx.afterMove({ color: 'w' }, true);
assert.deepEqual(events, ['mate']);
gameCtx.reset();
timer();
assert.equal($('over').hidden, undefined, 'a stale dialog must not open');
gameCtx.resign();
await gameCtx.showGameOver(1, Promise.resolve(false));
assert.match($('overRated').textContent, /Could not confirm/);

// Promotion is not a capture, including when the promoted pawn later leaves the board.
const white = { color: 'w', type: 'q' };
const board = [[white]];
let history = [{ color: 'w', promotion: 'q' }];
const captures = runInNewContext(part('const VALUE', '// ---------------------------------------------------------------- state')
  + part('function renderCaptures', 'function renderGraph') + '\nrenderCaptures', {
  $, game: { board: () => board, history: () => history }, engineColor: () => 'b', human: 'w',
});
captures();
assert.doesNotMatch($('topCaps').innerHTML, /wP.svg/);
history = [...history, { color: 'b', captured: 'q' }];
board[0] = [];
captures();
assert.match($('topCaps').innerHTML, /wQ.svg/);

// A second pointer cannot end or overwrite the current drag.
const handlers = {};
const boardEl = {
  addEventListener: (type, handler) => { handlers[type] = handler; },
  setPointerCapture(){}, getBoundingClientRect: () => ({ left: 0, top: 0 }),
};
const pieces = new Map([['e2', $('e2')], ['d2', $('d2')]]);
$('e2').style = $('d2').style = {};
const ghost = { style: {} };
const picked = [];
runInNewContext('let drag=null, selected=null; const human="w";\n'
  + part("boardEl.addEventListener('pointerdown'", 'async function tryMove'), {
  boardEl, ghost, pieceEls: pieces, squareAt: (e) => e.square, select(){}, unlockAudio(){},
  game: { get: () => ({ color: 'w' }) }, canMove: () => true, isTarget: (_, to) => to === 'e4',
  squaresEl: { children: [] }, tryMove: (from, to) => { picked.push([from, to]); },
});
const pointer = (id, square, x = 0) => ({ pointerId: id, square, clientX: x, clientY: 0, preventDefault(){} });
handlers.pointerdown(pointer(1, 'e2'));
handlers.pointermove(pointer(1, 'e2', 10));
handlers.pointerdown(pointer(2, 'd2'));
handlers.pointerup(pointer(2, 'd2'));
assert.equal($('e2').classList.has('dragging'), true);
handlers.pointerup(pointer(1, 'e4'));
assert.equal($('e2').classList.has('dragging'), false);
assert.deepEqual(picked, [['e2', 'e4']]);

// Failed WebAssembly initialization takes the app out of its loading state.
let workerEvent;
runInNewContext(read('engine-worker.js'), {
  importScripts(){}, createNags: () => Promise.reject(new Error('Missing WASM')),
  postMessage: (data) => { workerEvent = data; }, onmessage: null,
});
await turn();
assert.equal(workerEvent.type, 'engine-error');
let worker;
class FakeWorker { constructor() { worker = this; } postMessage(){} terminate(){} }
const engine = runInNewContext('let engineFailed=false, ready=false, pending=[];\n'
  + part('let engine;', 'function onEngineLine') + '\n({ bootEngine })', {
  $, Worker: FakeWorker, setTimeout: () => 1, clearTimeout(){}, clearArrows(){}, refresh(){},
});
engine.bootEngine();
worker.onmessage({ data: workerEvent });
assert.equal($('enginePillText').textContent, 'Engine unavailable');
assert.equal($('loader').classList.has('gone'), true);
console.log('Rated-game and board regressions passed.');
