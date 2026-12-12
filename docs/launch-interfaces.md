# NAGS launch release: shared interfaces

Agreed before the four workstreams start. The lead owns every file not listed
under a workstream, in particular `web/app.js`, `web/play.html`, `web/style.css`,
`web/leaderboard.js`, `web/review.js`, `web/engine-worker.js`, CI and `worker/`.
Workstreams must not edit files they do not own; ask the lead for a hook instead.

## Site layout (GitHub Pages, served under `/NAGS/`)

All links and asset URLs are **relative** (`play.html`, `pieces/wK.svg`), never
`/play.html`, so they work under `/NAGS/` and from a local static server.

| URL | Page | Owner |
| --- | --- | --- |
| `./` (`index.html`) | Homepage, no engine | Agent 1 |
| `play.html` | Existing game + review (moved from `index.html`) | Lead |
| `play.html?bot=<id>` | Play a casual bot preset | Lead (wires Agent 2) |
| `play.html?contract=<id>` / `?contract=daily` | Contract game | Lead (wires Agent 4) |
| `puzzles.html`, `puzzles.html#daily`, `puzzles.html#<puzzleId>` | Puzzles | Agent 3 |
| `challenges.html` | Contract list + daily contract | Agent 4 |
| `admin.html` | Unchanged | Lead |

Old `index.html?…`/`#…` links: the homepage forwards any query string or hash
it does not understand to `play.html` with the same query/hash.

Stylesheets. `DESIGN.md` is now the After Hours homepage specification. The
homepage is its working preview: `index.html` links only `web/hours.css`
(standalone: tokens, Archivo and Newsreader, masthead, hero, board) and draws the
puzzle with the ceramic pieces in `pieces/ceramic/`. Its masthead is
`<nav class="site-nav" aria-label="Main">` holding the serif wordmark link to
`./` (with `aria-current="page"`) and the Play, Puzzles and Contracts links.

Until the homepage is approved, the other pages keep the earlier shared kit:
they link `web/kit.css` first (tokens, Archivo, the header, tiles, plates, the
board and the footer), and their page stylesheets (`style.css`, `puzzles.css`,
`contracts.css`) only arrange those parts. That kit is the superseded club-board
look: fix bugs in it, but do not extend it. After approval, After Hours rolls out
to Play, Puzzles and Contracts. Their header markup today:

```html
<a class="skip-link" href="#main">Skip to content</a>
<header class="mast">
  <a class="mast-brand" href="./" aria-label="NAGS home">
    <span class="mast-mark"><img src="pieces/wN.svg" alt="" width="36" height="36"></span>
    <span><span class="mast-name">NAGS</span><span class="mast-sub">Neuro-Adaptive Graph Search</span></span>
  </a>
  <nav class="site-nav" aria-label="Main">
    <a href="./">Home</a><a href="play.html">Play</a><a href="puzzles.html">Puzzles</a><a href="challenges.html">Challenges</a>
  </nav>
</header>
```
Mark the current page with `aria-current="page"`.

## Shared code everyone may import (read only)

- chess.js: `import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.0.0/dist/esm/chess.js'`
  (same pinned URL as `app.js`). Pure modules that need chess.js take a `Chess`
  class or instance as an argument so Node tests can inject one
  (`npm i chess.js@1.0.0` in a scratch dir for tests; tests load it from
  `tests/wasm/node_modules` if present, otherwise skip with a clear message — see below).
- Pieces: `pieces/{w,b}{K,Q,R,B,N,P}.svg` (the homepage passes
  `pieceBase: 'pieces/ceramic/'` to `createBoard` for the ceramic glaze of the
  same drawings). Board CSS classes from `kit.css` (and `hours.css` on the homepage):
  `.board`, `.squares`, `.sq`, `.sq.d`, `.pc`, `.sel`, `.tgt`, `.cap`, `.last`, `.check`.
  Wrap a board in `.rail` to print the coordinates on the mat around it; both
  board renderers emit `.coord` spans for all four sides.
- localStorage keys are prefixed `nags.`; each workstream uses its own sub-prefix:
  `nags.puzzles.*`, `nags.contracts.*`, `nags.bot` (lead). Never touch `nags.player`,
  `nags.ms`, `nags.rated` or other existing keys.

## Agent 2: `web/bots.js` (pure, no DOM, no chess.js import)

```js
export const BOTS = [ // ordered weakest → strongest; frozen objects
  { id: 'b200', name: 'Pawnstorm', elo: 200, label: '~200 (est.)', ... },
  ..., { id: 'max', name: 'NAGS Max', elo: null, label: 'Max', ... } ];
export const DEFAULT_BOT = 'b1000';
export function botById(id) // → preset or undefined
// UCI to send for one engine move of this preset (before `position …`):
export function searchPlan(bot) // → { setoptions: ['setoption name MultiPV value 4', ...], go: 'go depth 3 movetime 300' }
// Choose the move to play. `lines`: MultiPV results [{ rank, move: 'e2e4', cp } | { rank, move, mate }],
// scores from the side to move. `legal`: all legal UCI moves in the position.
// `rng`: () => [0,1). Must always return a member of `legal` (or null if legal is empty).
export function pickMove(bot, lines, legal, rng)
export function makeRng(seed) // deterministic PRNG, so a game's choices are reproducible
```
The lead sends `setoption name MultiPV value 1` before every non-bot search
(review, hint, rated levels), so weakening never leaks into analysis.

## Agent 3: puzzles (`web/puzzles.html`, `web/puzzles.js`, `web/puzzles.css`,
`web/board-view.js`, `web/data/puzzles.json`, `tools/build_puzzles.py`, `tests/wasm/puzzles.mjs`)

- `board-view.js` is a small reusable board renderer (same classes/pieces as the play
  board, tap/drag/keyboard, promotion picker) usable by puzzles. It must not import `app.js`.
- No engine and no `leaderboard.js` import on the puzzle page.

## Agent 4: contracts (`web/contracts.js`, `web/contract-ui.js`, `web/contracts.css`,
`web/challenges.html`, `tests/wasm/contracts.mjs`)

```js
// contracts.js — pure, no DOM
export const CONTRACTS = [{ id, title, brief, rules: [..], ... }] // six
export function contractById(id)
export function dailyContract(date = new Date()) // UTC-day rotation → contract
// moves: chess.js verbose history (game.history({verbose:true})) for the whole game.
// human: 'w'|'b'. result: null while playing, else 'win'|'loss'|'draw' for the human.
// fen: current position FEN.
export function evaluate(contract, { moves, human, result, fen }) // → { state: 'open'|'met'|'failed'|'success', progress: string, reason: string }
// 'met' = objective requirements satisfied so far but the game isn't won yet.
export function loadCompletions(storage = localStorage) / recordCompletion(id, dayKey, storage)
```
```js
// contract-ui.js — DOM, imported by app.js only when ?contract= is present
export function mountContract(rootEl, contract) // renders the briefing card into rootEl
  // returns { update({ moves, human, result, fen }), showResult({ moves, human, result, fen }) → { html }, destroy() }
```
`app.js` (lead) adds `<div id="contract"></div>` in the side panel, calls
`update` after every move/undo/new game and `showResult` at game over, and
appends the returned html to the game-over sheet. Contract games are always casual
(rated off, no leaderboard call). The standard result text is never changed.

## Tests

Each workstream adds `tests/wasm/<name>.mjs` runnable with plain `node` and
exiting non-zero on failure. Tests needing chess.js import it via
`tests/wasm/chess-loader.mjs` (lead provides: resolves `chess.js` from
`tests/wasm/node_modules` (`cd tests/wasm && npm i --no-save chess.js@1.0.0`)).
