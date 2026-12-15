# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Improving chess players (confirmed). They come to play a game against an opponent pitched at their level, see where the game turned through the post-game review, keep a daily tactics habit, and track progress through rated games and the leaderboard. Many sessions are short and on a phone (touch); longer games and reviews happen on a laptop (mouse and keyboard).

## Product Purpose

NAGS is a free chess site built around NAGS, an independent chess engine (Neuro-Adaptive Graph Search) that runs in the visitor's browser as WebAssembly. Visitors can:

- play NAGS at five casual levels or in rated games on a public leaderboard;
- review any finished game move by move, with accuracy and move grades;
- solve a shared daily puzzle and a set of 100 puzzles;
- take on NAGS Contracts: a normal game with one extra objective.

Success means players finish games, review them, and come back daily for the puzzle and the contract.

## Positioning

The whole package (confirmed): play, game review, daily puzzles and Contracts in one calm, fast, free place. It is powered by an engine built independently from scratch that runs on the player's own device, with no sign-up and no download. NAGS Contracts are original to NAGS: you can win the game and still fail the contract.

## Operating Context

- Mobile touch and desktop keyboard play are both first-class. The board supports tap, drag and full keyboard control.
- Hosted on GitHub Pages under the `/NAGS/` path prefix, so every URL is relative. The rated leaderboard is a separate Cloudflare Worker API.
- Guests keep training progress in their browser. Free profiles can sync it to D1, save games and share challenge links.

## Capabilities and Constraints

- Vanilla HTML, CSS and ES-module JavaScript with no framework and no build step. chess.js 1.0.0 is served locally from `web/vendor`.
- The WebAssembly engine (about 1.9 MB) loads only on the play page. The homepage, puzzles and challenges pages must never load the engine or `leaderboard.js`.
- `play.html` element ids and behaviour are a tested contract (`tests/wasm/*.mjs` slices `app.js`). Game, review, rated play, promotion, keyboard and touch input must keep working.
- **Bot levels:** Pawnstorm (~200), Rookie Rook (~600), Clubhouse Knight (~1000), Tournament Bishop (~1500) and NAGS Max. The numbers are estimates until they are calibrated. Max claims no Elo.
- **Rated levels:** Casual, Club, Expert and Master.
- **Contracts:** Promotion Clause, Bishop Pair Bond, Long Castle, Knight's Finish, Clean Sheet and Under 30, plus a daily contract that changes at 00:00 UTC.
- **Puzzles:** 100 from the Lichess CC0 database, with attribution and a source link for each puzzle. The daily puzzle changes at 00:00 UTC.
- **Not in this release; never advertise:** multiplayer, payments, Call Your Shot, Could You Have Saved My Game? and Switchboard.

## Brand Commitments

- **Name:** "NAGS" (Neuro-Adaptive Graph Search). Keep it (confirmed).
- **Logo:** the knight is the logo mark. Keep it (confirmed).
- **Pieces:** the board uses the classic piece set by Colin M.L. Burnett (CC BY-SA 3.0), with credit. Keep it (confirmed).
- **Colour:** the current lime accent was not kept, so the colours are open.
- **Names to keep:** the product names for the bots, contracts and rated levels.

## Evidence on Hand

Available:
- `web/data/puzzles.json`: 100 real, validated Lichess puzzles with ratings, themes and source links.
- `web/contracts.js`: six contracts with exact rules.
- `web/bots.js` and `docs/bot-calibration.md`: five bot presets and an internal relative-strength matrix. Each level beats the one below at 95–100%; this is not an Elo measurement.
- `README.md`: the engine's architecture (C++ PVS alpha-beta, NNUE, transposition table, Syzygy).
- `web/pieces/*.svg`: the piece set.

Absent, do not fabricate: testimonials, player counts, press, measured Elo for the bots, and performance benchmarks against other engines.

## Product Principles

1. Every game teaches: finishing a game leads straight into reviewing it.
2. A real game is always one tap away.
3. Honest strength: ratings are labelled as estimates and the engine's abilities are never inflated.
4. Keep play free and available to guests. Explain which data a profile syncs.
5. A daily rhythm: everyone shares the same puzzle and contract each UTC day.

## Accessibility & Inclusion

- Full keyboard play on the board and screen-reader square labels.
- Touch targets of at least 44 px.
- WCAG AA contrast.
- Respect `prefers-reduced-motion`.
