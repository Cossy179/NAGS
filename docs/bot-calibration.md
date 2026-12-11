# Casual bot calibration

The casual presets in `web/bots.js` carry **estimated** ratings (`~600 (est.)`).
They are not measured Elo, and Max is not a desktop-equivalent strength. This
document explains how the presets weaken the engine, the internal ordering
check that exists today, and the plan for turning estimates into measured
numbers.

## How a preset plays

Each engine move is one bounded search plus a controlled choice:

1. `searchPlan(bot)` → `setoption name MultiPV value N` and a `go` with
   `depth`/`nodes`/`movetime` limits (all three work in the WASM build; the
   first one reached stops the search).
2. The engine prints, per iteration, one line per candidate:
   `info depth 3 seldepth 3 multipv 2 score cp 33 nodes 767 nps 767 hashfull 0 time 0 pv d2d4 g8f6 g1f3`
   (`score mate N` for mates; `multipv` is printed only when MultiPV > 1).
   The caller keeps the latest line per `multipv` index and passes
   `[{rank, move: <first pv move>, cp | mate, capture?}]` to `pickMove`.
3. `pickMove` drops lines whose move is not legal in the current position,
   converts mates to large scores, removes candidates losing more than
   `maxLoss` cp versus the best, then samples with a softmax over cp loss at
   `temperature`. `randomMove` is the chance of a uniformly random legal move;
   `missCapture` is the chance captures (marked `capture: true`) are overlooked.
   All draws come from `makeRng(seed)`, so a seeded game replays identically
   (given the same engine output; movetime limits make engine output
   machine-dependent).

| id | name | label | MultiPV | depth | nodes | movetime | temp (cp) | maxLoss | random | missCapture |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| b200 | Pawnstorm | ~200 (est.) | 10 | 1 | 2000 | 200 | 300 | 1200 | 0.35 | 0.5 |
| b600 | Rookie Rook | ~600 (est.) | 8 | 2 | 5000 | 250 | 140 | 600 | 0.12 | 0.2 |
| b1000 | Clubhouse Knight | ~1000 (est.) | 6 | 3 | 20000 | 300 | 60 | 250 | 0.03 | 0 |
| b1500 | Tournament Bishop | ~1500 (est.) | 4 | 6 | 150000 | 600 | 18 | 90 | 0 | 0 |
| max | NAGS Max | Max | 1 | – | – | 2500 | rank 1 | – | 0 | 0 |

## Why depth alone is not a rating

A depth-limited engine is not a weak human. At depth 2 it still never hangs a
piece to a one-move threat it can see and plays a consistent, engine-like
style, then collapses to horizon effects in a way people don't. Depth also
means different things in different positions (quiescence, extensions, and
pruning make "depth 3" vary by orders of magnitude in nodes), and across
engines and versions, so a depth setting has no fixed Elo. Strength must be
measured as *results against anchored opponents*, and the human feel comes from
the selection layer (occasional inaccuracies, oversights), not the depth.

## Current internal check (ordering only)

`node tests/wasm/bots-strength.mjs build-wasm/nags.js` plays each adjacent
pair from 10 fixed openings × both colours (20 games/pair, fixed seeds;
games adjudicated as a win at ≥10 points material lead after ply 40, draw at
200 plies). Max uses 500 ms/move in this test (2500 ms in the browser). It
asserts the stronger preset scores ≥ 55%. This proves monotone ordering, not
ratings. Measured matrix (stronger preset's score):

| pair | W-D-L (stronger) | score |
| --- | --- | --- |
| b600 vs b200 | 19-0-1 | 95.0% |
| b1000 vs b600 | 20-0-0 | 100.0% |
| b1500 vs b1000 | 20-0-0 | 100.0% |
| max (500 ms) vs b1500 | 16-4-0 | 90.0% |

(2026-12-11, engine build-wasm/nags.js, total run ~5.5 min, almost all of it Max.)
The gaps are large, so adjacent presets are likely several hundred Elo apart;
whether those gaps match the labels is what the calibration plan below measures.

20 games give a 95% confidence interval of roughly ±20 percentage points, so
only large gaps are meaningful here.

## Calibration plan (to replace the estimates)

**Harness.** A small UCI adapter (`node adapter.mjs <botId> <seed>`) that reads
UCI on stdin, runs `nags.js` in Node, applies `searchPlan`/`pickMove` and
answers `bestmove`. Then any GUI-less runner can drive it:
[fastchess](https://github.com/Disservin/fastchess) or cutechess-cli, e.g.

```
fastchess -engine cmd=node args="adapter.mjs b1000 1" name=b1000 \
          -engine cmd=stockfish name=sf1350 option.UCI_LimitStrength=true option.UCI_Elo=1350 \
          -each tc=60+1 -openings file=UHO_4060_v2.epd format=epd order=random \
          -rounds 200 -games 2 -repeat -concurrency 4 -pgnout b1000.pgn
```

**Anchors.**
- ~1000 and above: Stockfish with `UCI_LimitStrength` + `UCI_Elo`
  (minimum 1320 in current Stockfish; its scale is calibrated to CCRL 40/4
  at 120 s+1 s, not to human online ratings — state which scale we report).
- Below ~1300: Maia nets (lc0 + maia-1100 … maia-1900 weights, `nodes 1`),
  which predict human moves at a given Lichess rating, plus a random-mover and
  a "captures-first" bot as floor anchors for ~200.
- Each preset plays two neighbouring anchors so its rating is interpolated, not
  extrapolated.

**Conditions.** Casual time control matching the browser (bots move in
< 1 s, Max in 2.5 s; give the anchor e.g. 60+1), balanced opening book
(UHO or 8-move book) with colour-reversed pairs, fixed seeds per game recorded
in the PGN, adjudication off or conservative (`-resign movecount=5 score=1000`,
`-draw movenumber=40 movecount=8 score=10`).

**Statistics.** Report Elo difference with 95% CI from pentanomial results
(fastchess prints it). Aim for ±50 Elo: ~400 game pairs per preset-anchor
match. To check a single target (e.g. "b1000 is within 100 of 1000") use SPRT
`elo0=-100 elo1=0 alpha=0.05 beta=0.05`. Re-run after any change to engine eval,
search or `bots.js` parameters, and record engine commit + preset hash.

**Publishing.** Only replace `~N (est.)` with a measured figure after a run,
named by its scale ("≈ 1050 vs Stockfish UCI_Elo anchors, ±45"). Max stays
"Max" with no number unless measured at the browser time control on typical
hardware.
