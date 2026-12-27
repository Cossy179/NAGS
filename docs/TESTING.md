# Testing engine changes

Strength changes are only real if a statistically sound match says so. Many
plausible improvements (a new pruning rule, an evaluation tweak) lose Elo in
practice, so every functional change goes through the steps below before it
is merged.

## 1. Correctness: `ctest` and `pytest`

```bash
(cd build && ctest -C Release --output-on-failure)
python -m pytest -q
```

These check move generation (perft), hashing, search results on known
positions, UCI behaviour, the Python services, the training pipeline and the
match runner's statistics.

On the Windows PC (2026-10-23, `0291007`): all 49 `ctest` tests pass; in
`pytest`, two tests failed for Windows reasons (`test_sprt.py::
test_engine_paths_stay_whole`, whose own file name had a backslash, and
`test_ladder.py::test_anchor_and_rate`, because `tools/ladder.py` split
engine paths with POSIX rules: both fixed since, not yet rerun on Windows)
and the GNN tests need `torch_geometric`; see "Known issues on Windows" in
`docs/NNUE.md`.

## 2. Fingerprint: `bench`

```bash
build/nags_enhanced bench        # or: echo bench | build/nags_enhanced
```

`bench` searches a fixed set of 32 positions (`src/Bench.h`) to a fixed depth,
single-threaded and from a clean state. It prints the total node count and the
speed:

```
Nodes searched  : 12213087
Nodes/second    : 2081657
```

The node count is a fingerprint of search behaviour, and it is deterministic
(a `ctest` checks this).

* A **non-functional change** (refactor, speed-up) must leave the node count
  unchanged. Only nodes/second should move.
* A **functional change** changes it. Put the new value at the end of the
  commit message as `Bench: <nodes>` (the convention Stockfish and most
  engines use), so any build can be checked against its commit.

Default depths: `nags_basic` and `nags_fast` 8, `nags_enhanced` 10, `nags` 9
(`nags` benches with the heuristic evaluator and without the Python
services). They were raised from 6/6/7/7 once pruning made those runs take
well under a second, and so that features that only act at higher depths
(singular extensions) show up in the fingerprint. Fingerprints at the time
of writing:

| Engine | Bench nodes |
|--------|-------------|
| `nags_basic` | 1417097 |
| `nags_fast` | 1337849 |
| `nags_enhanced` | 1509779 |
| `nags` | 1509779 |

When search improvements make a run much faster, raise the depth (in the
engine's `main` file) and record the new fingerprints. `bench` always
searches with the default hash size (64 MB), whatever `Hash` is set to.

For a non-functional change, also check that `nags_datagen` still writes
the same games: with `--threads 1` and a fixed `--seed` its output must be
byte-identical to the previous build's (bench covers the search, this also
covers move generation order and the opening playouts).

### Where the time goes

* `nags_enhanced speedtest` (or the UCI command `speedtest`): nanoseconds
  per operation for move generation, legality checks, make/unmake, SEE,
  evaluation (output layer only, and incremental after a move),
  accumulator refreshes and TT probes, on 787 positions.
* A build with `-DNAGS_STATS=ON` counts what the search does (TT hit and
  cutoff rates, node types, cutoffs by move number and by picker stage,
  each pruning and reduction rule) and `bench` prints it. The counters are
  compiled out otherwise.
* `nags` reports MCTS simulations per second and the round trips to
  `rpc_server.py` (count, failures, total/mean/maximum wait, positions and
  positions per request, evaluation-cache hits, virtual-loss collisions)
  in its `info string nags` line.
* `tools/gnn_bench.py --backends legacy,torch,onnx`: the GNN serving paths
  (graph construction and network separately), each checked against the
  legacy outputs (`max_dp`, `max_dv`); `--device cuda --providers
  tensorrt,cuda,cpu` for the GPU. Speed and results of the inference path
  are in docs/ARCHITECTURE.md ("Neural inference").
* `tools/e2e_bench.py`: the same end to end, as the engine sees it. For each
  serving configuration (backend, providers, fp16, `NNBatch`, `NNPipeline`,
  `NNGraphs`) it starts one `rpc_server.py` and lets `nags` search the same
  positions for the same time with its MCTS arm on, and reports MCTS
  simulations per second, positions the server evaluated per second, the
  round trip and positions per request, and the alpha-beta arm's depth and
  speed (what the server's CPU use costs it). `--preset gpu --device cuda`
  is the RTX 3060 run: the old path, the torch backend with and without
  batching, pipelining and engine-built graphs, fp16, ONNX CUDA and
  TensorRT. A provider that is not installed is reported as failed and the
  rest still run. On this repository's 4-core CPU VM (`--preset cpu`, the
  distilled stand-in network, 8 positions, 1 s a search):

  | Configuration | Sims/s | Round trip | Alpha-beta |
  |---|---:|---:|---|
  | `legacy`, `NNBatch` 1 (the original path) | 154 | 6.6 ms | depth 16.9, 1.85M nodes/s |
  | `torch`, `NNBatch` 1 | 205 (1.3×) | 5.0 ms | 16.9 |
  | `torch`, `NNBatch` 8 | 274 (1.8×) | 28.5 ms, 7.7 positions | 16.9 |
  | the same with `NNGraphs` | 318 (2.1×) | 24.5 ms | 17.0 |
  | `onnx` (CPU provider), `NNBatch` 8, `NNGraphs` | 314 (2.0×) | 24.8 ms | 17.1 |

  Engine-built graphs gain 16% here, twice what the server-side timing
  suggested: the server's Python graph building also delayed the next
  request. On the GPU the network's share shrinks, so batching and the
  graphs should matter more; that is what the GPU run is for.
* `tools/search_benefit.py`: what more search buys, per decision. Each
  sample position is searched with node budgets N, 2N, 4N, ... and each
  chosen move is scored by a deep reference search; it reports how often
  each budget's move differs from the reference's, the value it loses, and
  how often doubling the budget changes the move. Time-management changes
  (and any learned time allocation) should be judged on this per-move
  measure and then by SPRT, not by game results credited to every move of
  a game.

### Mistakes by cause (`tools/mistakes.py`)

`collect` lets NAGS choose a move with N nodes in sample positions
(positions of real games from a PGN file, a jsonl file's `fen` fields, or
an EPD file after random plies) and has a deeper reference (another engine,
or NAGS with `--ref-nodes`) score that move and its own best move, each by
searching the position after it (NAGS ignores `go searchmoves`, so no tool
may rely on it). A loss of at least `--threshold` is a mistake, classified
by what fixes it: **time** (NAGS with 4N or 16N finds a move within half the
threshold), **selectivity** (NAGS, searching the positions after both moves
with N nodes each, values the reference's move higher: ordering, pruning or
reductions at the root kept it from searching that move as deeply), or
**evaluation** (neither). `reclassify` recomputes NAGS's side of stored rows.
`summary` counts the classes by phase and by the reference move's kind and
writes the mistakes as an EPD suite (`bm` = the reference's move) for
`tools/suite.py run`. The census and what it decides are in
`docs/STRENGTH_PLAN.md`, item 8.

### Decisions: where more search pays (`tools/decision_data.py`)

The per-decision measurement behind time management. `collect` searches
sample positions (random plies after the openings, or with `--openings
games.pgn` the positions of real games) at node budgets N, 2N, 4N, ... and stores, for each
budget, the move, the value it loses against a deep reference search, and
what the search knew when it stopped (best-move changes and stability,
score and its swings, depth, legal moves, check, material). `fit` learns
P(twice the budget changes the move | those features) with a regularised
logistic model and reports held-out log-loss and AUC against the base
rate. `policy` evaluates allocations offline: since every budget was
played in every position, the result of any rule that gives some positions
4N and others N (the same nodes as 2N everywhere) is known exactly, next
to random allocation and the best allocation in hindsight. A rule that
does well there is a candidate for the engine's soft limit, and then for an
SPRT; this replaces game results credited to every move as the signal for
learning how to spend time.

First measurement (2026-10-19, `nags_enhanced` on the head, bench 1399785):
599 positions (two seeds of 300, `nags_balanced.epd` after random plies),
N = 20,000 nodes, budgets N to 8N, reference 64N. Twice the budget changed
the move in 10.3% of the decisions. Held-out (a quarter of the positions):
log-loss 0.263 against 0.351 for the base rate, AUC 0.859. The weights per
standard deviation say where more search pays: not after many stable
iterations (−1.50, by far the strongest), after a score drop (+0.34), not
in check (−0.41, few choices), more depth (+0.23) and, less expected, fewer
legal moves (−0.23 per standard deviation of the count); the score itself,
its swing and the material matter little. Mean loss against the reference at the same nodes as 2N
everywhere:

| Allocation | Mean loss (cp) |
|---|---:|
| 2N everywhere | 5.7 |
| N or 4N at random (a third get 4N) | 4.5 |
| N or 4N by the engine's own rule (best-move stability and score drop) | 3.5 |
| N or 4N by the model | 3.5 |
| N or 4N by stability alone, not capped at 4 iterations | 3.3 |
| N or 4N in hindsight | 2.1 |

(The random row first read 4.3: every position was given the same random
number, so "random" was the first third of the file. The engine's rule was
added to `policy` on 2026-10-23.)

The model does no better than the rule the engine already uses: its
strongest inputs are the ones the soft limit already scales by (best-move
stability, score drops), and on these positions they carry all of its
advantage over random allocation. That more search pays unevenly (random
N/4N beats 2N everywhere) is the case for spending time by position at
all. These are shallow budgets (20k-160k nodes) on opening positions (31-32
pieces); the measurement on positions of real games is below.

Second measurement (2026-10-23, `nags_enhanced` at `24dc875`, bench
1466858): 1,026 positions of 5,100 games at 3+0.03 between builds of
`main` (`--openings games.pgn`; pieces: quartiles 12, 20, 26), N = 40,000
nodes, budgets N to 16N (to 640k nodes, about a 10+0.1 move), reference
64N. Twice the budget changed the move in 24.7% of the decisions (10.3% in
the openings). A fit on what the engine knows at the end of an iteration
(`--features best_changes,stable_iterations,score_abs,score_drop,score_swing,legal_moves,in_check,pieces`,
stable iterations capped at 10; depth left out, as it did not help on
held-out decisions): log-loss 0.506 against 0.583, AUC 0.748; per standard
deviation, stable iterations −0.85, pieces −0.35, score swing −0.35, legal
moves −0.23, score drop +0.22, best-move changes +0.19, check −0.17. Mean
loss in cp, the model fitted on one half of the positions and scored on
the other:

| Allocation | N or 4N | 2N or 8N | 4N or 16N |
|---|---:|---:|---:|
| 2kN everywhere | 11.5 | 9.1 | 7.4 |
| kN or 4kN at random | 13.2 | 10.2 | 8.5 |
| kN or 4kN by the engine's rule | 11.9 | 9.1 | 5.9 |
| kN or 4kN by the model | 10.5 | 9.0 | 7.9 |
| model minus engine's rule (95%) | −1.5 ± 2.4 | −0.1 ± 1.2 | +2.1 ± 2.3 |
| kN or 4kN in hindsight | 4.0 | 4.5 | 2.3 |

On positions of games the model is no better than the engine's rule
either, and allocating at random is worse than not allocating at all. The
room is real (hindsight halves the loss), but these features do not find
it. The rule from this fit (`exp/time-model`, UCI option `TimeModel`, off
by default; its level set so that it spends the old rule's time a move)
was SPRT-tested regardless, since offline scoring cannot see how a rule
moves time between the moves of a game: at 3+0.03, SPRT [0, 10], `TimeModel`
on against off in the same binary, H0 after 978 games, −12.1 ± 14.8
(+227 =490 −261); at 10+0.1, the same SPRT: H0 after 1070 games, −5.5 ±
11.5 (+204 =645 −221). The offline result held in play at both controls:
the rule stays off by default on its branch, not merged. The stability
and score-drop rule the engine has is as good a use of these signals as
this data can find; a better allocation needs other inputs.

## 3. Strength: SPRT matches with `tools/sprt.py`

Build the baseline (for example the `main` branch) into a separate directory,
then play the candidate against it:

```bash
git worktree add /tmp/base main && cmake -S /tmp/base -B /tmp/base/build -DCMAKE_BUILD_TYPE=Release \
  && cmake --build /tmp/base/build --target nags_enhanced

python tools/sprt.py --engine build/nags_enhanced --engine /tmp/base/build/nags_enhanced \
    --tc 8+0.08 --openings tools/openings/nags_balanced.epd \
    --concurrency 3 --sprt 0 5 --pgnout stc.pgn
```

How the runner works:

* Each opening is played twice with colours reversed.
* Results are scored per game pair (the pentanomial model).
* The match stops when the generalised SPRT accepts H0 or H1. The
  log-likelihood ratio uses maximum-likelihood distributions constrained to
  each hypothesis, as fishtest does.
* Exit status: 0 = H1 accepted (the change is good), 1 = H0 accepted, 2 =
  game limit reached without a decision, 3 = invalid or failed (no decision),
  4 = interrupted (Ctrl-C) before a decision or the game limit. (Before
  2026-10-24 23:40 UTC an interrupted SPRT printed "SPRT inconclusive: maximum number
  of games reached" and exited 2, so `run_round.py` took it for a finished
  match and did not resume it; it now says "Match interrupted after N games".)
* An interrupted match continues with `--resume <its output>` (same engines,
  settings and `--seed`): the counts are restored from the last status line
  and play goes on with the next opening pair. A log with a fingerprint but
  no status line yet (stopped in its first seconds) resumes at zero games;
  a log with neither (missing, empty, a launch that failed) starts the
  match; an SPRT the log shows decided reports its decision without
  playing on. So a command that names its own log with `--resume` can
  simply be run again after any stop.
* An earlier match's games are never overwritten: a `--pgnout` file that
  already holds games is refused (exit 3, before any engine starts) unless
  `--resume` continues that match, which adds to it. (Before, a rerun
  without `--resume` emptied it.) `funnel.py` and `hybrid_eval.py` resume
  any stage whose log has a fingerprint.
* Before the first game each engine is started once (a preflight): the UCI
  handshake, every option known and set without a complaint (an `EvalFile`
  the engine cannot load fails here), `isready`, and a legal move from a
  one-ply search. One `Fingerprint:` line then records both engines (the
  SHA-256 of their files, their `id name`, options and the network each
  reports loading), the openings file's SHA-256 and the settings. `--resume`
  refuses a log whose fingerprint differs (other binaries, networks,
  openings or limits; the game cap and concurrency may change), unless
  `--force-resume`.
* A failed launch is not a game. An engine that cannot be started, at the
  preflight or when it is restarted after a crash, makes the match invalid:
  exit status 3, `Match invalid` and no decision. (Before this, every game of
  a Windows match whose engine path had been split wrongly was scored as a
  crash, the pairs of crashes looked like a tie, and H0 was accepted.)
  An engine that crashes, hangs, plays an illegal move or loses on time
  during a game loses that game, and a `Forfeits:` line after `Endings:`
  counts them per engine. `tools/calibrate.py` and `tools/ladder.py` run the
  same preflight before their matches.

A Monte-Carlo simulation of 1,000 SPRTs per setting (bounds [0, 20],
α = β = 0.05) confirms the advertised error rates:

| True Elo | H1 accepted |
|----------|-------------|
| 0 | 4.5% |
| +10 (midpoint) | 50.5% |
| +20 | 94.5% |

A smaller version of this simulation runs in the test suite.

**Which bounds to use** (logistic Elo, α = β = 0.05):

| Change | Bounds | Meaning |
|--------|--------|---------|
| New feature / tweak | `--sprt 0 5` | accept only if likely to gain Elo |
| Simplification / removal | `--sprt -5 0` | accept if it does not lose Elo |
| Large expected gain (early development) | `--sprt 0 10` | faster decisions while gains are big |
| Very large expected gain (e.g. a new subsystem) | `--sprt 0 30` | quick yes/no for big jumps |

**Narrow bounds need many games, however lopsided the match.** H0 and H1
differ by Δs in expected score (Δs ≈ 0.0072 for 5 Elo, 0.0144 for 10 Elo).
Each game pair can raise the exact log-likelihood ratio by at most about
2·Δs. So reaching the acceptance bound of 2.94 takes at least about
2.94 / (2·Δs) pairs, even when one engine wins almost every game:

| Bounds | Minimum games to accept H1 |
|--------|----------------------------|
| `[0, 5]` | ~410 |
| `[0, 10]` | ~205 |
| `[0, 30]` | ~70 |

This is the test working correctly: a handful of games cannot distinguish
"+0 Elo" from "+10 Elo". It is also why narrow bounds are reserved for
small, mature changes, while early development uses wider ones.

**Time controls.** Test at a short time control first (STC, e.g. `8+0.08`).
For changes that pass STC and touch search scaling (pruning, extensions,
time management), confirm at a long time control (LTC, e.g. `40+0.4`). Keep
`--concurrency` at or below the number of physical cores minus one, otherwise
the engines steal time from each other and the results drift.

**Other options.**
* `--nodes N`, `--depth N`, `--movetime S`: fixed limits instead of a clock.
* `--option NAME=VALUE`: UCI options for both engines (`--option1` /
  `--option2` for one engine).
* `--draw-adjudication 40 8 10`, `--resign-adjudication 4 1000`: shorter
  games.
* `--games N`: run a fixed-length match without `--sprt`.

**Openings.** `tools/openings/nags_balanced.epd` holds 500 positions made by
`tools/make_openings.py` from random 6-10 ply playouts, kept only if
`nags_enhanced` evaluates them within ±60 cp at depth 7. They are varied and
roughly balanced, but some look odd. For serious testing, generate a set from
strong games:

```bash
python tools/make_openings.py --engine build/nags_enhanced --pgn AJ-CORR-PGN-000.pgn \
    --count 2000 --min-plies 8 --max-plies 12 --out tools/openings/corr_balanced.epd
```

(run `git lfs pull` first to fetch the PGN), or use an established book.
Both EPD and PGN openings work with `--openings`.

**The funnel** (`tools/funnel.py`) runs one candidate through the
programme's usual stages, fixed before the first game. `--kind feature`
(the default) is [0, 10] at 3+0.03 with an 8000-game cap, then, only after
H1, [−5, 0] at 10+0.1 with a 6000-game cap. `--kind fix` is one [−5, 0] at
3+0.03 with a 6000-game cap. `--stage NAME,LIMIT,ELO0,ELO1,GAMES` gives
other stages.

```bash
python tools/funnel.py --name capture-history --candidate ../cand/build/nags_enhanced \
    --base build/nags_enhanced --dir results/capture-history --concurrency 3
```

Before any game it writes `<dir>/plan.json` with the stages, both binaries
(SHA-256 and bench node count), the openings' SHA-256 and the seed. Running
the same command again continues: a finished stage is reused and a stopped
one is resumed from its log. Other stages, binaries, openings or a seed in
the same directory are refused, so a cap can't be raised after the results
come in. The same binary as the base is refused. A candidate with the base's
bench is still played: bench searches to a fixed depth, so time management
changes and fixes for positions bench doesn't reach leave it unchanged (a
pure speed change needs no games). Each stage's decision is read from its
log, never from the exit status alone; a match that stops without one
(Ctrl-C, a crash, a kill, even in the middle of writing a status line) is
resumed by the next run. An invalid match stops the funnel without a result.
The exit status is 0 if it passed every stage, 1 if rejected, 2 if undecided
at a cap, 3 if invalid or refused, 4 if stopped before a decision.
`result.json` keeps each stage's counts and its `Forfeits:` line (time
losses, crashes, illegal moves). It ends with one strength-log row per stage
played, ready for the table below.

**Tuning search parameters** (`tools/spsa.py`). The search's tunable
constants are listed in `src/Tune.h` with their defaults and ranges. In a
normal build they are compile-time constants, so the search and its bench
are unchanged. A tuning build (`cmake -B build-tune -DNAGS_TUNE=ON`) makes
them UCI spin options; its search is slightly slower, since the reduction
table is computed per call, so it is used only for tuning. With defaults it
benches exactly like the normal build (1528850), and changing one changes
it (RfpMargin=100: 1671936).

```bash
python tools/spsa.py --engine build-tune/nags_enhanced --params RfpMargin FutilityMargin \
    --iterations 2000 --pairs 4 --tc 3+0.03 --concurrency 3 --state runs/spsa_rfp_fut.json
```

Each iteration plays `--pairs` game pairs between the parameters perturbed
up and down (independent random signs) and moves them by fishtest's
schedule (c_end a twentieth of the range, r_end 0.002 unless given). The
budget, parameters, engine, time control and openings are fixed in the
state file before the first game: the same command continues a stopped run
and other settings are refused. The result is not a decision. The tuned
values are tested against the defaults by SPRT in the same tuning build
(equal speed), and only then copied into `src/Tune.h`, where the change
needs its normal-build SPRT like any functional change. On the 4-core VM,
2000 iterations of 4 pairs at 3+0.03 are about 16,000 games, roughly 14
hours, for two or three parameters at a time.

**Other runners.** For very fast time controls or big matches, a dedicated
C++ runner has lower overhead, for example
[fastchess](https://github.com/Disservin/fastchess) (`-each tc=8+0.08 -openings
file=... format=epd -games 2 -repeat -sprt elo0=0 elo1=5 alpha=0.05 beta=0.05`)
or cutechess-cli. OpenBench can distribute SPRTs over several machines; the
`bench` output above follows the format it expects.

## 4. Absolute rating: `tools/calibrate.py`

```bash
python tools/calibrate.py --engine build/nags_enhanced --levels 1500 1800 2100 \
    --games 100 --tc 10+0.1 --concurrency 3
```

This plays a fixed match against Stockfish at several `UCI_LimitStrength` /
`UCI_Elo` levels (`apt install stockfish` provides Stockfish 16) and
combines the results into one rating estimate. Stockfish documents its
`UCI_Elo` scale as calibrated at 60+0.6 and anchored to the CCRL 40/4 list.
Results at faster time controls, and engines that scale differently with
time, make this a rough number, which is still useful for tracking progress
over months.

### Results

| Date | Build | Combined estimate (10+0.1) |
|------|-------|----------------------------|
| 2026-10-03 | `a8e5c0c` (before Steps 1 and 2: no pruning beyond the TT, hand-written evaluation) | 2329 ± 52 |
| 2026-10-04 | `af50fc5` (Step 1 search, NNUE network 5) | 2881 ± 34 |
| 2026-10-06 | `3619db2` (NNUE network 7: 8 output buckets, 56.5M positions) | 2944 ± 34 |
| 2026-10-07 | `b81c8fe` (search batch: quiescence TT, IIR and improving, history rework, continuation history, SEE pruning) | **2994 ± 32** |
| 2026-10-23 | `989184c` (main: lazy move generation, fail-low TT move, node-share time management, correction history, singular extensions from depth 6, search correctness fixes, en-passant hash, losing captures last, continuation history four plies back; network 7) | **3111 ± 34** |
| 2026-10-23 | `0291007` (network 8: 4 king buckets + SCReLU, 201.7M positions; on the Windows PC, where network 7 rates 3010 ± 31) | **3115 ± 31** |

#### 2026-10-23: network 8 (Windows PC)

`nags_enhanced` at `0291007` (bench 1509779, network 8, 1 thread, 64 MB
hash) against Stockfish 16 (the official `stockfish-windows-x86-64-avx2`
build) with `UCI_LimitStrength`, 80 games per level at 10+0.1, **5 at a
time on the 6-core Windows PC** (Ryzen 5 3500X) instead of 3 on the 4-core
VM. For a like-for-like comparison network 7 was calibrated right after,
with the same binary (network 7 loaded by `EvalFile`), machine and
settings:

| Stockfish `UCI_Elo` | Network 8: result | Score | Implied rating | Network 7, same PC: result | Score | Implied rating | Network 7 (`989184c`, VM) |
|---|---|---|---|---|---|---|---|
| 2800 | +54 =21 −5 | 80.6% | 3048 ± 79 | +55 =17 −8 | 79.4% | 3034 ± 70 | 78.8% |
| 3000 | +29 =43 −8 | 63.1% | 3093 ± 49 | +22 =31 −27 | 46.9% | 2978 ± 49 | 62.5% |
| 3190 (the maximum) | +16 =41 −23 | 45.6% | 3160 ± 47 | +8 =30 −42 | 28.7% | 3032 ± 50 | 44.4% |
| Combined | | | **3115 ± 31** | | | **3010 ± 31** | 3111 ± 34 |

On the same machine network 8 rates **+105 ± 44** above network 7, about
half of its self-play margin (+209.6 ± 41.7 at 3+0.03), in line with how
earlier self-play gains carried over. The 2800 level barely separates them
(both near 80%); 3000 and 3190 do. The same engine rates about 100 lower on
this PC than on the VM (network 7: 3010 against 3111), so ratings from the
two machines are not comparable: Stockfish's AVX2 build probably gains more
from this CPU than NAGS does, and 5 games ran at a time instead of 3.
Stockfish lost 2 games on time in each calibration (at 3190 against
network 8, at 3000 against network 7); NAGS none. `tools/calibrate.py`
still splits `--engine` with POSIX rules, so on Windows the engine path was
given with forward slashes.

#### 2026-10-23: main after the October search work

Same setup (`nags_enhanced` at `989184c`, bench 1466858, network 7, 1
thread, 64 MB hash; 80 games per level at 10+0.1, 3 at a time):

| Stockfish `UCI_Elo` | Result | Score | Elo difference | Implied rating | 2026-10-07 score |
|---|---|---|---|---|---|
| 2800 | +55 =16 −9 | 78.8% | +228 ± 80 | 3028 ± 80 | 67.5% |
| 3000 | +35 =30 −15 | 62.5% | +89 ± 66 | 3089 ± 66 | 45% |
| 3190 (the maximum) | +16 =39 −25 | 44.4% | −39 ± 47 | 3151 ± 47 | 35% |

Combined (inverse-variance weighted): **3111 ± 34**, +117 over `b81c8fe` on
the same levels. The search changes admitted since then measured about
+110 in self-play (taking the port checks where there were any), so this
time the self-play gains carried over to Stockfish about in full, unlike
the earlier batches (a third to a half). The levels disagree in the usual
direction (3028 at 2800, 3151 at 3190), so "about 3050-3150" is the fair
reading. At 44% against Stockfish's strongest strength-limited level this
scale has little room left; the node-limited ladder (below) is the one for
later versions. No game was lost on time.

#### 2026-10-07: search batch

Same setup (`nags_enhanced` at `b81c8fe`, network 7, 1 thread, 64 MB hash;
80 games per level at 10+0.1, 3 at a time). The build adds the five search
changes admitted on 2026-10-06/07 (together +165 Elo in the 3+0.03 matches
against their predecessors):

| Stockfish `UCI_Elo` | Result | Score | Elo difference | Implied rating | Previous build's score |
|---|---|---|---|---|---|
| 2800 | +39 =30 −11 | 67.5% | +127 ± 54 | 2927 ± 54 | 57% |
| 3000 | +21 =30 −29 | 45% | −35 ± 58 | 2965 ± 58 | 42% |
| 3190 (the maximum) | +9 =38 −33 | 35% | −108 ± 53 | 3082 ± 53 | 29% |

Combined (inverse-variance weighted): **2994 ± 32**, about +50 over the
previous build on the same levels. Against Stockfish the batch is worth
about a third of what the self-play matches measured: pruning gains found
at 3+0.03 shrink at 10+0.1, and self-play exaggerates gains in any case. The
levels again disagree in the same direction (2927 at 2800, 3082 at 3190).
No game was lost on time. At 35% against Stockfish's strongest
strength-limited level, this ladder is close to its ceiling; later
measurements need opponents at full strength.

#### 2026-10-06: NNUE network 7

Same setup as the 2026-10-04 run (`nags_enhanced`, 1 thread, 64 MB hash,
embedded network 7; 80 games per level at 10+0.1, 3 games at a time). The
2600 level was dropped: the previous build already scored 89% there, which
says little about the rating.

| Stockfish `UCI_Elo` | Result | Score | Elo difference | Implied rating | Previous build's score |
|---|---|---|---|---|---|
| 2800 | +35 =21 −24 | 57% | +48 ± 59 | 2848 ± 59 | 49% |
| 3000 | +16 =35 −29 | 42% | −57 ± 56 | 2943 ± 56 | 33% |
| 3190 (the maximum) | +9 =29 −42 | 29% | −152 ± 59 | 3038 ± 59 | 24% |

Combined (inverse-variance weighted): **2944 ± 34** on Stockfish's
`UCI_Elo` scale at 10+0.1. On the same three levels the 2026-10-04 build
combines to 2871, so networks 6 and 7 together are worth about +70 here,
about half of what self-play measured (+101 and +27.4); self-play matches
against the previous network usually overstate gains against other
engines. The levels again disagree in the same direction (2848 at 2800,
3038 at 3190), so "about 2850–3050 on this scale" is a fair summary. No game
was lost on time.

#### 2026-10-04: Step 1 search and NNUE network 5

`nags_enhanced` (1 thread, 64 MB hash, embedded network 5) against
Stockfish 16 with `UCI_LimitStrength`, 80 games per level at 10+0.1 on the
same 4-core VM, 3 games at a time:

| Stockfish `UCI_Elo` | Result | Score | Elo difference | Implied rating |
|---|---|---|---|---|
| 2600 | +68 =7 −5 | 89% | +370 ± 109 | 2970 ± 109 |
| 2800 | +27 =25 −28 | 49% | −4 ± 56 | 2796 ± 56 |
| 3000 | +7 =39 −34 | 33% | −122 ± 62 | 2878 ± 62 |
| 3190 (the maximum) | +5 =28 −47 | 24% | −203 ± 72 | 2987 ± 72 |

Combined (inverse-variance weighted): **2881 ± 34** on Stockfish's
`UCI_Elo` scale at 10+0.1, about 550 points above the first calibration.
The same caveats apply: the levels disagree by more than their error bars
(2796 at 2800 against 2987 at 3190), which again suggests Stockfish's
strength-limited levels are not evenly spaced at 10+0.1, so the ± 34
understates the real uncertainty. A fair summary is "about 2800–3000 on
this scale".

#### 2026-10-03: first calibration

`nags_enhanced` (1 thread, 64 MB hash) against Stockfish 16 with
`UCI_LimitStrength`, 60 games per level at 10+0.1 on a 4-core VM:

| Stockfish `UCI_Elo` | Result | Score | Elo difference | Implied rating |
|---|---|---|---|---|
| 1900 | +44 =7 −9 | 79% | +232 ± 100 | 2132 ± 100 |
| 2100 | +44 =12 −4 | 83% | +280 ± 99 | 2380 ± 99 |
| 2300 | +31 =17 −12 | 66% | +114 ± 76 | 2414 ± 76 |

Combined (inverse-variance weighted): **2329 ± 52** on Stockfish's
`UCI_Elo` scale at 10+0.1.

Treat this as a rough figure:

* The 2100 and 2300 levels agree (about 2380–2410), but the 1900 level is
  about 250 Elo lower, more than the error bars allow. Stockfish's
  strength-limited levels are calibrated at 60+0.6, so they are probably not
  evenly spaced at 10+0.1, and the ± 52 above understates the real
  uncertainty.
* The 1900 level ran on build `aa8472b`. The 2100 and 2300 levels ran on
  `a8e5c0c`, which searches identically but is about 1.6× faster, so the
  1900 result slightly understates the current engine.

A more reliable absolute rating needs longer time controls, or engines with
published CCRL ratings as opponents. Use the same ladder and time control
when comparing future versions.

### Ladder: unrestricted opponents at fixed strength (`tools/ladder.py`)

The `UCI_Elo` scale above ends at 3190, where NAGS already scores 35%.
`tools/ladder.py` rates against Stockfish at full strength instead, held
fixed by a node limit per move (`tools/ladder/sf16_nodes.json`: 8k to 512k
nodes, one thread): a node-limited engine plays the same moves on any
machine, so the ladder's scale stays put across hardware and over time.
`anchor` plays each rung against the next once and stores the rungs'
ratings on the ladder's own scale (errors accumulate along the ladder and
are stored with them); `rate` plays an engine against the rungs near its
strength, combines the results by inverse variance (including the rungs'
own uncertainty) and appends the rating, bench signature, machine and
limits to a results file. Rating NAGS at a time control on two machines
measures what the hardware is worth; rating it with `--nodes` takes the
hardware out entirely. `tools/sprt.py` takes per-engine limits for this
(`--tc1` / `--tc2`, `--nodes1` / `--nodes2`, `--depth1/2`, `--movetime1/2`),
which also gives time-odds matches. Leela Chess Zero needs its GPU backend
to play at strength, so it belongs in a ladder run on the GPU machine
(any UCI engine can be a rung).

First measurements (2026-10-19, 4-core Xeon VM; the three lowest rungs
anchored, 200 games a match; deterministic at fixed nodes, so a repeated
match gives the same games):

| Rung | Rating | Measured against |
|---|---:|---|
| sf16-8k | 0 (base) | – |
| sf16-16k | +175 ± 36 | +175 ± 36 over sf16-8k (8k scored +11 =85 −104) |
| sf16-32k | +324 ± 49 | +149 ± 33 over sf16-16k |

| Engine (bench) | Limits | Games per rung | Result per rung (W D L for the engine) | Rating |
|---|---|---:|---|---:|
| `nags_enhanced` on the head (1399785), Hash 64 | 256,000 nodes a move | 100 | 8k: 29 34 37 (−28 ± 62); 16k: 10 35 55 (+7 ± 67); 32k: 6 21 73 (+43 ± 92) | −1 ± 41 |
| `nags_enhanced` on main `989184c` (1466858), Hash 64, 2026-10-23 | 256,000 nodes a move | 100 | 8k: 25 33 42 (−60 ± 53); 16k: 14 31 55 (+24 ± 63); 32k: 9 18 73 (+61 ± 97) | −13 ± 37 |
| `nags_enhanced` on `claude/upbeat-volta-95lzjz` (`integ/round3` + `pc/results`, network 8; 1528850), Hash 64, 2026-10-30 | 256,000 nodes a move | 100 | 8k: 59 30 11 (+182 ± 60); 16k: 26 47 27 (−3 ± 48); 32k: 10 36 54 (−164 ± 49) | **172 ± 36** |

The two builds are level node for node (−13 ± 37 against −1 ± 41): what
main gained since is speed and time use, which a fixed node count does not
see, while the 10+0.1 calibration above (+117) does.

So NAGS needed about 32 times Stockfish 16's nodes for the same strength
(256k nodes is about 0.14 s of NAGS search on this machine, roughly a move
at 10+0.1). With network 8 and `integ/round3`'s search it rates 172 ± 36,
+185 above `989184c`, level with sf16-16k (175 ± 36): about **16 times**
Stockfish 16's nodes. The three rungs agree (182, 172, 160), and the 8k rung
no longer separates (82% for NAGS). Network 8 is probably most of the step: the
search changes between `989184c` and `integ/round3` are correctness fixes
tested for non-regression (quiescence stalemates, draws by the rules), not
gains. The higher rungs (64k-512k) are not anchored yet; `anchor`
skips the three above, so they only cost the matches still missing.

### Suites (`tools/suite.py`)

`make` picks positions whose best move, by a deep reference search
(Stockfish 16 by default, MultiPV 2), beats every other by at least 150 cp,
and files them as tactical (capture, promotion, check or mate), endgame (at
most six pieces besides the kings) or positional; `run` reports how many
an engine solves per category at fixed nodes, and with `--baseline` which
positions a change lost or gained. A solve rate is a regression check, not
a strength measurement: matches decide.

`tools/suites/nags_sf16.epd` (2026-10-19): 300 positions (163 tactical, 84
positional, 53 endgame) out of 3,572 analysed, from 3,022 SPRT games
between head versions at 3+0.03, by Stockfish 16 at 1M nodes (2 threads),
gap 150 cp:

| Engine (bench) | 10k nodes | 30k nodes | 200k nodes |
|---|---|---|---|
| `nags_enhanced` on the head (1399785) | 86.3% (tactical 92.6, positional 78.6, endgame 79.2) | 90.3% | 94.0% (95.1, 95.2, 88.7) |

So the positions are mostly easy for NAGS: the suite catches a change that
breaks something (a tactic no longer seen, an endgame misjudged), not a few
Elo. At 10k nodes the batch's experiments (`exp/upcoming-repetition`,
`exp/probcut`, `exp/ttcapture-lmr`, `exp/rule50-scaling`,
`exp/capture-history-head`) solve 257-260 against the head's 259, each with
3-7 positions gained and 5-8 lost: no regression, and nothing beyond the
noise of fixed-node runs.

### Speed log

Nodes/second from `bench` (single thread, same VM, idle). These changes do
not alter the search, so the bench node counts stay identical:

| Commit | Change | `nags_basic` | `nags_fast` | `nags_enhanced` | `nags` |
|---|---|---|---|---|---|
| `aa8472b` vs `f895704` | legality checked only for moves the search tries | 1.44× | 1.30× | 1.41× | 1.30× |
| `a8e5c0c` vs `aa8472b` | stack move list, lazy move ordering | 1.59× | 1.43× | 1.62× | 1.44× |
| `06da148` vs `253627c` | incremental evaluation (FastBoard only) | – | ~1.16× | ~1.14× | – |
| AVX2 NNUE kernels for MSVC (Windows PC, see below) | hand-written AVX2 update, refresh and output kernels, chosen by CPUID | – | 3.03× | 2.61× | 2.69× |
| `c82b96e` (4-core VM) | `makeMove` no longer zeroes a 1 KB accumulator entry (value-initialisation) | – | – | 1.057× | – |
| `6200d9f` (4-core VM) | staged move picker, same order: SEE only once captures are reached, per-stage selection | – | – | 1.05–1.07× | – |
| `80f8bd0` (4-core VM) | captures generated directly in quiescence search | – | – | 1.033× | – |
| `fe8f77e` (4-core VM) | late-move and futility pruning drop the picker's remaining quiet moves instead of taking and skipping each (`nags_datagen --threads 1` output and the `NAGS_STATS` bench output also identical) | – | – | 1.20× | – |

At `a8e5c0c`, `nags_enhanced` benches at about 4.8M nodes/second. The
`06da148` figures are medians of six alternating runs taken while an SPRT
occupied the other cores, so they are less precise than the rows above; the
`fe8f77e` figure is the median ratio of eight such paired runs (1.10× to
1.46×).

**From 2026-10-07 development moved from the cloud VM to a local Windows
PC** (AMD Ryzen 5 3500X, 6 cores / 6 threads, NVIDIA RTX 3060 12 GB, MSVC
2019): NNUE training runs on its GPU and self-play data generation on its
CPU. Results measured there are marked "Windows PC". The AVX2 row above is
from that PC (medians of three runs; `nags_enhanced` 0.57M to 1.48M
nodes/second); before it, MSVC builds used the portable NNUE code and ran
about 2.6× slower than they could.

**Build options tried and not adopted** (`b4baff0`, GCC 13.3 on the 4-core VM,
idle, `nags_enhanced bench` pinned to one core, rounds in random order;
median of the per-round ratios with a bootstrap 95% interval; bench
1509779 for all three builds). Link-time optimisation (`-flto=auto`):
1.007× (0.958–1.026) over 30 rounds and 1.022× (0.975–1.080) over 40, so
no gain that this VM can show. Profile-guided optimisation
(`-fprofile-generate` on bench, then `-fprofile-use`): 0.951× (0.925–0.996)
and 0.937× (0.911–0.979), slower. Single runs vary by ±15% on this VM, so
only gains of about 2% or more with the interval above 1 would count. The
Windows PC builds with MSVC and its own AVX2 kernels, so these results say
nothing about MSVC's link-time code generation or PGO there.

**Threads (Lazy SMP), strength rather than speed** (`b4baff0`, network 8,
4-core VM, 3+0.03, 1000 games each, `nags_balanced.epd`, no forfeits):
Threads=2 against Threads=1 (one game at a time) scored +107.5 ± 14.0
(+402 =496 -102). For reference, twice the time on one thread (6+0.06
against 3+0.03, three games at a time) scored +165.4 ± 14.9 (+502 =439
-59). The second thread searches about 2.0× the nodes per second (2.0-2.1×
in three positions, `go movetime 4000`), but its result equals about
2^(107.5 / 165.4) ≈ 1.57× the time: roughly 65% (about 52-81% within the
errors) of what a doubling of the time gives. The rest is the overlap of
the threads' searches. An SMP change (the depth vote above was rejected)
should be judged by this ratio at its thread count, not by nodes per
second.

## Strength log

Every change that affects playing strength is listed with the test that
admitted it. Matches are `nags_enhanced` unless noted, at the time control
in the Test column, with 3 games in parallel on a 4-core VM (from
2026-10-07: 5 games in parallel on the 6-core Windows PC described under the
speed log), openings from `nags_balanced.epd` and resign adjudication
(4 moves, 1000 cp).

| Change | Test | Result | Elo | Bench |
|--------|------|--------|-----|-------|
| Transposition table (`nags_enhanced` vs `nags_fast`, validation of the runner) | SPRT [0, 30], 5+0.05 | H1 after 88 games (+52 =22 -14) | +161 ± 67 | 12213087 |
| Null-move pruning (R = 3 + depth/6; not in check, at PV nodes, after a null move, near mate scores or with only pawns) | SPRT [0, 10], 5+0.05 | H1 after 402 games (+192 =100 -110) | +72 ± 30 | 5328177 |
| Reverse futility pruning (depth ≤ 6, static eval − 80·depth ≥ beta; not at PV nodes, in check or near mate scores) | SPRT [0, 10], 5+0.05 | H1 after 328 games (+163 =82 -83) | +87 ± 32 | 3295246 |
| Logarithmic late-move reductions (0.75 + ln d · ln m / 2.25, from the third move, one ply less at PV nodes) and shallow quiet-move pruning (depth ≤ 3: skip quiet moves after 3 + depth² of them, or when static eval + 120·depth ≤ alpha) | SPRT [0, 10], 3+0.03 | H1 after 1950 games (+765 =518 -667) | +17.5 ± 12.7 | 1352416 |
| Static exchange evaluation (losing captures ordered after killers and skipped in quiescence) and the countermove heuristic | SPRT [0, 10], 3+0.03 | H1 after 502 games (+233 =127 -142) | +63.7 ± 27.1 | 714206 |
| Time management: the soft limit is scaled by best-move stability (×2.0 right after the best move changed, down to ×0.85 after four stable iterations) and by score drops of more than 20 cp (up to ×1.5) | SPRT [0, 10], 3+0.03 | H1 after 2376 games (+898 =682 -796; 1 loss on time by the candidate) | +14.9 ± 11.4 | 714206 |
| History malus and gravity: on a quiet cutoff the move gets +min(depth², 1200) and every quiet move searched before it the same penalty, with h += bonus − h·|bonus|/16384 keeping values within ±16384 | SPRT [0, 10], 3+0.03 | H1 after 554 games (+231 =166 -157) | +46.7 ± 22.9 | 642327 |
| Singular extensions (depth ≥ 8, TT entry at depth − 3 or more and not an upper bound: the TT move gets one more ply if the other moves all fail low against TT score − 2·depth in a half-depth search; multi-cut if that bound is still ≥ beta) | SPRT [0, 10], 3+0.03 | H1 after 886 games (+334 =293 -259) | +29.5 ± 17.7 | 5243003 (depth 10) |

| NNUE evaluation, first network `nets/nags.nnue` (4.5M self-play positions, 20 epochs; see `docs/NNUE.md`) vs the hand-written evaluation, same binary | SPRT [0, 30], 20000 nodes per move, 1 game at a time | H1 after 110 games (+66 =21 -23) | +143 ± 71 | – |
| The same, with the clock (includes NNUE's speed cost) | SPRT [0, 30], 3+0.03 | H1 after 122 games (+69 =19 -34) | +103 ± 56 | 6429089 |
| Network 2 (8.1M positions) vs network 1; same architecture and speed, so a fixed-node match | SPRT [0, 10], 20000 nodes per move, 1 game at a time | H1 after 1234 games (+569 =202 -463) | +29.9 ± 17.9 | 7361021 |
| Network 3 (16M positions: network 2's data plus 8.0M from games played by the network-1 engine) vs network 2 | SPRT [0, 10], 3+0.03 | H1 after 214 games (+157 =35 -22) | +258 ± 51 | 5281653 |
| Network 3 vs the hand-written evaluation (consistency check) | SPRT [0, 30], 3+0.03 | H1 after 78 games (+66 =6 -6) | +354 ± 132 | – |
| Network 4a (18.8M positions, NNUE-engine games only) vs network 3 | SPRT [0, 10], 20000 nodes, 2 at a time | H1 after 400 games (+204 =79 -117) | +76.8 ± 30.4 | – |
| Network 4b (26.9M positions, all data) vs network 4a | SPRT [0, 10], 20000 nodes | H1 after 2592 games (+1124 =461 -1007) | +15.7 ± 11.8 | – |
| Network 4b vs network 3 | SPRT [0, 10], 3+0.03 | H1 after 316 games (+156 =86 -74) | +92.3 ± 32.1 | 5365610 |
| Network 5 (38.4M positions: network 4's data plus 11.5M from games by the network-4 engine) vs network 4 | SPRT [0, 10], 20000 nodes | H1 after 440 games (+220 =86 -134) | +68.8 ± 28.1 | 4496143 |
| 512-wide network on network 5's data (`NAGS_NNUE_HIDDEN=512` build, validation loss 0.00778 vs 0.00815) vs network 5 (256); the 512 build searches about 25% fewer nodes per second | SPRT [0, 10], 3+0.03 | H0 after 450 games (+122 =144 -184; 1 loss on time by the 512 build) | −48.2 ± 25.4 | – (not adopted) |
| Network 6: 8 output buckets by piece count, 47.7M positions (network 5's data plus 9.3M from games by the network-5 engine) vs network 5 | SPRT [0, 10], 3+0.03 | H1 after 304 games (+155 =80 -69) | +101.0 ± 34.2 | 5692115 |
| Network 7: 56.5M positions (network 6's data plus 8.86M from ~104,000 games by the network-6 engine), 8 buckets, vs network 6 | SPRT [0, 10], 3+0.03 | H1 after 1042 games (+388 =348 -306) | +27.4 ± 16.9 | 4780523 |
| Transposition table in quiescence search (probe with cutoffs at non-PV nodes, TT move first, TT score as a better stand-pat, results stored at depth 0) | SPRT [0, 10], 3+0.03 | H1 after 1066 games (+360 =416 -290; 1 loss on time by the baseline) | +22.8 ± 15.2 | 4318033 |
| Continuation history (quiet-move history after the previous move and the one before, in move ordering and history updates) | SPRT [0, 10], 3+0.03 | H0 after 914 games (+258 =358 -298) | −15.2 ± 16.1 | – (not adopted) |
| Internal iterative reduction (depth ≥ 4 without a TT move: one ply less) and "improving" (static eval above two plies earlier: reverse futility margin 80·(depth − improving); otherwise late-move pruning after half as many quiet moves and one more ply of reduction) | SPRT [0, 10], 3+0.03 | H1 after 772 games (+269 =299 -204) | +29.3 ± 17.7 | 2146785 |
| Correction history (per side to move and pawn structure, a running average of search score − static eval, added to the evaluation; needs a pawn hash in FastBoard) | SPRT [0, 10], 3+0.03 | H0 after 1664 games (+484 =660 -520; 1 loss on time by the candidate) | −7.5 ± 12.6 | – (not adopted) |
| History bonus min(150·depth − 100, 1500) instead of min(depth², 1200) (the old bonus left most scores under ±1000), with history pruning of quiet moves (depth ≤ 3, history < −4096·depth) and history-adjusted reductions (−history/8192 plies) | SPRT [0, 10], 3+0.03 | H1 after 1078 games (+353 =444 -281; 1 loss on time by the baseline) | +23.2 ± 15.3 | 2047814 |
| Continuation history again, on top of the new history bonus (also counted in history pruning and reductions) | SPRT [0, 10], 3+0.03 | H1 after 2396 games (+741 =1004 -651) | +13.1 ± 10.2 | 2067267 |
| SEE pruning in the main search (depth ≤ 8, not at PV nodes or in check, after the first legal move, not the TT move: quiet moves with SEE < −60·depth, captures with SEE < −20·depth²) | SPRT [0, 10], 3+0.03 | H1 after 294 games (+120 =118 -56) | +76.9 ± 30.1 | 1947402 |
| Null-move reduction 3 + depth/3 + min((eval − beta)/200, 3) and razoring (depth ≤ 3, eval + 250·depth ≤ alpha: quiescence decides), together | SPRT [0, 10], 3+0.03 | H0 after 292 games (+56 =117 -119) | −76.2 ± 29.8 | – (not adopted) |
| Time management by the best move's share of the root nodes (soft limit × clamp((1.6 − share) · 1.15, 0.6, 1.8) from depth 6) | SPRT [0, 10], 3+0.03 (resumed once) | no decision after 5032 games (+1473 =2155 -1404), LLR −0.19; stopped | +4.8 ± 6.8 | – (not adopted) |
| Transposition table in buckets of four entries (one cache line), replacing the shallowest entry with 8 plies of depth subtracted per search of age | SPRT [0, 10], 3+0.03, Hash 4 MB for both (resumed once) | H0 after 5020 games (+1410 =2221 -1389) | +1.5 ± 6.7 | – (not adopted) |
| Null-move reduction 4 + depth/6 + min((eval − beta)/200, 3) alone (gentler than the rejected one above) | SPRT [0, 10], 3+0.03 | H0 after 1148 games (+302 =512 -334) | −9.7 ± 13.9 | – (not adopted) |
| Razoring alone at depth ≤ 2 (eval + 300·depth ≤ alpha: quiescence decides) | SPRT [0, 10], 3+0.03 | H0 after 720 games (+188 =303 -229) | −19.8 ± 18.0 | – (not adopted) |
| Moves generated and scored only when their stage is reached: TT move before any generation, captures at the capture stage, quiet moves after the killers and scored with the history as it is then (`10d3d5a`) | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1246 games (+400 =516 -330) | +19.5 ± 13.8 | 1595609 |
| Fail-low nodes store no TT move (the stored move had just the highest fail-soft upper bound; it also kept IIR from applying), against `10d3d5a` (`b5bc3b5`) | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1200 games (+402 =470 -328; 1 loss on time by the candidate) | +21.5 ± 14.6 | 1053769 |
| Time management by the best move's node share, second attempt: the nodes of every aspiration attempt of the iteration are counted (the first attempt above counted only the last one, so a fail-high on a new move looked "clear"), soft limit × (1.5 − share) · 1.35 from depth 7, not under `movetime`, on top of the stability and score-drop scaling; against `8f1867b` (merged in `exp/node-tm`) | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 826 games (+242 =402 -182) | +25.3 ± 16.0 | 1053769 (bench is depth-limited; unchanged) |
| Correction history again, from several keys: pawn structure, each side's non-pawn pieces and the previous move (per side to move), weighted mean ±256 cp, depth-weighted updates; the root's evaluation corrected too, and fail-low nodes update whatever move scored highest (the single-key attempt above was rejected); against `10d3d5a`, merged on top of the fail-low TT move and node-share time management | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1074 games (+319 =501 -254) | +21.1 ± 14.4 | 1831919 on `10d3d5a`; 1125414 merged |
| Singular extensions from depth 6 (was 8), two plies when far below the margin (outside PV, at most six per line, the count carried through null moves), one ply less when not singular but the TT score beats beta; against `10d3d5a`, merged on top of the changes above | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1426 games (+447 =601 -378) | +16.8 ± 12.4 | 2211180 on `10d3d5a`; 1393642 merged |
| Search correctness fixes (audit findings): quiescence returns a draw for insufficient material and scores a quiet check evasion that completes a repetition or the fifty-move rule as a draw; no TT cutoffs or TT stand-pat from a halfmove clock of 90; after an unconfirmed fail-high the aspiration loop falls back to the last completed iteration's best move (also when the fail-high move's own re-search fails low before an abort); on the head, against the head | SPRT [−5, 0] (non-regression), 3+0.03, 3 at a time on the 4-core VM | H1 after 3542 games (+913 =1778 -851) | +6.1 ± 7.4 | 1399785 |
| En-passant square kept only when a pawn can capture there (boards and FEN parsers; the hash no longer separates positions that differ by an unusable square, so repetitions after a double push are found and the TT shares them); on the head before the search correctness fixes, against it | SPRT [−5, 0] (non-regression), 3+0.03, 3 at a time on the 4-core VM (resumed once) | H1 after 5076 games (+1273 =2583 -1220) | +3.6 ± 6.3 | 1339563 on `51a7dcc`; 1408160 merged |
| Repetition rule as in the laws: a position from before the root (or the root itself) is a draw only at its third occurrence, while a repetition inside the search tree still draws at once; `nags_datagen` games end at the third occurrence too; on top of the en-passant hash, against it | SPRT [−5, 0] (non-regression), 3+0.03, 3 at a time on the 4-core VM (resumed once) | H0 after 1794 games (+369 =965 -460) | −17.6 ± 9.9 | – (not adopted) |
| No rook or bishop promotions in quiescence search (knight and queen promotions stay); on `51a7dcc`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 1038 games (+250 =511 -277) | −9.0 ± 13.6 | – (not adopted) |
| No second check extension in the singular verification search (the node already got its ply for being in check); on `51a7dcc`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 2962 games (+766 =1429 -767) | −0.1 ± 8.1 | – (not adopted) |
| ProbCut (depth ≥ 5, not PV or in check: captures whose SEE reaches beta + 200 − static eval get a quiescence search, then a search 4 plies shallower against beta + 200; a fail-high returns, stored as a lower bound at depth − 3); on `51a7dcc`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 2908 games (+742 =1420 -746) | −0.5 ± 8.4 | – (not adopted) |
| TT score as the pruning eval for reverse futility and null-move pruning (a TT bound beyond the static eval in its own direction, including quiescence stand-pat entries; reverse futility returns it); on `bf54628`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM (resumed once) | H0 after 402 games (+79 =199 -124) | −39.1 ± 23.4 | – (not adopted) |
| Late-move pruning up to depth 8 (was 3; same move-count threshold (3 + depth²) / (2 − improving); futility and history pruning stay at depth ≤ 3); on `bf54628`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM (resumed once) | no decision at the 8000-game cap (+2034 =4025 -1941), LLR −1.53 | +4.0 ± 4.9 | – (not adopted: undecided at the cap) |
| Losing captures and promotions (negative SEE) after the quiet moves instead of before them, in the move picker and the root ordering; on `bf54628`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1646 games (+454 =809 -383) | +15.0 ± 11.4 | 1450268 |
| Continuation history four plies back (the side to move's own previous move) added to the quiet-move ordering score and updated at cutoffs (not in check); history pruning and reductions keep plies 1 and 2; on `36d2108`, against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 7064 games (+1843 =3525 -1696) | +7.2 ± 5.3 | 1466858 |
| 768 → 256 clipped-ReLU network (the network-7 design, 8 output buckets) on 201.7M new positions (about 2.3M games by the network-7 engine at `bb1e03c`, seeds 9001–9024, generated and trained on the Windows PC), vs network 7; engine at `7d32d3e` | SPRT [0, 10], 3+0.03, 5 at a time on the Windows PC | H1 after 208 games (+108 =82 -18) | +160.9 ± 35.8 | – (kb4 below is stronger) |
| Network 8: the same 201.7M positions, 4 king buckets (mirrored) + SCReLU, 8 output buckets (format version 3), vs network 7; engine at `7d32d3e` | SPRT [0, 10], 3+0.03, 5 at a time on the Windows PC | H1 after 228 games (+144 =63 -21) | +209.6 ± 41.7 | 1509779 |
| Network 8 vs the clipped-ReLU network above (same data and epochs) | SPRT [−5, 5], 3+0.03, 5 at a time on the Windows PC | H1 after 410 games (+147 =173 -90; 3 losses on time by network 8, 1 by the other) | +48.6 ± 25.0 | – |
| Time management: default moves to go 20 instead of 30 when the GUI sends no `movestogo` (target time / 20 + 3/4 inc; the hard limit rises from about 10% to 15% of the clock); on `309976d` (network 8), against it | SPRT [−5, 0] (non-regression), 10+0.1, 3 at a time on the 4-core VM | H1 after 2680 games (+561 =1604 -515) | +6.0 ± 7.4 | 1509779 (bench is depth-limited; unchanged) |
| The same change on the programme branch with network 7 (`24dc875` against `8708040`) | SPRT [−5, 0] (non-regression), 10+0.1, 3 at a time on the 4-core VM (paused once for another test, resumed) | H1 after 1218 games (+314 =662 -242) | +20.6 ± 12.1 | 1466858 |
| Cut-node flag (Stockfish's `cutNode`) and two more plies of late-move reduction at expected cut nodes; on `2365d84` (`claude/engine-programme`, network 7), against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 1338 games (+328 =653 -357) | −7.5 ± 12.7 | – (not adopted) |
| One more ply of late-move reduction for quiet moves when the TT move is a capture (or en passant); on `2365d84` (`claude/engine-programme`, network 7), against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 1668 games (+425 =800 -443) | −3.7 ± 10.7 | – (not adopted) |
| Lazy SMP: the threads vote on the move to play (weighted by depth and score) instead of taking the main thread's; the shortest proven mate wins; on `2365d84` (`claude/engine-programme`, network 7), against it | SPRT [0, 10], 3+0.03, `Threads=3`, one game at a time on the 4-core VM | H0 after 1016 games (+236 =522 -258) | −7.5 ± 12.6 | – (not adopted) |
| Capture history: a table by moving piece, target square and captured piece type, updated like the quiet history (bonus to the capture that cuts off, malus to captures searched before it); an eighth of it is added to the MVV/LVA score of captures; on `2365d84` (`claude/engine-programme`, network 7), against it | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 2956 games (+799 =1445 -712) | +10.2 ± 8.2 | 1439225 |
| The same capture history on `main` with network 8 (`exp/capture-history-on-main-n8`, `bcdda99`, the change cherry-picked onto `b4baff0`), against `b4baff0` | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | no decision at the 8000-game cap (+1960 =4185 -1855; 1 loss on time by the candidate), LLR −0.76 | +4.6 ± 4.7 | – (not adopted: undecided at the cap; bench 1461117) |
| Draws by the rules (`fix/rules-draws`, `a87fb54`): an en-passant right only when the capture is legal (not with a pinned capturer), so the hash and repetitions no longer split such positions; positions with only bishops, all on one colour, are dead draws; on `b4baff0`, against it, run with `tools/funnel.py --kind fix` | SPRT [−5, 0] (non-regression), 3+0.03, 3 at a time on the 4-core VM | no decision at the 6000-game cap (+1412 =3122 -1466), LLR −0.42 | −3.1 ± 5.4 | – (not adopted: undecided at the cap; bench 1509779, unchanged) |
| Correctness together: the rules fixes above and a stalemate check in quiescence for a side with only king and pawns (`fix/qsearch-stalemate`, `a41b24a`); on `b4baff0`, against it, run with `tools/funnel.py --kind fix` | SPRT [−5, 0] (non-regression), 3+0.03, 3 at a time on the 4-core VM | H1 after 3526 games (+893 =1794 -839; 1 loss on time, by the base) | +5.3 ± 7.1 | 1528850 |
| Bias-corrected export (`feat/export-bias`, `d0f4adc`): one checkpoint (a fine-tuned derivative of network 8) exported with each bucket's output bias shifted by the mean rounding error on 20,000 positions; against the plain export of the same checkpoint, both in `b4baff0` | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1664 games (+434 =862 -368) | +13.8 ± 10.7 | 1509779 (engine unchanged) |
| The same two exports at the longer time control | SPRT [−5, 0] (non-regression), 10+0.1, 3 at a time on the 4-core VM | H1 after 4486 games (+1005 =2517 -964; no losses on time) | +3.2 ± 6.1 | 1509779 (engine unchanged) |
| Quantization-aware fine-tune of network 8 (`train.py --qat`, 2 epochs, lr 1e-4, on 5.46M fresh positions, seeds 9201-9202) against the same fine-tune without `--qat` (export loss 0.008716 against 0.008757 on 100,000 held-out positions); `claude/upbeat-volta-95lzjz`, both with `EvalFile` | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 922 games (+200 =493 -229) | −10.9 ± 14.3 | – (not adopted) |
| Draw scaling (UCI option `DrawScaling`, `72f5a7c`): the network's score towards zero when the side it favours has no pawns and at most a minor piece more (4/64 against at most a minor piece, otherwise 14/64; a lone minor piece 0), and two knights against a bare king 0; tablebase verdicts of 3-4 piece endings right 97.5% instead of 75.0%; on against off in the same binary | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H0 after 838 games (+183 =438 -217) | −14.1 ± 15.5 | – (not adopted; removed again) |
| Network 8 with its output layer × 0.8 (a rescaled file, SHA-256 `fa2d1e891dc798d5…`; see "Evaluation scale × 0.8" below), with `EvalFile`, against the embedded network 8 in the same binary (`main` at `5a63226`); openings from `make_openings.py --seed 2` | SPRT [0, 10], 3+0.03, 3 at a time on the 4-core VM | H1 after 1076 games (+278 =581 -217; no losses on time) | +19.7 ± 13.8 | 1260389 (with the file; engine unchanged) |
| The same file at the longer time control | SPRT [−5, 0] (non-regression), 10+0.1, 3 at a time on the 4-core VM (resumed once) | H1 after 2850 games (+553 =1793 -504; no losses on time) | +6.0 ± 7.4 | 1260389 (with the file; engine unchanged) |

### Experiment record

From 2026-10-14 every experiment is kept on its own `exp/*` branch and
tested against the current development head, so rejected ideas stay
available and are not repeated without a new hypothesis. For each: the
hypothesis, the bench and speed effect, the test, the decision, and
whether it touches anything a network in training depends on
(docs/COMPATIBILITY.md). Non-functional speed-ups (same bench, same
`nags_datagen` output) are in the speed log above and need no SPRT.

From 2026-10-18 the remaining experiments are merged onto the development
head first and tested against the head binary (`exp/<name>-head` branches):
correction history, +21.1 against `10d3d5a`, added only +4.9 ± 6.9 on the
head, so results against an older base overstate what a change adds now.

From 2026-10-19 05:20 UTC every SPRT has a game cap, set before the
outcome is known: 8000 games for [0, 10] tests (undecided at the cap = not
adopted) and 6000 for [−5, 0] port checks of a merged head (undecided at
the cap: the hypothesis the LLR favours decides, as in a truncated SPRT).
A change whose true effect lies between the bounds otherwise takes more
than 15,000 games, about a day on the 4-core VM. The en-passant port check
was capped while running, at −4.9 ± 7.6 after 3176 games (LLR −0.80, that
is, leaning towards reverting); it ended at +0.1 ± 5.6 after 6000 games
(LLR +1.54), so the merge stays.

| Experiment (branch) | Hypothesis | Bench / speed | Test | Decision | Training impact |
|---|---|---|---|---|---|
| Lazy move generation (`exp/lazy-picker`) | Fresher history for quiet moves orders them better; no generation at TT cutoffs saves time | 1947402 → 1595609 at depth 10, 1.044× nodes/s | SPRT [0, 10]: H1, +19.5 ± 13.8 (1246 games) | accepted (`10d3d5a`) | changes future datagen games (better search), not their format |
| No TT move at fail-low nodes (`exp/faillow-ttmove`, audit finding) | The stored move at an all-node is noise: it misorders re-visits and disables IIR | 1595609 → 1053769 | SPRT [0, 10]: H1, +21.5 ± 14.6 (1200 games) | accepted (`b5bc3b5`) | as above |
| Node-share time management (`exp/node-tm`) | When the best move took most of the last iteration's nodes, more time rarely changes it; when it took little, it was contested | no bench change (time only); `nags_datagen` output identical | SPRT [0, 10]: H1, +25.3 ± 16.0 (826 games); two review rounds fixed the attempt counting, `movetime` and a MultiPV leak before the test | accepted | none (datagen uses node limits) |
| Correction history from several keys (`exp/correction-history`) | Evaluation errors repeat by pawn structure, piece set and previous move, so a learned correction makes pruning decisions more accurate | 1595609 → 1831919 on `10d3d5a` | SPRT [0, 10]: H1, +21.1 ± 14.4 (1074 games); review fixes (root eval, fail-low gate) in the tested binary; port onto the head (with the fail-low TT move and node-share time management), [−5, 0] against the head before it: H1, +4.9 ± 6.9 (4742 games), so most of the gain measured on `10d3d5a` overlaps with what the head already had | accepted (`8c39652`) | changes future datagen games, not their format |
| Singular extensions from depth 6, double and negative (`exp/singular-extensions`) | Extending forced moves earlier and harder, and searching non-singular TT moves that already beat beta less, spends the tree where the decision is | 1595609 → 2211180 on `10d3d5a` | SPRT [0, 10]: H1, +16.8 ± 12.4 (1426 games); review fix (count through null moves) in the tested binary; port onto the head (with correction history), [−5, 0] against the head before it: H1, +11.1 ± 9.4 (2404 games), so most of the gain carries over | accepted (`1826064`) | changes future datagen games, not their format |
| Search correctness fixes (`exp/search-correctness`, tested as `exp/search-correctness-head`) | Draws the search could not see (insufficient material and repetitions in quiescence, fifty-move-stale TT scores) and an unconfirmed fail-high played on an abort are errors; fixing them should not cost strength | 1393642 → 1399785 on the head | SPRT [−5, 0] on the head: H1, +6.1 ± 7.4 (3542 games); two review rounds before the test | accepted (`exp/search-correctness-head` merged) | changes future datagen games, not their format |
| En-passant hash (`exp/ep-hash`, tested as `exp/ep-hash-head`) | A square no pawn can use is not part of the position (the rules and python-chess agree), so keeping it in the hash hides repetitions and splits TT entries; dropping it should not cost strength | 1393642 → 1339563 on `51a7dcc`; 1408160 merged with the search correctness fixes | SPRT [−5, 0] on `51a7dcc`: H1, +3.6 ± 6.3 (5076 games); two review rounds (null-move and repetition tests) before the test; port onto the head (with the search correctness fixes), [−5, 0] against the head before it: +0.1 ± 5.6 after 6000 games, LLR +1.54, truncated at the cap and kept by the truncation rule (no measurable effect either way) | accepted (`7ad18d7`) | text datagen FENs show `-` for an unusable square (the trainer does not read that field); the 32-byte records hold no en-passant square, so their format is unchanged |
| Repetition rule (`exp/repetition-rule`, tested as `exp/repetition-rule-head`) | Scoring the second occurrence of a pre-root position as a draw is wrong by the rules (after 1.e4 e5 2.Nf3 Nc6 3.Ng1 Nb8 4.Nf3, 4...Nc6 showed cp 0 where the real line is −37), so following the rules should not cost strength | 1339563 → 1340709 on the en-passant hash | SPRT [−5, 0] against the en-passant hash: H0, −17.6 ± 9.9 (1794 games). A likely reason, not tested: the old rule scores the draw as soon as the opponent could repeat again, which the exact rule leaves for the search to find several plies deeper | rejected; the branch stays for analysis use (the wrong cp 0 remains in `go` output by default; the opt-in `RepetitionRule Laws`, below, now gives the laws' scores) | none: not merged, so datagen still ends games at the first repetition, which matches the search it plays with |
| Quiescence under-promotions (`exp/qsearch-underpromotions`, tested as `exp/qsearch-underpromotions-head`) | =R and =B are only better than =Q to avoid stalemate, which quiescence search cannot see, so searching them there wastes nodes | 1393642 → 1508474 on `51a7dcc` (−6% at depth 10 on `10d3d5a`) | SPRT [0, 10] on `51a7dcc`: H0, −9.0 ± 13.6 (1038 games) | rejected | none (not merged) |
| Singular verification in check (`exp/singular-check-ext`, tested as `exp/singular-check-ext-head`) | The verification search ran on the node's own position, so a node in check added its check extension twice and verified one ply deeper than other nodes; removing the double count saves nodes at no cost | 1393642 → 1527737 on `51a7dcc` (−12% at depth 10 on `10d3d5a`) | SPRT [0, 10] on `51a7dcc`: H0, −0.1 ± 8.1 (2962 games); neutral, but it was queued as a gain test and the bounds are not changed after the fact | rejected | none (not merged) |
| ProbCut (`exp/probcut-head`) | A capture that beats beta by a margin in a shallow search usually beats it in a full one, so the node can be cut early | 1393642 → 1354824 on `51a7dcc` | SPRT [0, 10] on `51a7dcc`: H0, −0.5 ± 8.4 (2908 games) | rejected | none (not merged) |
| TT score as the pruning eval (`exp/tt-eval-pruning`) | A TT bound beyond the static eval (a lower bound above it, an upper bound below) is a better estimate for reverse futility and null-move pruning, as in Stockfish | 1408160 → 1305994 on `bf54628` | SPRT [0, 10] on `bf54628`: H0, −39.1 ± 23.4 (402 games); reviewed before the test (no defects). Cause not known; `NAGS_STATS` bench against the head: reverse futility prunes −3%, null-move tries +6% with cutoffs −4% (success 50% → 45%), the TT move's share of cutoffs 28.9% → 23.1%, so the change mostly spent null-move searches that failed and weakened move ordering, not more aggressive pruning | rejected | none (not merged) |
| Late-move pruning to depth 8 (`exp/lmp-depth8`) | At depths 4-8, as at 1-3, quiet moves beyond (3 + d²) / (2 − improving) searched ones almost never raise alpha | 1408160 → 1316880 on `bf54628` | SPRT [0, 10] on `bf54628`: undecided at the 8000-game cap, +4.0 ± 4.9 (LLR −1.53); reviewed before the test (no defects) | not adopted (the cap rule); a gain of a few Elo is possible but not shown at this resolution | none (not merged) |
| Losing captures last (`exp/losing-captures-last`) | Losing captures seldom refute and are never reduced; searched before the quiet moves they delay cutoffs and add one to every later quiet move's reduction move number | 1408160 → 1450268 on `bf54628` | SPRT [0, 10] on `bf54628`: H1, +15.0 ± 11.4 (1646 games); reviewed before the test (no defects). Besides the order, the change also moves which moves pass the `i > 0` pruning gates (a quiet move searched first can now be the one that opens them) and gives quiet evasions before losing captures in check, so the gain is not the reorder alone | accepted (`8a16c2f`; the merged binary is byte-identical to the tested one, so no port check) | changes future datagen games, not their format |
| Continuation history four plies back (`exp/cont-history-4`, tested as `exp/cont-history-4-on-lcl`) | The side to move's own move two turns ago (plans, manoeuvres) predicts which quiet move refutes now, a signal plies 1 and 2 carry only partly | 1450268 → 1466858 on `36d2108` | SPRT [0, 10] on `36d2108`: H1, +7.2 ± 5.3 (7064 games) | accepted (`20ba51f`; merged binary byte-identical to the tested one, so no port check) | changes future datagen games, not their format |
| Capture history (`exp/capture-history`) | History of captures orders them better than MVV/LVA alone | 1595609 → 1561627 (on `10d3d5a`) | SPRT [0, 10]: +4.9 ± 5.5 after 7566 games, LLR −0.16; paused (true effect near the middle of the bounds); superseded by a retest on the current head (`exp/capture-history-on-lcl`), since an effect measured on `10d3d5a` overstates what it adds now | superseded | changes future datagen games, not their format |
| Capture history on the head (`exp/capture-history-head`, recorded on `exp/experiment-log`) | As `exp/capture-history`, measured on the head of 2026-10-19 (`105f7c3`, network 7) | 1399785 → 1346220 | SPRT [0, 10]: H0, −27.2 ± 19.6 (422 games; an early stop, so the estimate is biased towards the bound) | rejected then; retested twice since (rows above and below) | none (not merged) |
| Cut-node reductions (`exp/cutnode-lmr`, tested as `exp/cutnode-lmr-on-mtg`) | An expected cut node that has not cut off after its first moves is usually an all-node, so its late quiet moves can be reduced harder | 1466858 → 1546049 on `2365d84` | SPRT [0, 10] on `2365d84`: H0, −7.5 ± 12.7 (1338 games); reviewed before the test (no defects; the hybrid's null-window MCTS verification would have searched ply 1 as a cut node). An earlier run against the head before moves-to-go 20 was stopped at 190 games when that head changed and is not counted | rejected; a one-ply variant (`exp/cutnode-lmr1-on-mtg`) is queued, as planned before the test | none (not merged) |
| TT-capture reduction (`exp/ttcapture-lmr-head`, tested as `exp/ttcapture-lmr-on-mtg`) | When the best move found earlier is a capture, the quiet alternatives are less likely to matter and can be reduced one ply more | 1466858 → 1410151 on `2365d84` | SPRT [0, 10] on `2365d84`: H0, −3.7 ± 10.7 (1668 games); review fix (en-passant TT moves) in the tested binary | rejected | none (not merged) |
| SMP vote (`exp/smp-vote`, tested as `exp/smp-vote-on-mtg`) | With several threads, the move most of them settle on at depth is more reliable than the main thread's alone | no single-thread bench change | SPRT [0, 10] on `2365d84` with 3 threads: H0, −7.5 ± 12.6 (1016 games); two review rounds before the test | rejected | none (not merged; datagen is single-threaded) |
| Capture history on the head (`exp/capture-history`, tested as `exp/capture-history-on-mtg`) | History of captures orders them better than MVV/LVA alone (the test on `10d3d5a` stalled at +4.9 ± 5.5 and is recorded as superseded) | 1466858 → 1439225 on `2365d84` | SPRT [0, 10] on `2365d84`: H1, +10.2 ± 8.2 (2956 games) | accepted (`d5cb01d`; merged binary byte-identical to the tested one, so no port check) | changes future datagen games, not their format |
| Capture history on `main` with network 8 (`exp/capture-history-on-main-n8`) | The change accepted on the network-7 line helps `main` with network 8 too (its three earlier results disagreed) | 1509779 → 1461117 on `b4baff0` | SPRT [0, 10] on `b4baff0`: undecided at the 8000-game cap, +4.6 ± 4.7 (LLR −0.76) | not adopted (the cap rule); with the earlier results (+4.9 ± 5.5 stalled, −27.2 ± 19.6 H0 after 422 games, +10.2 ± 8.2 H1 on network 7) a gain of a few Elo is possible but not shown; a retest needs its own hypothesis and bounds set before it (e.g. [0, 5] for a small gain) | none (not merged) |
| Draws by the rules (`fix/rules-draws`) | Two rule defects found against python-chess (en passant with a pinned capturer kept in the hash; dead same-colour-bishop endings not recognised) can be fixed without costing strength | 1509779 unchanged (no bench position is affected; a 20-game datagen sample byte-identical) | SPRT [−5, 0] on `b4baff0`: undecided at the 6000-game cap, −3.1 ± 5.4 (LLR −0.42). The fix rarely acts: in the 6000 games, 5 positions (5 games) had an en-passant capture that was pseudo-legal but illegal, and 7 games ended in a dead position with two or more bishops (inside the search it acts more often, unmeasured) | not adopted (the cap rule); the measured effect is indistinguishable from zero, and adopting it for correctness instead of strength is a separate decision | none (not merged) |
| Correctness fixes together (`fix/qsearch-stalemate`, on `fix/rules-draws`) | The rules fixes act too rarely to be measured alone; with a stalemate check in quiescence (a side with only king and pawns: 15 stalemates in 434,671 bench quiescence nodes, at depth 1 Qxf2 stalemate in 4K3/8/1Q6/8/8/5p2/5r2/7k w was chosen at +838) they should not cost strength | 1509779 → 1528850 on `b4baff0`; speed 0.993× (0.974-1.037) | SPRT [−5, 0] on `b4baff0`: H1, +5.3 ± 7.1 (3526 games) | accepted (in `integ/round3`) | changes future datagen games, not their format |
| Stalemate with a piece left in quiescence (`fix/round3-review`, on `integ/round3`) | The king-and-pawns test missed stalemates where the side to move keeps a knight, bishop, rook or queen (pinned or blocked); outside check a move of a piece that cannot be pinned is legal, so a few bitboard tests settle almost every node and the moves are generated only for a side whose pieces are all blocked or possibly pinned (`hasLegalMoveOutsideCheck`, checked against the generator on 131,071 random positions, 164 without a move). Over 1,500 self-play endgames at depth 7 quiescence finds 1,184 stalemates instead of 1,122; Kxg6 and hxg6 in 7k/5Kn1/6r1/7P/8/8/QB6/8 w (the knight pinned) were chosen at +2369 | old list 1528850 unchanged; with two endgames added 1583514 → 1584695; 4 of 400 seed-77 self-play games change. Instructions (callgrind, search only): bench +0.04%, 300 self-play middlegames +0.41%, 300 endgames +0.68% (generating every legal move instead took 1.5x the time on the endgames, one timed run) | SPRT [−5, 0] (non-regression), 3+0.03, 3 at a time on the 4-core VM, against `integ/round3` `fa21bd2`, `tools/funnel.py --kind fix` (cap 6000): stopped by the session's time limit after 2422 games without a decision (+608 =1236 −578), +4.3 ± 8.6, LLR +1.77 [−2.94, 2.94] | pending: undecided, not in `main`. Rerun on the Windows PC from 2026-10-30 21:39 under the same plan (candidate `fix/round3-review` `2384ebb` against `integ/round3` `7464810`, 5 at a time; `docs/PC_RESULTS.md`), result not yet recorded. It enters `main` only if that SPRT passes and the user decides | changes about 1% of future datagen games, not their format; the seed-77 reference index is regenerated |
| Bias-corrected export (`feat/export-bias`, `train.py --export-bias-correction`, `tools/nnue/reexport.py`) | Rounding the weights shifts each bucket's output on average (+6.9 cp on the checkpoint tested); moving the output bias by that mean removes the shift at no cost in speed | no engine change; float − engine 17.0 → 12.3 cp mean, bias +6.9 → +0.03 cp on 34,353 held-out positions | SPRT [0, 10] at 3+0.03: H1, +13.8 ± 10.7 (1664 games); SPRT [−5, 0] at 10+0.1: H1, +3.2 ± 6.1 (4486 games) | accepted as an export option (in `integ/round3`); off by default, no network changed | none: the network format is unchanged, plain exports are byte-identical |
| v3 GNN training objectives (`tools/gnn_compare.py`) | Distilling the search's MultiPV scores gives a better move prior and value than training on the moves played | no engine change | 456 held-out positions (30 games), same data for every arm: v3 doubles v2's top-1 (22.8% vs 10.1%); with `rest_mass_scale` 0.5 distillation = played moves for the policy, better for the value (MSE vs results 0.379 vs 0.434); with 0.02 it is ahead on both (top-1 24.8%, NLL 2.45 vs 2.47; value 0.387); docs/ARCHITECTURE.md | supported at this scale (small policy margins); default `rest_mass_scale` 0.5 → 0.02; no strength claim | none (v3 is a separate format) |
| NNUE format version 4 (`exp/nnue-v4`) | A hidden stack (pairwise inputs, 16-32) after the accumulators evaluates better per position than one output layer | v1-3 bench identical; with a v4 network evaluate 33 → 117 ns, -21% nodes/s | exact engine = trainer reference on all platforms; strength needs a trained v4 and a v3 network on the same data, then an SPRT | merged as an opt-in format, not used by default | none: `train.py` and formats 1-3 untouched |
| Repetition rule as an option (`RepetitionRule`, from `exp/integration` `176da6c`, ported to `main` without the upcoming-repetition code) | Scores shown as evaluations should not be draws the laws would not give; the twofold heuristic stays the default for play (the laws' rule cost 17.6 ± 9.9 Elo, `exp/repetition-rule-head`) | default path: bench identical for `nags_enhanced`, `nags` (1466858), `nags_basic` (1417097) and `nags_fast` (1116474); `nags_datagen --threads 1` output byte-identical (40 games, text and binary); +0.08% instructions executed over the bench (valgrind) | board tests: the laws' rule against a direct count of earlier occurrences at distances 0-9 from the root and beyond the game, over 300 random games steered into repetitions and with null moves (a planted off-by-one fails it 1406 times, a window that ignores null moves 40 times), the knight shuffle; UCI tests of both rules on all four engines. An independent review found no defect; its two `Laws`-only findings were fixed before the merge (the batched MCTS evaluation cache skips repetitions for networks that read histories; changing the rule clears the transposition table) and `bench` always uses `Twofold`. No SPRT: the default searches exactly as before, and `Laws` is for analysis (`cp -36` at depth 12 on the example where `Twofold` says `cp 0`) | adopted as an opt-in option | none by default; `nags_datagen --repetition third` (opt-in) keeps the data format but ends some games later, so a data set made with it differs |
| Moves to go 20 (`exp/movestogo-20`; on `main` as `exp/movestogo-20-on-main-n8`) | NAGS finished games with part of its clock unused; a larger share per move buys middlegame depth | no bench change; `nags_datagen --threads 1` output byte-identical (datagen uses node limits) | SPRT [0, 10] at 3+0.03 on `8708040` (programme branch): H1, +9.4 ± 7.5 (3642 games). At 10+0.1 on `main` with network 8 (`309976d`), [−5, 0]: H1, +6.0 ± 7.4 (2680 games), so no loss at the longer control; the gain itself is not measured there (the interval includes 0). A 10+0.1 run with network 7 was stopped at 528 games (+4.6 ± 15.9) when `main` took network 8 and is not counted; another, on the programme branch with network 7 (`24dc875` against `8708040`), [−5, 0]: H1, +20.6 ± 12.1 (1218 games) | adopted | none (datagen output unchanged) |
| Quantization-aware training (`train.py --qat`, on `claude/upbeat-volta-95lzjz`) | Network 8 loses 9.4 cp to rounding (`docs/PC_RESULTS.md`); a network trained with the export's rounding in its forward pass loses none of it, so it should play better than the same training without | no engine change | Two fine-tunes of network 8 on the same 5.46M positions: the QAT export recovers 70% of the plain export's rounding loss (0.008716 against 0.008757; float 0.008699) but loses its SPRT [0, 10] at 3+0.03: H0, −10.9 ± 14.3 (922 games). With the bias-corrected export (H0, −2.9 ± 10.1 on the PC) the second time a smaller export error did not play better | not adopted: `--qat` stays an option, not a recommendation | none (opt-in; checkpoints compatible) |
| Draw scaling (`DrawScaling`, `72f5a7c`) | Network 8 scores most material-up draws without pawns as wins (`tools/nnue/tb_data.py measure`: KRvKB 8% right, KNNvK 1%), so the classical scaling rule should correct the search there | default bench unchanged (1528850), 1548643 with the option on | tablebase verdicts 75.0% → 97.5% on 2,100 positions; SPRT [0, 10] at 3+0.03: H0, −14.1 ± 15.5 (838 games) | rejected; the option was removed again (the code is in `72f5a7c`). Untested: a narrower rule (no pawns on either side) | none |
| Evaluation scale × 0.8 (a rescaled copy of network 8, SHA-256 `fa2d1e891dc798d5…`; on `claude/happy-gates-32pc0q`) | The search's margins are fixed in centipawns (`src/Tune.h`), so the size of a network's scores changes its strength even when its ranking of positions does not; network 8's scores are too large for the margins | no engine change; with the file 1528850 → 1260389, same nodes/s | Fixed 10,000 nodes a move against × 1.0 (evaluation multiplied in the engine): × 0.6 +35.4 ± 21.9 (600 games), × 0.8 +32.4 ± 17.3 (1,000), × 1.3 −37.7 ± 17.9 (1,000), × 1.67 −79.5 ± 18.0 (1,000). **Declared 2026-12-26, before the first game:** SPRT [0, 10] at 3+0.03, at most 8,000 games; only after H1, SPRT [−5, 0] at 10+0.1, at most 6,000. The file as `EvalFile` against the embedded network 8, both in the same `nags_enhanced` (`main` at `5a63226`), 3 games at a time on the 4-core VM, resign adjudication 4 moves at 1000 cp (both engines must agree, so the scale favours neither), 4,000 openings not used in the runs above (`make_openings.py --seed 2`, SHA-256 `ee418175640bbd06…`). The file: output weights and biases × 0.8, rounded, then each bucket's bias moved by the rounding's mean shift on 16,000 self-play positions (held out: mean shift 0.0 cp, mean error 5.9 cp). **Result at 3+0.03:** H1, +19.7 ± 13.8 (1076 games). **Result at 10+0.1:** H1, +6.0 ± 7.4 (2850 games): no regression, but a gain at this time control isn't shown. The gain shrinks as searches get longer (+32 at 10,000 nodes, +20, +6). The VM restarted after 2,630 of these games: the match continued from its log, and the three pairs in progress were played again. For about 11 minutes a build and other checks ran on the core the match left free | passed both matches; not the default network yet, which is the user's decision. The website's weaker bots, move review and evaluation bar use the engine's centipawns directly (`web/bots.js`, `web/review.js`, `web/app.js`), so adopting it changes them too | none on the formats; self-play by an engine that embeds it has scores 0.8 × as large, so a network trained on them must be swept on its own, not scaled by 0.8 again |

Experiments in this batch are each tested against `10d3d5a` and merged in
turn; the combination is checked by a final match of the new head against
`10d3d5a`.

`nags` benches like `nags_enhanced` (without the Python services the MCTS
arm does not run); before `nags` was rebuilt on FastBoard (see below) its
bench used the ray-based board and the hand-written evaluation.

Bench values before the singular-extension row are at the old default depth
(`nags_enhanced` 7); from that row on they are at depth 10. With the network
embedded, `nags_fast`, `nags_enhanced` and `nags` bench with NNUE;
`nags_basic` (ray-based Board) keeps the hand-written evaluation.

### Branch map (2026-10-24, against `main` at `b4baff0`)

Where every branch's work is, so that nothing accepted is left behind and
nothing rejected is retried without a new hypothesis. "In `main`" means its
content is there (merged, ported or cherry-picked), whatever the branch's
own history.

| Status | Branches |
|---|---|
| In `main` | `exp/lazy-picker`, `exp/faillow-ttmove`, `exp/node-tm`, `exp/correction-history`, `exp/singular-extensions`, `exp/search-correctness(-head)`, `exp/ep-hash(-head)`, `exp/losing-captures-last`, `exp/cont-history-4(-on-lcl)`, `exp/skip-quiets`, `exp/movestogo-20` (as `exp/movestogo-20-on-main-n8`), `exp/repetition-option` (as `integ/repetition-option`, without the upcoming-repetition code), `exp/cpp-graph`, `exp/phase1-inference`, `exp/phase2-hybrid`, `exp/gnn-v3`, `exp/gnn-history`, `exp/nnue-v4(-simd)`, `exp/phase6-decisions`, `exp/phase8-ladder`, `exp/e2e-bench`, `exp/tooling`, `fix/suite-tests-net-scale`, `claude/repository-audit-*` |
| Accepted elsewhere, not in `main` | the correctness fixes `fix/rules-draws` and `fix/qsearch-stalemate` (H1 together, +5.3 ± 7.1, in `integ/round3`); capture history (`exp/capture-history-on-mtg`, accepted on `claude/engine-programme` with network 7); ported as `exp/capture-history-on-main-n8` and tested against `main` with network 8: undecided at the cap (next row) |
| Rejected (keep as records) | `exp/probcut(-head)`, `exp/ttcapture-lmr(-head, -on-*)`, `exp/cutnode-lmr(-on-*)`, `exp/smp-vote(-head, -on-*)`, `exp/tt-eval-pruning`, `exp/qsearch-underpromotions(-head)`, `exp/singular-check-ext(-head)`, `exp/repetition-rule(-head)` (the laws' rule as default; the option is in `main`), `exp/rule50-scaling`, `exp/time-model` (both time controls) |
| Undecided, not adopted | `exp/capture-history-on-main-n8` (cap reached against `b4baff0`, +4.6 ± 4.7), `exp/lmp-depth8` (cap reached, +4.0 ± 4.9), `exp/upcoming-repetition(-head)` (no decision after 5100 games against `989184c`) |
| Untested | `exp/cutnode-lmr1-on-mtg`, `exp/cutnode-lmr1-on-x2` (a one-ply cut-node variant, planned before the two-ply one was rejected; it needs its own hypothesis before a test) |
| Superseded or diverged | `claude/engine-programme` (the network-7 development line: its moves to go 20 and capture history are covered above, the rest is in `main`); `exp/integration` and `exp/experiment-log` (their tooling and records reached `main` by other branches; the records of the capture-history, ProbCut and TT-capture tests on the head are copied above); `exp/movestogo-20-ltc` (its result is in the table above) |

### The NAGS hybrid

| Version | Match | Result |
|---------|-------|--------|
| Old controller (one thread shared by a bandit between alpha-beta and MCTS, ray-based board, hand-written evaluation; no Python services) vs `nags_enhanced` with network 4 | 60 games, 3+0.03 | +0 =2 -58 |
| Rebuilt controller without services | `nags_equals_nags_enhanced` test | identical bench node count (5365610 at depth 10) |
| Rebuilt controller with an untrained GNN and the meta-learner running, first version | 200 games, 3+0.03, 2 at a time | +2 =16 -182, 172 losses on time: the end of each move waited for the MCTS thread's in-flight network request (up to 3 s), and a 1 ms limit scaled to 85% became 0 ("no limit") |
| The same after the fix (MCTS only from `MctsMinTime`, pre-search time counted, network waits capped at a tenth of the hard limit) | 100 games, 3+0.03, 2 at a time | +32 =38 -30, +6.9 ± 53.1 (MCTS off at this speed; no time losses) |
| The same with `MctsMinTime` 0 (MCTS always on, untrained GNN) | 60 games, 10+0.1, 2 at a time | +12 =25 -23, −64 ± 62: the cost of the arm (15% less alpha-beta time, the GNN server competing for CPU, verified proposals up to 25 cp worse) when the network knows nothing |

Whether the hybrid can gain strength depends on a trained GNN, which has not
been trained yet.

The comparison to run once a network is trained at scale is
`tools/hybrid_eval.py gauntlet`: every arm (`hybrid`, `hybrid-opt`,
`nn-ab`, and `ab-2t`, `nags_enhanced` with two threads, the cores a hybrid
uses for its two arms) against `nags_enhanced`, with one GNN server for
all, the same openings in the same order (each played with both colours),
the same time control and hash for every engine, and results per arm with
95% intervals; it resumes after an interruption. At a time control where a
move gets less than `MctsMinTime` (1000 ms by default) the MCTS arms play
pure alpha-beta, and it says so: use 60+0.6 or longer, or
`--mcts-min-time`. With `--concurrency` N it needs about 3N cores (a
hybrid game runs alpha-beta, MCTS and the server's share).

#### The neural baseline: what a trained network has to show

Written down before a network trained at scale exists, so that its result
decides and is not interpreted afterwards. The question: does neural
guidance, either ordering alpha-beta's root moves by the network's prior
(`nn-ab`) or the hybrid's MCTS arm (`hybrid`, `hybrid-opt`), beat plain
alpha-beta with the same resources? If neither does, that is the evidence
to reconsider the architecture before adding features to it.

Equal resources: the same CPU search threads on both sides, the same time
control, hash, openings and order. `nn-ab` searches with one thread, like
`ab`; the hybrid arms with two (alpha-beta and MCTS), like `ab-2t`. The
GPU, and the server's thread that feeds it, come on top for the neural
side: if the neural search cannot win with them, it cannot win without.

1. **Readiness** (minutes, no games). `hybrid_eval.py accuracy` on held-out
   positions and `hybrid_eval.py decisions --positions 150 --movetime 2000`
   (both moves scored by a 2M-node reference). The MCTS arms go on to games
   only if the MCTS top move matches the reference within 10 points of the
   alpha-beta move's rate; the stand-in network matched 50.0% against
   85.3%, and a match would have measured the arm's time cost, not the
   network. `nn-ab` goes on to games regardless (it costs one round trip
   a move).
2. **Screening**, 400 games an arm (paired openings, 6-core PC: concurrency
   2), at 10+0.1 with `--mcts-min-time 0` and at 60+0.6 with the engine's
   default:

       python tools/hybrid_eval.py gauntlet --model M.pth --device cuda --arms nn-ab --baseline ab \
           --tc 10+0.1 --games 400 --concurrency 2 --out-dir nb_ab_10
       python tools/hybrid_eval.py gauntlet --model M.pth --device cuda --arms hybrid hybrid-opt \
           --baseline ab-2t --tc 10+0.1 --mcts-min-time 0 --games 400 --concurrency 2 --out-dir nb_2t_10

   and the same two with `--tc 60+0.6` (no `--mcts-min-time`).
3. **Confirmation**: an arm with a positive point estimate at either time
   control plays an SPRT [0, 10] against its baseline at that control
   (the same gauntlet command with that one arm, `--sprt 0 10` instead of
   `--games`, and a new `--out-dir`).

The verdict: neural guidance beats alpha-beta if an arm passes step 3.
If the network passes step 1 and no arm passes step 3, the architecture
does not pay for itself at this strength. A network trained at scale that
still fails step 1 is evidence of the same kind, about the network rather
than the search.

The reduction table alone was tested first, at 5+0.05, and stopped
undecided at +21.2 ± 21.9 after 674 games (LLR 1.29); it was then tested
together with the pruning at the faster 3+0.03 to get more games per hour.
