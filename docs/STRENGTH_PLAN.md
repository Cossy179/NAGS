# Programme: much greater strength

Top-engine strength needs a better evaluation, a better search and sustained testing together. More
positions from the same teacher may only preserve the same weaknesses. This document turns that into
twelve lines of work, in priority order. For each it gives the evidence, the tools, and the experiment
with its decision rule. Each rule is written down before the experiment runs.

The starting point is **network 8** on `integ/round3` (bench 1528850). It rates 3115 ± 31 on
Stockfish's `UCI_Elo` scale on the Windows PC, a scale whose top is nearly reached. On the node ladder
an older build needed about **32 times Stockfish 16's nodes** for the same results: `989184c` with
network 7 rated −13 ± 37 at 256k nodes against sf16 at 8k-32k. That figure is for network 7, so
refreshing it for network 8 is the first measurement (item 11, step 1). It is also the best reason to
judge every change by the quality of its decisions per node, not only by self-play.

**Everything NAGS learns comes from NAGS.** Its training labels and the moves of its training games come
from NAGS's own searches, so NAGS stays its own engine and can enter any tournament or rating list. Other
engines (Stockfish's ladder, calibrations, suites, the mistake census) are opponents and measuring sticks
only. No score, move or position chosen by another engine goes into training data. Two exact sources are
allowed:

- Syzygy tablebase results: the game-theoretic result of a position under the rules, which NAGS already
  probes in play.
- Start positions from human games (opening books).

**Exception for Network 9 (the user's decision, 2026-12-26).** Network 9 may also learn from Leela Chess Zero's
evaluations of positions from NAGS's own games, to test whether Leela is a better teacher
(`docs/NAGS_Network_9_Codex_Brief.md`). The rest of the rule stands: the games are NAGS's, and nothing from
Stockfish is trained on. A NAGS-only network is trained on the same games as the control. A network that learned
from Leela no longer comes from NAGS alone, so its origin is recorded with it, and an event's rules are checked
before it is entered. If Leela's labels do not win their match, the exception ends.

The rules of `docs/TESTING.md` hold throughout:

- Only an SPRT decides strength. Gain tests use [0, 10] at 3+0.03 with an 8,000-game cap.
  Non-regression checks use [−5, 0] at 10+0.1 with a 6,000-game cap.
- Changes that affect scaling get an LTC check.
- Every test is recorded, whether it passes or fails.

What must not change is in `docs/COMPATIBILITY.md`. Commands for the training PC are in
`docs/PC_TASKS.md` (round 4, pinned to `main` `26b2d6c`). This round's VM measurements are under "Results so far" at the end.

| # | Line of work | What exists now | Next experiment | Where |
|---|---|---|---|---|
| 1 | A stronger teacher: NAGS searching deeper | `nags_datagen --relabel-nodes/--relabel-select`; `tools/nnue/rescore.py` with `nags_enhanced` | deeper NAGS labels against NAGS's 5000-node labels on the same games, then at equal CPU against more games | PC (CPU days) |
| 2 | Quantization-aware training | `train.py --qat`; `quant_error.py` reports the export's loss | VM: H0, −10.9 ± 14.3 against a plain fine-tune; at scale on R9 only if cheap | PC (optional) |
| 3 | Data composition | `tools/nnue/mix.py` (report, build, book); `nags_datagen --book` | mixtures of retained and fresh data, with and without targeted books | PC |
| 4 | Search tuning for network 8 | `src/Tune.h` + `tools/spsa.py` (`exp/spsa-tune`, merged here) | SPSA in groups of 2-4 parameters, then SPRTs on other openings and at 10+0.1 | VM or PC (CPU) |
| 5 | The v4 architecture, properly | `train_v4.py`, engine support for format 4 | v3 and v4 on identical data: fixed-node quality and equal-time strength | PC |
| 6 | Richer cheap input features | design notes below | one feature family at a time, update/refresh cost first | later |
| 7 | Endgame supervision | `tools/nnue/tb_data.py` (generate, measure) | tablebase positions in the training mix (a hand-written draw scaling lost: H0, −14.1 ± 15.5) | PC + VM |
| 8 | Search mistakes, systematically | `tools/mistakes.py` (collect, summary, EPD) | a census on positions from real games; the largest class decides the next change | VM |
| 9 | The training bottleneck | `train.py --ft-impl fused` | the 3060's `--profile` for each path; adopt the faster one | PC (20 min) |
| 10 | Parallel search, measured | Threads=2: +107.5 ± 14.0 (time doubling +165.4) | nodes/s, time to depth and redundant work at 1/2/4 threads; equal-time SPRT at 4 | PC |
| 11 | Independent testing | `tools/ladder.py`, `tools/calibrate.py`, `tools/suite.py` | network 8 on the node ladder; higher rungs; other engines; more openings; longer controls | VM / PC |
| 12 | GNN / hybrid, conditional | the neural baseline protocol (`docs/TESTING.md`) | nothing until a network trained at scale passes its readiness step | - |

## 1. Learn from a stronger teacher: NAGS searching deeper

**Why.** Every network so far learned from NAGS's 5000-node searches. More of those positions teach more
of the same judgement, including its errors. A deeper search by NAGS itself is a stronger teacher that keeps
the engine its own (see the policy above). Its labels cost more per position, though, so they have to beat
the same CPU time spent on more 5000-node games.

**Tools.**

- `nags_datagen --relabel-nodes N --relabel-select disagree:CP|random:P` relabels chosen positions with a
  deeper search while the games are played. Measured on 100 games: `disagree:200` chooses 16.8% of the
  positions and changes their labels by 210.7 cp on average; a random 15.6% changes by 66.6 cp
  (`docs/NNUE.md`).
- `tools/nnue/rescore.py label` relabels whole games of existing indexed shards with `nags_enhanced` at
  any node count, resumably. `rescore.py compare` sets label sets of the same games side by side: their fit
  to the game results, the factor between their scales, their difference and their cost per position.
  The tool accepts any UCI engine, so it can measure how far other engines' scores differ. By the policy,
  only NAGS's labels are trained on.

The records hold no castling rights, en-passant square or move counters. `rescore.py` infers castling from
kings and rooks on their home squares, which differs from the real rights in 3.8% of positions (25,177
positions of 300 games). `--relabel-nodes` labels during play and needs no such inference.

**Experiment** (`docs/PC_TASKS.md` §7). Deeper labels are made during play, so the positions are exact:

- `--relabel-nodes 40000 --relabel-select disagree:200` and a random share of equal **measured** compute (datagen's
  cost line), on the games of seeds 9101-9103;
- a plain arm of as many more R9 shards as cost the same in total;
- each trained from scratch with identical settings.

SPRT [0, 10] at 3+0.03: `dis` against `rnd`, then `dis` against the equal-compute plain arm.

**Decision.** Deeper labels become the way later rounds label only if they beat the same compute spent on more
games (`dis` against `plainK`, H1). Otherwise depth beyond 5000 nodes is not worth its cost as a label, and the
work goes to data composition (item 3).

Offline relabelling of existing shards (`rescore.py`) reads only shards made with `--record-state on`, which the R9
shards are. It stays a measuring tool until this in-game experiment has decided.

## 2. Quantization-aware training

**Why.** Network 8 loses 9.4 cp on average to the export, with a +5.8 cp bias. In output bucket 7 (the
opening) the loss is 21 cp. Nearly all of it is the rounding of the weights; the integer arithmetic adds
0.51 cp (`docs/PC_RESULTS.md` §3). The bias correction removed the bias and a third of the error and
still played −2.9 ± 10.1 (H0). So lower error alone is not enough, and only games decide.

**Tool.** `train.py --qat` rounds parts of the network to the export's integer grid in the forward pass,
with straight-through gradients:

- the feature-transformer rows with the king-bucket factor folded in, exactly as the export folds them;
- the feature biases;
- the output layer.

So the network trained is the one the engine runs. Its forward pass equals the exported weights in
floating point to 1e-4 cp, and the engine's integer evaluation to within its truncations (1 cp). Both
are tested in `tests/python/test_train_qat.py`. QAT is meant as a fine-tune (`--init-from`), with the
same data and settings as a plain fine-tune it is compared with. `quant_error.py` now also reports each
evaluation's loss against the labels, which compares two networks' exports on equal terms.

**Experiment.**

- VM, now: network 8 fine-tuned on 5.4M fresh positions, plain (P) and with `--qat` (Q), with identical
  settings otherwise. Measure the export's loss on a held-out evaluation set, then play SPRT [0, 10]
  Q against P at 3+0.03.
- PC (§13): the same on R9, as arm D next to §6's B (warm start, 20 epochs) and C (warm start, 10
  epochs).

**Decision.** `--qat` becomes the recommended setting for the last epochs of a training run only if
both hold:

1. its arm beats the plain arm by SPRT [0, 10] at 3+0.03;
2. the winner passes [−5, 0] at 10+0.1.

A lower export loss without a match result changes nothing.

## 3. Training-data composition

**Why.** Network 8 learned from 201.7M positions of one engine's self-play, all of it after 8 random
plies from the start position. A 200,000-position sample of fresh network-8 self-play is:

| Category | Share of positions |
|---|---|
| Pawn endings | 0.5% |
| Material two or more pawns apart | 35.8% |
| Level material with different pieces | 7.3% |
| Positions occurring more than once | 0.5% |

The data covers some phases and imbalances thinly. Near-duplicates are not the problem in this data,
though they would be in data from a narrow book.

**Tools.**

- `tools/nnue/mix.py report` gives the composition of a data set.
- `mix.py build` mixes sources in given shares, by whole games, keeps at most `--max-copies` records of
  any position, and writes the games in random order with an index.
- `mix.py book` draws start positions of a kind from existing data: imbalanced material, pawn endings,
  a piece range, and so on.
- `nags_datagen --book FILE` starts games from such positions. Without `--book` the output is
  byte-identical to before.

A book of 2,000 imbalanced positions gave games with material two or more pawns apart in 63.6% of
positions instead of 35.8%. Other targeted sources:

- the EPD of `tools/mistakes.py summary`, positions NAGS got wrong (collected with NAGS itself as the
  reference, the default, when the positions go into training);
- `tools/make_openings.py --pgn` on human or correspondence games (unfamiliar openings);
- `tools/nnue/tb_data.py generate` (endgames, item 7).

**Experiment** (§10). Mixtures of the same size, about 100M positions, each trained with the same
design and settings:

| Mixture | Contents |
|---|---|
| M0 | R9 only |
| M1 | 50% R9, 50% network 8's data |
| M2 | M1 with 10% replaced by targeted data: imbalanced and unfamiliar-opening books, tablebase endgames |
| M3 (later, if M2 wins) | M2 with `--max-copies 1` |

Compare evaluation-set losses by piece count and the endgame accuracy (item 7), then play SPRTs of M1
against M0, and of M2 against the better of the two. Network 8's old data has no game index. `mix.py` takes it
in blocks that it writes first, and the trainer splits validation after them, so none of its games is on both
sides of the split.

**Decision.** A composition is adopted for the next round only by SPRT. A mixture that wins on loss but
not in games changes nothing.

## 4. Tune the search for the new network

**Why.** The search's margins were tuned by hand against networks 5-7, and network 8 evaluates
differently. `exp/spsa-tune` (merged into this branch) makes 13 constants UCI options in a
`-DNAGS_TUNE=ON` build. In a normal build they stay compile-time constants and the bench is unchanged.
`tools/spsa.py` runs fishtest's schedule.

**Experiment.** SPSA in small groups, so each group converges within its budget:

| Group | Parameters |
|---|---|
| A | LMR base and divisor, history divisor |
| B | reverse futility and futility margins |
| C | null-move reduction terms |
| D | SEE pruning margins |
| E | singular and double-extension margins |

Each group runs about 2,000 iterations of 4 pairs at 3+0.03, which is about 14 hours on the 4-core VM.
Then each tuned set must pass three tests:

1. SPRT [0, 10] against the defaults in the tuning build, with openings not used in tuning (another
   `--seed`, or a second book);
2. once its values are copied into `src/Tune.h`, the normal-build SPRT [0, 10] at 3+0.03;
3. [−5, 0] at 10+0.1.

**Decision.** A group's values are kept only if all three pass. A group that fails is not re-tuned
without a new hypothesis.

## 5. Test the v4 architecture properly

**Why.** Format 4 (a 16-32 hidden stack after the accumulators) costs 21-26% of nodes per second with
untrained networks. Trained networks are sparser, so faster. The 512-wide v3 network fitted better and
lost 48 Elo to its speed. A v4 network has to evaluate well enough to pay for its speed, and only a
like-for-like comparison shows whether it does.

**Experiment** (§11). Train `train.py` (v3, network 8's design) and `train_v4.py` (pairwise, 16-32) on
the same R9 data, with the same epochs, batch and learning rate, both from scratch. Then:

1. fixed-node SPRT [0, 10] at 20,000 nodes: the quality of the evaluation alone;
2. equal-time SPRT [0, 10] at 3+0.03: whether it pays for its cost;
3. if step 2 passes, [−5, 0] at 10+0.1.

`train_v4.py` has no `--eval-set`, so the comparison is by matches.

**Decision.** v4 becomes the default design only if step 2 passes. If step 1 passes and step 2 fails, the
next work is v4's inference speed, not more v4 training.

## 6. Richer, inexpensive input features

**Why.** The 768-feature (×4 king buckets) input knows where each piece is but not how pieces relate.
Engines that added threat inputs (which pieces attack which) or pawn-structure inputs gained from them.
Each such feature costs incremental-update time, and that cost is paid at every node.

**Plan, not started.** Work on one feature family at a time, behind a new format version, so formats 1-4
are untouched:

1. Prototype the features in the trainer only, and measure the loss gain on R9 at equal epochs.
2. Implement the incremental update. Measure `speedtest` (update, refresh) and bench nodes per second
   before any games.
3. Run the equal-time SPRT as in item 5.

Candidates, cheapest first:

- passed and isolated pawns as extra features: these change only on pawn moves and captures;
- "piece attacked by a lower-valued piece" bits: these change on most moves.

This waits for items 1-3: a new input needs a new network trained at scale anyway, so it should be
trained on the better data.

## 7. Endgame supervision

**Why.** `tools/nnue/tb_data.py measure` asks, per material, whether NAGS's score at 10,000 nodes
(without tablebases) says the tablebase's result. A score beyond ±100 cp counts as a win or loss,
within it a draw. Network 8 is right in 75.0% of 2,100 random quiet 3-4 piece positions. Its errors are
concentrated in draws with a material advantage:

| Material | Right | Errors |
|---|---:|---|
| KQvKR, KRPvK, KBNvK | 100% | |
| KPvK, KPvKP, KBPvK, KNPvK, KRvKP, KQvKP | 95-99% | |
| KNvKP | 73% | mostly draws scored as wins or losses |
| KBvKP | 68% | mostly draws scored as wins or losses |
| KRvKN | 18% | draws scored as wins or losses |
| KRvKB | 8% | draws scored as wins or losses |
| KNNvK | 1% | all draws scored as wins or losses |

These are the positions where a material count misleads. The training data rarely contains them, and
its result labels come from adjudicated self-play.

**Tool.** `tb_data.py generate` writes random legal quiet positions of chosen materials. Each has the
tablebase result under the fifty-move rule (cursed wins and blessed losses are draws, as at a halfmove
clock of 0) and NAGS's search score without tablebases, as 32-byte records ready for `mix.py build`.

**Experiment.**

1. Measure on 5-piece materials on the PC, with the 3-4-5 tables, to choose the materials that matter
   (KRPvKR, KRvKB with pawns, KBPvKB, KNPvKB and others).
2. Add 1-2% tablebase positions to mixture M2 (item 3).
3. Track `measure` per material for every new network, next to the evaluation set's loss by piece
   count.
4. In parallel, an evaluation experiment, now done: the UCI option `DrawScaling` (commit `72f5a7c`, removed
   again after its SPRT). It scaled the network's score towards zero when the side it favours has no pawns
   and at most a minor piece more: by 4/64 if the other side has at most a minor piece, otherwise by 14/64,
   and to 0 for a lone minor piece. It also scored two knights against a bare king as 0. On the same 2,100
   positions with `measure` it raised the share right from 75.0% to 97.5%:

   | Material | Off | On |
   |---|---:|---:|
   | KRvKB | 8% | 100% |
   | KRvKN | 18% | 94% (9 wins now called draws) |
   | KNNvK | 1% | 100% |
   | KBvKP | 68% | 97% |
   | KNvKP | 73% | 93% |
   | the others | unchanged within ±2 positions | |

   **SPRT, on against off in the same binary, [0, 10] at 3+0.03: H0** after 838 games, +183 =438 −217,
   **−14.1 ± 15.5**. Right endgame verdicts did not make a stronger engine.

   Not tested, a new hypothesis: the rule also fires where only the other side has pawns (rook against
   bishop and pawns), and the score jumps when the last pawn goes, which can unsettle the search. A narrower
   rule would scale only when neither side has pawns. It is not worth a test before the data route (step 2)
   has been tried, which teaches the network these positions instead.

**Decision.** By SPRT, as always. `measure` is a regression check and a diagnostic, not a strength
claim.

## 8. Find search mistakes systematically

**Why.** Self-play shows that a change helps, not where NAGS goes wrong. A census of mistakes against a
deeper reference shows where its decisions fail.

**Tool.** `tools/mistakes.py collect`. NAGS chooses a move with N nodes. A deeper reference scores that
move and its own best move, each by searching the position after it (NAGS ignores `searchmoves`). A loss of
at least `--threshold` is a mistake, and each mistake is classified by what fixes it:

| Class | What fixes it |
|---|---|
| time | more nodes (4N, 16N) find a good move |
| selectivity | NAGS, searching the positions after both moves with N nodes each, values the reference's move higher (ordering, pruning or reductions at the root kept it from being searched as deeply) |
| evaluation | neither: NAGS misjudges where the move leads |

`summary` breaks the classes down by phase and by kind of move, and writes the mistakes as an EPD suite
for `tools/suite.py run`.

**Experiment.** A census on positions from real games: PGNs of 10+0.1 matches against the ladder, N =
40,000 nodes, Stockfish 16 at 2M nodes as the reference, `--ref-scale` from item 1's fit. The largest
class decides what to work on next:

- time: the soft limit (`tools/decision_data.py` measures allocations);
- selectivity: the pruning or reduction rule involved, tested with `NAGS_STATS` counters and SPRT;
- evaluation: the mistake positions go into the data (item 3), found again with NAGS as the reference and
  labelled by NAGS's deeper search (item 1).

## 9. Optimise the measured training bottleneck

**Why.** On the 3060, the backward pass is 68% of a kb4 batch (22.45 of 32.94 ms). Reading the loss
less often saved 0.9%. The `embedding` path looks up 64 rows per perspective: 32 piece slots, padding
included, plus their 32 factor rows. Its gradient is scattered over all of them, twice per position.

**Tool.** `train.py --ft-impl fused` folds the factor rows into the bucket rows once per batch, as the
export does. It then makes one `embedding_bag` call over both perspectives' pieces only. It computes the
same outputs and gradients to float rounding, with the same parameters and checkpoints, so a run can
switch paths on `--resume`. On the 4-core VM (kb4 + SCReLU, batch 16384): 28,400 → 40,400
positions/s; backward 301 → 193 ms a batch; forward 184 → 104 ms. QAT adds about 5%.

**Experiment** (§9). `--profile 200` on the 3060 with each path, then one epoch each, three times, alternating.

**Decision.** The fused path becomes `run_round.py`'s default only if both hold in each of the three pairs:

1. it is at least 1.2× faster per epoch;
2. its validation loss after one epoch is within 0.5% of the embedding path's. Precision experiments
(bf16) come after, and only for the output layer: the accumulators sum about 30 weights at a resolution
of 1/255, more than bf16's 8-bit mantissa can hold.

## 10. Improve parallel search after measuring it

**Why.** A second thread is worth about 65% of a time doubling (+107.5 against +165.4). Lazy SMP loses to
redundant work and contention in the shared table, and aggregate nodes per second overstates its value.

**Experiment** (PC §8).

1. Measure at 1, 2 and 4 threads on 20 positions: nodes per second, time to depth 20, and the fraction
   of TT probes that hit an entry written by another thread (a `NAGS_STATS` counter to add).
2. Play the equal-time SPRT of 4 threads against 1, next to the time-quadrupling match.

A change (for example, helper threads starting at staggered depths, or skipping depths another thread
already searches) is judged by the 4-thread equal-time SPRT, never by nodes per second.

## 11. Expand independent strength testing

**Why.** Self-play gains carried over to Stockfish at a third to all of their size (`docs/TESTING.md`).
The `UCI_Elo` scale ends at 3190, where NAGS now scores about 45%.

**Steps.**

1. Refresh the benchmark: rate network 8 on the node ladder (`ladder.py rate --nodes 256000` against
   sf16-8k/16k/32k). This is the like-for-like comparison with network 7's −13 ± 37.
2. Anchor the higher rungs (64k-512k) and rate at 10+0.1 against the rungs near NAGS.
3. Add unrestricted opponents with published CCRL ratings as rungs (any UCI engine can be one), with a
   broader opening set (`make_openings.py --pgn` on correspondence games) and 60+0.6 for the final check
   of a round.

**Schedule.** Steps 1-2 for every network that replaces `nets/nags.nnue`, and step 3 once per round.

## 12. Keep the GNN/hybrid conditional

The neural baseline protocol in `docs/TESTING.md` stands unchanged. No work on the hybrid's search until
a GNN trained at scale passes readiness: its MCTS top move matches the reference within 10 points of
alpha-beta's rate. Even then, an arm must pass the [0, 10] confirmation against alpha-beta with the same
CPU threads. The work in items 1-11 improves the alpha-beta engine that any hybrid would have to beat.

## Results so far

Measured on the 4-core VM (Intel Xeon, 2.1 GHz, no GPU) on 2026-10-30, with network 8 on this branch
(bench 1528850).

- **Node ladder (item 11, step 1):** network 8 at 256,000 nodes a move rates **172 ± 36** on the sf16-nodes
  scale (100 games a rung):

  | Rung | Result for NAGS | Elo |
  |---|---|---:|
  | sf16-8k | +59 =30 −11 | +182 ± 60 |
  | sf16-16k | +26 =47 −27 | −3 ± 48 |
  | sf16-32k | +10 =36 −54 | −164 ± 49 |

  `989184c` with network 7 rated −13 ± 37. So NAGS now needs about **16 times** Stockfish 16's nodes for the
  same results, not 32: a doubling of efficiency, probably nearly all of it network 8 (the search changes since are
  correctness fixes). The 8k rung is now too weak to
  rate against. The next ladder needs the 64k-512k rungs anchored (step 2).
- **Label pilot (item 1, a measurement only):** under the policy above, Stockfish's labels are not trained on.
  The pilot shows how NAGS's own deeper labels relate to its 5000-node ones, and how far another engine's
  scores are from both. 60 games of seed 9202 (4,481 positions in every set), relabelled by Stockfish 16
  and by NAGS, each at 200,000 nodes, 4 processes at once on the 4 cores. Fit = mean squared error of
  σ(score/K) against the game result, at each set's best K:

  | Labels | Engine time / position | Best K | Fit | Fit, ≤10 pieces | Fit, 21-32 | Factor to base scale | Mean diff to base (scaled) | Correlation with base |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | NAGS, 5000 nodes (base) | - | 240 | 0.05603 | 0.01623 | 0.08383 | 1.00 | - | 1.000 |
  | Stockfish 16, 200k | 374 ms | 158 | **0.05432** | **0.00778** | 0.08512 | 1.52 | 199 cp | 0.752 |
  | NAGS, 200k | 110 ms | 269 | 0.05671 | 0.01352 | 0.08682 | 0.90 | 99 cp | 0.972 |

  Stockfish was 3.4 times slower per node than NAGS here. Equal engine time with Stockfish at 200k is NAGS at
  about 680k nodes, which section 10a of the PC tasks sets exactly. Its labels predict these games' results
  better than NAGS's, although the games are NAGS's own. In endgames its error is half of NAGS's, which agrees
  with the tablebase finding below. They are also far from NAGS's labels (correlation 0.75): different
  information, as item 1 hoped. NAGS's own 200k labels fit the 5000-node games' results slightly worse than
  the 5000-node labels do.

  Caveats: 60 games, so the positions within a game are correlated, and this is no strength result. Only the
  PC experiment's networks and their SPRT decide. 201 of 4,683 positions (4.3%) were dropped because
  Stockfish scored them as mates, against 35 for NAGS.
- **Mistake census (item 8):**
  - Setup: 300 positions from the 300 ladder games above. NAGS chose with 40,000 nodes; Stockfish 16 at 1M
    nodes was the reference (`--ref-scale 1.6`, threshold 50 cp).
  - Result: **48 mistakes (16.0%)**. Median loss per class:

    | Class | Count | Share | Median loss |
    |---|---:|---:|---:|
    | time | 27 | 56% (19 fixed with 4N, 8 with 16N) | 101 cp |
    | selectivity | 10 | 21% | 154 cp |
    | evaluation | 11 | 23% | 90 cp |

  - Evaluation mistakes: NAGS's depth-1 search already prefers its own move by 62 cp (median).
  - By phase: 23 of 99 positions with 11-20 pieces, 20 of 98 with 21-32, 5 of 103 with at most 10.
  - 42 of the 48 reference moves are quiet.
  - The first classification used `searchmoves`, which NAGS ignores (`src/Uci.cpp`). It reported no
    selectivity mistakes. `mistakes.py` now values a move by searching the position after it, with any
    engine. `mistakes.py reclassify` recomputed these 48 rows; the time class needed no change.
  - Reading: half the mistakes at this budget are cured by more search, so time allocation still matters
    most (`tools/decision_data.py`). The rest split evenly between root selectivity and evaluation.
  - 48 cases support no stronger claim. The census to act on is on positions from 10+0.1 games, with more
    of them.
  - `runs/vm/mistakes.epd` (not committed) holds the positions as a suite.
- **Endgames (item 7):** 75.0% of 2,100 tablebase positions right (table above).
- **Data composition (item 3):** the network-8 self-play composition and the imbalanced book's effect
  (above).
- **Training speed (item 9):** the CPU profile above. With the CPU otherwise idle, a fused epoch over 5.46M
  positions took 62-63 s (about 87,000 positions/s); with `--qat`, 62-69 s.
- **QAT (item 2):**
  - Setup: network 8 fine-tuned twice on the same 5.46M fresh positions (seeds 9201-9202, 30,000 games each
    by the network-8 engine at 5000 nodes). Both runs: 2 epochs, lr 1e-4 cosine, `--ft-impl fused`,
    `--init-from nets/nags.nnue`. P plain, Q with `--qat`.
  - Loss against the labels (λ 0.75) on 100,000 positions of the evaluation set (seed 9299, 1,500 games, not
    trained on), as the engine computes each export:

    | Network | Export (engine) | Float network |
    |---|---:|---:|
    | network 8 | 0.009317 | - |
    | P | 0.008757 | 0.008699 |
    | Q | 0.008716 | 0.008718 (rounded by design) |

  - Rounding costs P 12.6 cp on average (bias +3.5) and 0.000058 of loss. Q's export recovers 70% of that
    loss. Q's own weight-rounding error is 0 by construction; only the 0.51 cp of integer arithmetic is left.
  - Both fine-tunes have a lower loss than network 8 on positions like their training data. That is no
    strength claim: an evaluation set from the same engine and settings favours them.
  - **The SPRT: H0.** Q against P, [0, 10] at 3+0.03: +200 =493 −229 after 922 games, **−10.9 ± 14.3**
    (LLR −2.95).
  - This is the second time a smaller export error did not play better. The first was the bias-corrected
    export, −2.9 ± 10.1. Rounding is not a bottleneck at network 8's level that these fixes can buy back.
    `--qat` stays an option, not a recommendation, per the decision rule.
  - The PC's arm D (§13) is now optional. It is still cheap next to §6's B (an hour of GPU), and it tests
    QAT at scale (104M positions, 20 epochs), where the outcome could differ. If it is run and fails too,
    this line of work is closed.
