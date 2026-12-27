# NAGS Network 9: implementation brief

**For** Codex, in [Cossy179/NAGS](https://github.com/Cossy179/NAGS) · **Runs on** the Windows training PC ·
**Version 2**, 26 December 2026

This replaces the version of 25 December, which stays in history as the reference for work postponed here
(`git show 3f4cdb5:docs/NAGS_Network_9_Codex_Brief.md`). Facts about the repository were checked against `main`
at `5a63226`.

## Goal

A network that beats Network 8 in this repository's own matches. There are three ideas for getting there. Each is
tested on its own, in this order:

| Stage | Question | PC time | Ends when |
|---|---|---|---|
| 0 | Is everything settled that could spoil a long run? | a few hours | its four steps are done and the code is frozen |
| 1 | Does Leela teach better than NAGS's own 5,000-node searches? | 2 to 3 days | its matches are decided, either way |
| 2 | Does self-play from positions humans reach beat self-play from random openings? | about 1 day | its match is decided, either way |
| 3 | Do more data and a larger network help the winner? | up to 2 days a step | every step has been tried |

Don't build anything for a later stage early. A "no" is a result too: record it, drop that idea and carry on.

## Decisions the user has made

- **Lichess is an idea to test.** Network 9 doesn't have to contain any Lichess data.
- **Network 9 may learn from Leela (Lc0).** This is an exception to the NAGS-only rule in `docs/STRENGTH_PLAN.md`.
  Stockfish stays an opponent and a measuring stick: none of its scores, moves or positions are trained on.
- **Which jobs may share the PC** was left to this brief: see [Running two jobs at once](#running-two-jobs-at-once).
- **The stalemate match of 30 October:** its result isn't known yet. Stage 0 looks it up.

## What has been measured already

| Finding | What follows |
|---|---|
| Network 8's scores are too large for the search, whose margins are fixed in centipawns. At 10,000 nodes a move, scores × 0.8 gained 32 ± 17 Elo and scores × 1.3 lost 38 ± 18. The × 0.8 copy then passed both of its matches: +20 ± 14 Elo at 3+0.03, and no regression at 10+0.1 (+6 ± 7). Details are in `docs/TESTING.md` (experiment record, "Evaluation scale × 0.8"). | Each network plays at its own best [output scale](#setting-a-networks-output-scale). Otherwise a match between two networks partly measures their scales. |
| Labels fitted to game results would teach scores up to 1.3 times larger than NAGS's labels do. | Leela's labels are put on NAGS's scale before training. |
| An expected score stored in the records' 16-bit score field is off by 0.0003 at most. | The record format and the trainer stay as they are. |
| `nags_datagen` limits its searches by nodes, never by time. | A job running beside it changes its speed, not its games. |
| `--book` draws start positions at random, so some repeat. In a trial without random moves, 56 of 300 games exactly repeated an earlier one. | Stage 2 uses each start once. |
| Four king buckets with SCReLU scored −6.9 ± 12.5 Elo when trained on 8.9M positions and +48.6 ± 25.0 on 201.7M. | Designs are compared only at about 200M positions. |

## Rules

- "Rules for this machine" in `docs/PC_TASKS.md` (called the runbook below) apply, with the one exception that
  follows. In short: nothing is overwritten, long jobs start with `Start-Detached`, each match is declared in
  `docs/PC_RESULTS.md` and pushed before its first game, and every result is recorded, good or bad.
- H1 is a pass. H0 is a fail. A match that reaches its game cap undecided is not a pass.
- Work on a branch, one commit an item. Don't merge, publish or replace `nets/nags.nnue`: report, and the user
  decides. `run_round.py` copies a winning network over that file by itself, so don't use it here.
- New options are off by default, and default output stays byte for byte the same (`docs/COMPATIBILITY.md`). The
  C++ and Python tests pass before each commit.
- Networks, weights, games and logs stay out of Git.
- With each network, record the commit, its data, where its labels came from, the Leela network's SHA-256 if one
  was used, and its output scale.

### Running two jobs at once

The Ryzen 5 3500X has six cores and six threads, so the runbook's one-job rule stays, with one exception:

- **Allowed:** self-play with `--threads 5` while Leela labels shards that are already finished. The sixth core
  feeds the GPU.
- **Never:** anything beside a timed match, a fixed-node match, a speed test or GPU training.

One thread less costs self-play about 11% (1,301 against 1,465 positions a second, measured on this PC). If Leela
labels 1,000 positions a second, stage 1's data then takes about 32 hours instead of 49. In the first hour,
compare both speeds with their speeds alone. If either is below 70%, the overlap gains nothing: run them one after
the other.

## Setting a network's output scale

Do this for every new network before its first strength match.

1. Make copies at 0.5, 0.6, 0.7, 0.8 and 0.9 with `scale_net.py` (step 0.2).
2. Play each copy against the unscaled network: `tools/sprt.py --nodes 10000 --games 2000`, without `--sprt`. Each
   match takes about ten minutes or less.
3. Take the largest factor whose result is within 10 Elo of the best one, counting 1.0 as 0 Elo.

At fixed nodes a repeated opening replays the same game, and `nags_balanced.epd` has only 500 positions. Make a
book of 4,000 once and use it for every match below, unless a step says otherwise:

```powershell
& $PY tools\make_openings.py --engine $ENG --seed 2 --count 4000 --out runs\n9_openings.epd
```

## Stage 0: settle and freeze

**0.1 Look up the stalemate match.** `..\NAGS-fix\runs\stalemate_pc.cmd` on the PC names a `--dir`. Read
`result.json` and `nonreg.log` there and record the outcome in `docs/PC_RESULTS.md`.

- H1: ask the user whether to merge `06f55df`, before step 0.4.
- Stopped before a decision: run the same file again. It continues, for up to about 3 hours.
- H0, undecided at its cap, or no trace of it: carry on without the fix.

**0.2 Write `tools/nnue/scale_net.py`.** It copies a version 3 network file with its output layer multiplied by a
factor.

- Multiply the output weights and biases by the factor and round them. Then shift each output bucket's bias so
  that the copy's scores are, on average, exactly the factor times the original's, measured on 16,000 self-play
  positions. In a trial with Network 8 at 0.8, this took the average error on 8,000 other positions from 4.0 to
  0.0 centipawns.
- Refuse a factor that takes an output weight beyond ±128. The evaluation multiplies these weights by up to 255 in
  16 bits. Network 8's largest is already 127, so in practice the tool only shrinks scores.
- Work on the network file, not the checkpoint: `train.py --keep-best` keeps only the file for the best epoch.
- Test that a factor of 1 returns the same bytes, and that the engine's scores at 0.8 are 0.8 times the original's
  to within rounding.

**0.3 Add a move log to `nags_datagen`.** Leela also looks at the seven positions before the current one, and the
training records leave many positions out. This must exist before the long run, because a finished shard can't be
given its history afterwards.

- `--move-log on`, in shard mode only, writes `<out>.moves`: one line a game, with the game's number, its start
  position and every move in UCI notation, random opening moves included.
- Write a game's line after its records and before its index line. On a resume, a game without a complete line is
  played again, just as a game without its records is now.
- `<out>` and `<out>.games` are byte for byte the same with and without the log.
- Test a run stopped at several points and resumed, a start position with Black to move, and that replaying the
  log reproduces every stored record.

**0.4 Freeze.** Ask the user to merge the changes above. Then build `main` and run all tests. The benches must be
1417097, 1340613, 1528850 and 1528850, unless `06f55df` was merged. Replace the pinned `26b2d6c` in
`docs/PC_TASKS.md` with the new commit. (The runbook's check that a `git diff` prints nothing already fails today.
The files it lists are only the browser build, its tests and two website tools, which don't affect this work.)

- Build with the original Network 8 (SHA-256 `bd33cdaa…3c44`) embedded, even if its × 0.8 copy has been adopted by
  then. The generator decides in centipawns when a game is over and which openings to accept, so a rescaled
  network would quietly change those rules. CMake's `NAGS_NNUE_FILE` selects the file.
- The engine, the generator and the trainer don't change again until stage 1 is decided.

## Stage 1: does Leela teach better?

Three networks learn from the same positions of the same games, with the same settings and seed and Network 8's
design (`kb4-screlu-b8`). Only the score they learn from differs. The game's result keeps its weight of 0.25.

| Network | Learns from |
|---|---|
| `n9-nags` | NAGS's 5,000-node search score, as Network 8 did |
| `n9-leela` | Leela's evaluation of the position, without any search |
| `n9-blend` | the average of the two, as expected scores |

**1.1 Generate the games.** Follow section 6a of `docs/PC_TASKS.md`, with `--threads 5` and `--move-log on`: the
evaluation set first (seed 9999), then eight shards of 150,000 games (seeds 9101 to 9108), about 104M positions.
If those shards already exist without a move log, use them as they are and label them without history. Section 6's
warm-start networks can wait until this stage is decided.

**1.2 Pick candidate Leela networks.** Install the official Lc0 release for Windows and CUDA. Take one network of
each size from its [best-networks page](https://lczero.org/play/networks/bestnets/):

| Size | Names listed there | GPU memory |
|---|---|---|
| 1024 filters, 15 blocks | BT4-it332, BT4-1024x15x32h-swa-6147500 | about 4 GB |
| 512 filters, 15 blocks | t3-512x15x16h-distill-swa-2767500 | about 1.8 GB |
| 256 filters, 10 blocks | T1-256x10-distilled-swa-2432500 | about 1.6 GB |

`lc0 backendbench --weights=FILE` shows each one's speed on this card before any code is written.

**1.3 Write the labeller, `tools/nnue/leela_label.py`,** while step 1.1 runs. `lc0 leela2onnx` exports a network
to ONNX, and ONNX Runtime evaluates it in batches on the GPU. `onnxruntime-gpu` has a Windows build for Python
3.13, and `onnxruntime-directml` is the fallback. Install either in its own virtual environment. (Lc0's Python
bindings on PyPI are a source package from January 2024, with no Windows build.)

| Command | What it does |
|---|---|
| `check` | compares its values with `lc0.exe` on 1,000 positions, then times 10,000 positions at batch sizes 256, 512 and 1,024 |
| `label` | writes the raw win, draw and loss of every record of a finished shard to `<shard>.wdl` as 32-bit floats, and continues after a stop |
| `apply` | makes a training shard from a shard and its `.wdl` file, changing only the scores; `--scale` and `--blend` set how, and no GPU is needed |

- **Input:** 112 planes of 8 × 8. The current position and the seven before it take 13 planes each (own pieces,
  the opponent's pieces, a repetition flag). Eight more hold castling rights, colour, the fifty-move counter and a
  constant. The board is always seen from the side to move. `lc0 describenet` names the network's input format:
  support that one and refuse others. The reference is `EncodePositionForNN` in Lc0's `src/neural/encoder.cc`.
- **Missing history:** repeat the oldest known position, except before the normal start position, where nothing is
  filled in. This is Lc0's default (`HistoryFill=fen_only`).
- **Finding a record in its game:** by its fullmove number and side to move. Stop with an error if the replayed
  board differs from the record.
- **Output:** win, draw and loss, in that order, for the side to move. The expected score is win + draw / 2. With
  Black to move, White's is one minus that.
- **Stored score:** `round(scale × 400 × ln(p / (1 − p)))`, where p is White's expected score kept between 0.0005
  and 0.9995. The trainer turns a score s back into `1 / (1 + exp(−s / 400))`. With `--blend`, average that value
  of the scaled Leela score and of NAGS's score, and store the result the same way.
- **No silent fallback:** stop if the GPU isn't doing the work, unless the CPU was asked for.
- **Identity:** each `.wdl` file records the SHA-256 of the shard, the weights and the exported model, the runtime's
  version and the device. Refuse to resume if any of them has changed.
- **Tests** need neither a GPU nor Lc0: a tiny ONNX model on the CPU, skipped if ONNX Runtime isn't installed.
- Reuse `rescore.py`'s reading and writing of shards. Its opening comment says other engines' labels are never
  trained on, so add the exception there.

It is ready when both of these hold:

1. **It agrees with Lc0.** Take 1,000 positions of the evaluation set, including Black to move, castling rights,
   en passant and repetitions. Send `lc0.exe` the same games (`position fen … moves …`) and `go nodes 1` with
   `VerboseMoveStats` on. The `WL` value on its `node` line is win minus loss for the side to move. The mean
   absolute difference must be below 0.001 and none may exceed 0.01.
2. **It is fast enough.** Use the largest network that labels at least 700 positions a second, which is about 41
   hours for this stage. If none does, something is wrong: stop and report the speeds. Pause self-play during the
   speed test; it resumes where it stopped.

**1.4 Label** the evaluation set, then each shard once self-play has finished it.

**1.5 Put Leela's scores on NAGS's scale.** Run `apply --scale 1` on one shard and compare it with the original
using `rescore.py compare`. The "to base" column is the factor. Use it for every shard and the evaluation set, for
both `n9-leela` and `n9-blend`. Keep the comparison's errors by piece count for the report: they show where Leela's
labels fit the results better or worse than NAGS's.

**1.6 Train** the three networks with section 6b's command for network A, each with its own copy of the evaluation
set. Each takes about an hour. Their losses can't be compared, because each is measured against its own labels.
Then set each network's output scale.

**1.7 Play the matches** at 3+0.03 with section 6c's settings and the new book: SPRT [0, 10], at most 8,000 games.

| Match | Result |
|---|---|
| 1. `n9-leela` against `n9-nags` | H1: `n9-leela` leads. Otherwise `n9-nags` leads. |
| 2. `n9-blend` against the leader | H1: `n9-blend` leads. |
| 3. The leader against Network 8's × 0.8 copy, which passed its test (`network8-scaled-0.8.nnue`, SHA-256 `fa2d1e891dc798d5…`; the user has the file) | H1: play match 4. Otherwise this stage has no candidate, but stage 2 still uses the leader's kind of labels. |
| 4. The same pair at 10+0.1, SPRT [−5, 0], at most 6,000 games | H1: the leader is a candidate for the default network, and the user decides. |

If `n9-nags` still leads after match 2, the work with Leela ends and later networks follow the NAGS-only rule.

## Stage 2: do human starting positions help?

1. **Collect the starts.** A new tool, `tools/human_starts.py`, reads a monthly file of the
   [Lichess database](https://database.lichess.org/) (public domain, CC0) as a stream and writes positions only.
   - Keep games where both players are rated at least 2200, neither is a bot, and the time control is blitz or
     slower (base + 40 × increment of at least 180 seconds).
   - Take up to three positions a game between plies 8 and 40, at least ten plies apart.
   - Drop repeats, and positions that NAGS's static evaluation puts beyond ±200 centipawns.
   - 1.3% of games qualified in a sample of November 2026, so about 7 GB of that month's 31 GB should give the
     600,000 starts needed.
2. **Use each start once.** Add `--book-order sequential` to `nags_datagen`: game n starts from line n, and a run
   whose last game has no line is refused. A start that the opening check rejects is replaced by a random line, as
   now. In the trial that was under 1% of starts within ±200.
3. **Generate** four shards of 150,000 games, about 51M positions: section 6a's options with `--threads 5`,
   `--move-log on`, `--random-plies 0` and seed 9121 for all four. Give them `--first-game` 0, 150000, 300000 and
   450000, so that no two shards share a start. (Without random moves a game depends only on its start, so another
   seed would replay the same games.) Label them like stage 1's leader.
4. **Train `n9-human`** on these four shards and four of stage 1's (seeds 9101 to 9104), so that it sees as many
   games as the leader did. Set its output scale.
5. **Play it against stage 1's leader:** SPRT [0, 10] at 3+0.03, at most 8,000 games. Half of the openings come from
   random play and half from human games of another month, because either kind alone could favour one network.

H1: human starts stay in the recipe, and training directly on human positions becomes worth its own test.
Otherwise Network 9 is finished with Lichess.

## Stage 3: scale up the winner

One change at a time. Each new network plays the best one so far: SPRT [0, 10] at 3+0.03, then [−5, 0] at 10+0.1.
If it passes both, the next step builds on it. If not, drop the change and go on from the best network.

1. **Twice the data:** eight more shards of the winning recipe (seeds 9131 to 9138), made with the same engine and
   network, for about 210M positions. If human starts are part of the recipe, collect new ones.
2. **Eight king buckets** (`--king-buckets 8`, already supported) on the same data.
3. **Network format 4:** section 11 of the runbook, once `train_v4.py` has `train.py`'s safeguards (data hashes
   checked on a resume, no overwriting, evaluation sets).
4. **Search margins:** section 15 of the runbook (SPSA) with the final network, which tunes finely what the output
   scale sets coarsely.

Then measure progress against Stockfish at limited nodes with `tools/ladder.py`.

## Not now

| Postponed or dropped | Why |
|---|---|
| Training directly on Lichess positions | It needs a yes from stage 2. At a rating of 2400, 25M positions would take about six months of archives (181 GB), nearly all of it blitz. |
| A job queue, a dashboard and a command-line runner | Eight shards need only the detached jobs and resuming that already exist. |
| A new data loader with separate label files | The existing score field is accurate enough. |
| Mixing data sets on disk | `mix.py` needs 50 bytes of memory a position, so 16 GB is enough for about 250M. |
| Fixing the win rule that can count both colours' scores in one streak | The flaw is real, but it decided none of 2,889 games checked. |
| Choosing positions for deeper NAGS searches by win probability | It matters only if NAGS's own labels win stage 1. |
| A baseline match against unrestricted Stockfish | It would win nearly every game, so the match would measure little. |

One trap for later: `tb_data.py generate` and `measure` share a default seed, so testing would reuse the training
positions (400 of 400 in a check). Generate with `--seed 43001` and measure with `--seed 43002`.

## To confirm on the PC

These couldn't be checked when this was written:

- **Leela's speed on an RTX 3060.** No published figure was found.
- **Lc0's current option names.** The ones here come from its source of January 2024: check `lc0 --help`.
- **The names and sizes in step 1.2,** which were read through a search engine.
- **The licence of Leela's network files.** Its training data is under the Open Database License. Record what the
  download page says before publishing a network trained with them.
- **Tournament rules** about networks trained on another engine's evaluations. Check them before entering an event.

## What to report after each stage

- The decision of every match, with its final status line and forfeits.
- Each network's file name, SHA-256 and output scale, and where it is stored.
- Measured speeds: positions a second for self-play and labelling, alone and together.
- Anything skipped or different from this brief, and why.
- The exact command that starts the next stage.
