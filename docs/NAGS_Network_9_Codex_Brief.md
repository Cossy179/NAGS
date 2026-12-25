# NAGS Network 9 — Codex implementation brief

**Repository** [Cossy179/NAGS](https://github.com/Cossy179/NAGS) · **Target** Windows training PC · **Prepared** 25 December 2026

## Instructions for Codex

Implement a complete, testable Network 9 training pipeline in this repository. Use the Lichess Open Database for the full training programme, including the production dataset. Run NAGS self-play on the CPU while Leela Chess Zero (Lc0) evaluates positions on the GPU. Train an efficient NAGS NNUE candidate from the resulting data. Keep the deployed chess engine self-contained, with no Leela, Python, GPU or internet dependency during play.

Start by reading this entire brief, inspecting the live checkout and relevant repository instructions, and recording the base commit. Then implement, test and document the changes in working increments. Continue past planning. Use existing components where possible. Separate the data pipeline, training changes and search experiments into reviewable commits. Preserve unrelated work, old training runs and the released Network 8. Keep bulk data, weights, local paths, logs and generated binaries out of Git. Do not publish, merge or replace the default network automatically.

The goal is to make NAGS competitive with unrestricted Stockfish and the strongest other engines. Report measured results and uncertainty. A billion positions, better prediction accuracy or a larger network alone cannot establish playing strength.

### Scope and operating modes

- **Full mixed run, recommended.** Use Lichess standard rated games as the sole default human archive at every scale. Include direct positions from human games, positions reached by NAGS continuing those games, and independent NAGS self-play. Add exact Syzygy labels where available.
- **Lichess-only run.** Support a configuration using exclusively positions extracted directly from the standard rated archive. Score them with Leela and optionally NAGS. Disable self-play as a source, including continuations. No other game collection is required.
- **NAGS-only control.** Preserve the current independent training path, existing defaults and compatibility promises. This baseline is required to measure the contribution of the new sources and teacher.
- **Optional tournament archive.** Lichess Broadcasts contains over-the-board games, including titled professionals and lower-rated participants. Keep it separate, disabled by default, with explicit source and licence tracking. Do not call all highly rated online players professionals.
- **Scale.** Make all available standard months selectable. “Full training” means Lichess remains in the final model’s data. Offer an all-month scan with a frozen source manifest. A routine launch must not silently download the entire archive. Show the estimated bytes, free space, time and position target before a large run. Never silently switch sources when a target is short.

This explicitly extends the NAGS-only policy for the Network 9 external-teacher experiment. Update the relevant policy and status documents so older experiments retain their original meaning. Record the origin of every candidate. Keep Stockfish exclusively for testing. Do not train on embedded Stockfish annotations, its chosen moves, the Lichess evaluation dump or benchmark positions. Verify the selected Leela weights’ use terms and any target competition’s current eligibility rules before distributing or entering a model.

## 1. Establish the baseline before changing it

The reviewed snapshot was [af97afb](https://github.com/Cossy179/NAGS/tree/af97afb6426777c86f1239b41c542a03abb990b0). Recheck all facts against the live checkout. Inspect these files first.

| Area | Existing files and purpose |
| --- | --- |
| Rules and history | `docs/COMPATIBILITY.md`, `docs/NNUE.md`, `docs/STRENGTH_PLAN.md`, `docs/PC_TASKS.md`, `docs/PC_RESULTS.md`, `docs/TESTING.md` |
| Search and data | `src/datagen_main.cpp`, `src/Search.h`, `src/Legality.h`, `src/Nnue.cpp`, `src/Nnue.h`, `src/Tune.h` |
| PGN and datasets | `tools/make_openings.py`, `tools/nnue/shards.py`, `mix.py`, `pack.py`, `tb_data.py`, `rescore.py` under the NNUE tools directory where applicable |
| Training | `tools/nnue/train.py`, `train_v4.py`, `run_round.py`, `screen.py`, `quant_error.py`, `reexport.py` |
| Verification | `tools/sprt.py`, `ladder.py`, `mistakes.py`, `decision_data.py`, `spsa.py`, C++ and Python tests, UCI fixtures and CI |

The production candidate is the native `nags_enhanced` alpha-beta engine. Keep the experimental GNN/MCTS and website outside this work. The name “Network 9” refers to the ninth training generation. It does not imply an NNUE file format numbered 9.

**Network 8 reference.** Network 7 generated 201,667,886 new positions at 5,000 nodes per move, using about 2.3 million games and seeds 9001–9024. Eight random opening plies preceded a depth-six balance screen. Training kept quiet positions outside check, excluding mates and tablebase scores. The selected v3 network used four mirrored king buckets, 256 accumulator units, squared clipped ReLU and eight piece-count outputs. It trained for 20 epochs, batch 16,384, Adam with cosine decay from 0.001 to 0.00001. Its export was 1,581,692 bytes.

- Expected SHA-256 of the original `nets/nags.nnue` is `bd33cdaaaf1d3a528fa32776266f560e527dcfbc5102c2a8e47758f4665a3c44`. Preserve it. If the checkout differs, record both identities and recover the historical control in isolation.
- The reviewed native build searched 1,528,850 bench nodes. The earlier Network 8 rating run at commit `0291007` used a different search and a 1,509,779-node bench.
- The historical 3,115 ± 31 estimate was against strength-limited Stockfish 16 at 10+0.1. The same-PC gain over Network 7 was 105 ± 44. The direct 3+0.03 Network 8 vs 7 match reported +209.6 ± 41.7. Keep these measurements distinct.
- The later 256k-node NAGS build scored 26 wins, 47 draws and 27 losses against Stockfish 16 at 16k nodes. Reproduce the historical ladder where possible. Node counts differ between engines.
- Original Network 8 files lack full game indexes and complete position state. Keep them read-only. Never invent castling rights, en passant or counters. Old rows can enter a separate replay experiment with their original scores, but exclude them from exact rescoring, the primary comparison and game-aware holdouts.

Build Release and run the existing tests before changing any search code. Log compiler, flags, CPU, GPU, RAM, free space, driver, Python, PyTorch, CUDA, engine and network hashes. Check for active local jobs and avoid interfering with them. The historical PC checklist pins `26b2d6c`. Compare its relevant files with current main and update the new runbook to the actual tested revision.

## 2. Fix reproducible defects in isolation

1. **Stalemate with a pinned piece.** Review existing commit [06f55df](https://github.com/Cossy179/NAGS/commit/06f55df3f2dda7d1fb4aa6a99cc393b3960160d7). First check if already integrated. Reproduce `7k/5Kn1/6r1/7P/8/8/QB6/8 w - - 0 1` at depth one. Both Kxg6 and hxg6 immediately stalemate Black. The reviewed build chose Kxg6 at +2,369 cp. An isolated patched build chose Qa8+. Test the legal outcome, without requiring that particular alternative. Check both board implementations, the seed-77 reference and the non-regression match. The patch also expanded the bench suite, so its 1,584,695 nodes cannot be interpreted as a speed gain.
2. **Self-play outcomes.** The reviewed decisive streak counts six absolute scores above the threshold. Test alternating favoured colours. Count consecutive scores for the same winning colour in White’s perspective, reset on reversal and log changed outcomes. Version the rule. Compare first-repetition and rules-based draw handling independently. Keep legacy generation reproducible.
3. **Endgame leakage.** The old generation and measurement examples use the same default seed with nine shared material classes. Separate seeds, such as 43001 and 43002, and explicitly remove test positions and valid symmetry equivalents. The existing trainer’s ten-piece overlap threshold does not cover these endings. Also fix the supply calculation. Ten classes at 100,000 each cannot supply two million unique records.
4. **Resume safety.** Port v3 data hashes, evaluation identity, output protection and checkpoint selection into v4 before a long comparison. Test swapped files of equal length, changed weights, wrong options and partial writes.
5. **Freeze the generator.** Adopt verified fixes separately from network experiments. Record which build produced every shard. Never silently combine incompatible shards or resume an old run under new rules.

## 3. Build the Lichess ingestion system

### Source of record

Use the official [standard archive list](https://database.lichess.org/standard/list.txt), [SHA-256 list](https://database.lichess.org/standard/sha256sums.txt) and [format notes](https://database.lichess.org/). The standard rated exports are CC0. The separate broadcast collection uses CC BY-SA 4.0. Keep both identifiable. As of this brief the standard archive lists approximately 8.41 billion games. November 2026 alone lists 95,146,393 games and 30.9 GB compressed. The counts indicate scale, not an estimate of qualifying games.

- Support named months, inclusive ranges, all published months, individual local PGN files, local `.pgn.zst` archives and offline replay. Snapshot resolved URLs, expected sizes when available, published checksums and source dates in a run manifest. Avoid parsing website presentation markup when the plain lists work.
- Download by HTTPS to a partial file. Resume only when server range and object identity checks agree. Verify the full hash before committing data. Support a small, explicitly unverified preview that cannot be promoted into a production dataset. Never trust a truncated final game.
- Process months in bounded batches on disk. Stream Zstandard decompression into the parser. Do not unpack entire months into RAM or permanent uncompressed copies. Keep download and parsing restart points separate. If a compressed stream lacks seek points, restart that stream and skip already committed game IDs deterministically.
- Use a header-first parser for volume, with a tested legal-move replay path. Verify the fast path against python-chess on real samples. Reject malformed games cleanly and keep reason counts. Ignore comments, alternate lines, embedded evaluations and clock annotations as teacher labels.
- Keep source attribution, month, game identity, event or family grouping, rating band, time control, ply, result quality and sample origin. Avoid copying usernames, chat and unrelated personal metadata into training files or logs.

### Starting filters to test

| Filter | Initial behaviour |
| --- | --- |
| Game type | Standard rated chess, legal complete main line, normal initial position by default. Exclude variants, bots, invalid setups and duplicate games. |
| Playing strength | Start with both Lichess ratings at least 2400. These are online Glicko-2 ratings. Measure a separate 2200–2399 expansion if the strict pool is too small. Keep missing or provisional ratings separate. |
| Time | Prioritise rapid and classical. Keep strong blitz as a separate stratum. Exclude bullet and ultrabullet by default. Parse base plus increment and store the classification method. |
| Results | Reject abandoned or malformed records. Separate flags, disconnections and administrative terminations. A time loss is unreliable evidence about the board. Mask the outcome term when unreliable. Treat resignation and draws by agreement as noisy evidence. |
| Sampling | Begin with at most 16 well-spaced positions per game. Compare 8 and 32. Limit near-identical neighbours, high-frequency starts and repeated players’ opening lines. Sample across months and phases rather than taking a chronological prefix. |
| Position suitability | Preserve a quiet NNUE corpus comparable to Network 8. Put checks, captures, promotions and unstable tactical positions in a separate pool. Test quiet descendants reached by NAGS against direct labels. Do not add unresolved tactical positions indiscriminately to static evaluation training. |

Record the number of games and positions remaining after every filter. Calculate actual qualifying positions per compressed GB and archive month. For example, 250M direct human records at 16 per game require at least 15.625M qualifying games before deduplication. If the observed yield cannot support a target, state the shortfall and show alternative mixes. Do not silently lower the rating threshold or duplicate rows.

### Preserve the actual game history

The current opening importer draws one candidate per game and filters for balance. Keep it for match books. Create a separate importer for multiple training samples and full legal move history. Save each starting position and main line once, with sample offsets into it. Preserve castling rights, legally relevant en passant, halfmove clock, fullmove number, promotion, repetition context and side to move.

Extend new NAGS self-play shards with an optional, checksummed game-history sidecar. Record every move, including plies omitted from the quiet training records. A single FEN has no earlier positions. Leela can use seven previous boards in addition to the current position. Use the chosen net’s documented history handling, including for book starts. Distinguish genuine, partial and synthetic histories in metadata. Verify that replay at each saved ply reconstructs the stored position. Never construct fake history by chaining spaced samples.

## 4. Dataset design and independent holdouts

Use post-filter, deduplicated counts. The following is a starting experiment. Adjust using measured yield and match results. Direct human games and NAGS continuations have different origins and must be counted separately.

| Mutually exclusive source | 100M pilot | 500M scale | 1B stretch |
| --- | ---: | ---: | ---: |
| Direct Lichess standard positions | 25M | 125M | 250M |
| NAGS self-play starting from Lichess positions | 25M | 125M | 250M |
| Independent NAGS self-play | 45M | 225M | 450M |
| Dedicated endgames, including exact Syzygy examples | 5M | 25M | 50M |
| **Total** | **100M** | **500M** | **1,000M** |

The endgame allocation includes NAGS continuations from difficult endgame starts. Use exact results only for positions actually probed. Avoid filling it with repeated trivial three-piece wins. Use opening, middlegame, tactical, quiet defence, material imbalance, pawn ending, rook ending and conversion tags across the above sources. A tag never adds another copy to the reported total. Replacing a score never creates a new position.

- Assign entire games and related continuations to a partition before position extraction. Start with stable 98/1/1 train, development and test groups, with the quotas above referring to training rows only. Reserve recent complete months or events for an additional distribution-shift test. Keep a separate unseen opening-family match book. Freeze final test data before fitting thresholds.
- Use source IDs plus canonical starting state and moves to identify duplicates across archives. Carry the parent game ID into NAGS continuations. Derive independent RNG streams per source, game, sampling rule and experiment. Use stable hashes, never Python’s process-randomised hash.
- Canonical position keys should include placement, turn, castling and legal en passant. Preserve relevant clocks and repetition history for labels. Additionally audit the coarser placement-plus-turn identity actually visible to v3 NNUE, including its valid mirror transforms. Prioritise holdout exclusion. Quarantine conflicting labels and quantify the effect. Do not silently let common opening positions leak across partitions.
- Replace the in-memory whole-corpus sort in `mix.py` for large jobs. Partition on disk by stable key, compare full keys within partitions, apply deterministic copy caps, then compact records in training order. Preserve complete source game groupings even when individual duplicate rows are removed. Stream indexes and sample counts. Preserve group-aware validation with explicit splits.
- Keep NAGS’s 32-byte record layout unchanged. Use versioned sidecars for history, teacher values, outcome masks, source flags and sampling weights. Align by stable record ID and verify counts, order and hashes at every transformation. An unlabelled row must never look like a valid zero score. Never pass raw staging files to the trainer. Maintain v1–v4 network and historical training compatibility.

## 5. CPU generation and GPU rescoring

Target the documented Ryzen 5 3500X, six cores, RTX 3060 12 GB, 16 GB system RAM and Windows. Detect the actual hardware. Treat these values as starting points.

### Pipeline and resource management

1. Use the CPU for archive parsing, legal replay, NAGS move search and packing. Start with four NAGS workers and reserve capacity for the GPU feeder, decompressor and operating system. Benchmark three, four and five workers with the teacher alongside them. Compare aggregate completed labels per hour, disk load and slowdown against running separately.
2. Generate new indexed shards with `--first-game` and `--record-state on`. Start at 5,000 NAGS nodes per move. Use a new seed registry. Retain 9101–9108 and 9999 for the older experiment if already in use. Do not reuse diagnostic seeds 9231226 and 9231227 for training. For human starts use the main line to the selected ply, then NAGS continuation. Track zero, two and four random plies separately.
3. Use a bounded disk queue. A producer writes a temporary shard and its metadata, verifies them, then publishes a ready marker atomically. A consumer leases a completed shard, writes scores separately, verifies the correspondence and publishes completion. Give each job an immutable input identity and a recoverable lease. Avoid reading growing files. Slow producers when the queue or disk budget is full.
4. Use one persistent GPU worker initially. Allow CPU generation and GPU scoring concurrently. Run PyTorch network training separately on the same GPU unless a later profile establishes safe sharing. Suspend background work during timed chess matches.
5. Handle cancellation, restart, low disk space, invalid input, unavailable weights, GPU memory exhaustion and engine failures. Retry transient errors a bounded number of times. Shrink batches on memory pressure and log each change. Fail clearly when CUDA was requested but is unavailable. Do not silently mark a CPU fallback or a mock evaluation as GPU output.

### Two Leela integrations

**Reference path.** Extend the current UCI rescoring workflow with an explicit Lc0 profile. Use an installed official [Lc0 Windows CUDA build](https://lczero.org/play/download/) and an explicitly selected [compatible network](https://lczero.org/play/networks/bestnets/). Probe supported options, set neutral play parameters, request WDL when supported, and record the selected backend, weight hash, executable, search limits, history and output perspective. Replay moves using the actual initial board and move stack. Confirm successful GPU use. Keep ordinary NAGS rescoring operational.

**Throughput path.** Implement true independent-position batching through a verified Lc0 inference API, a native helper or a compatible exported model with the correct encoder. Benchmark sample batches of 16, 32, 64, 128 and larger only when memory permits. Compare individual and batched raw outputs on identical inputs with documented tolerances. The UCI engine’s internal minibatch option batches search work. It does not by itself evaluate a batch of arbitrary independent FENs. Keep the reference path available if a native backend is unavailable. Clearly flag any missing production capability.

Raw network evaluation and tree search produce different signals. Measure them separately. Use bulk batched evaluation for the pool, then an additional Lc0 search or deeper NAGS search for selected cases. Benchmark Lc0’s own visits, latency and positions per second. Do not equate its visits with NAGS nodes or compare a raw inference to a deep search as if they were interchangeable.

### A better selection rule to test

Implement the prototype as an opt-in option in `src/datagen_main.cpp`, for example `--relabel-select probgap:0.069334`. Retain `disagree:200` and `random:P` exactly. Include the selector, threshold, scale and algorithm version in the shard fingerprint. Store the cheap score and the original NAGS search score separately when collecting decisions for a later GPU pass.

Define `p(x) = 1 / (1 + exp(-x / 400))` for NAGS centipawns. Compare values from the same side’s point of view.

```text
gap = abs(p(static_nags_cp) - p(nags_5000_cp))
select_for_more_search = gap >= 0.069334
large_target_change = 0.75 * abs(p(nags_40000_cp) - p(nags_5000_cp)) >= 0.05
```

Two previous scratch experiments used 300 numbered games each, six threads, full state and Network 8. At 40,000 nodes the 200 cp rule and prototype produced 313 vs 552 large changes on seed 9231226. The frozen threshold produced 321 vs 550 on seed 9231227, using 192.32M vs 183.49M extra nodes. These were **NAGS-only** label experiments. The selector was a temporary prototype and its effect on playing strength remains unknown.

Repeat on independent data. Match additional NAGS nodes and thread-seconds within 5% where practical. Compare random, raw cp, probability gap and additional plain games at equal total CPU cost. For Leela selection, separately test calibrated disagreement between NAGS and Leela, tactical instability and a random audit sample. Keep the original move stream fixed when only labels change. Measure selection bias, mate drops, teacher cost and errors by piece count. Never assume all large revisions are improvements.

## 6. Teach Network 9 from reliable targets

Store the raw teacher output and enough metadata to recalibrate without a second GPU run. The current trainer converts White-relative records into side-to-move targets. Apply that conversion exactly once. Add explicit tests for White, Black, mirrored boards, wins, draws, losses and mates.

For Leela with WDL output, normalise the three nonnegative values to sum to one. Compute expected score as `P(win) + 0.5 × P(draw)`. This is expected game points on a zero-to-one scale. It is different from win probability. Confirm the ordering and perspective of each API. For a Black-to-move score, convert to White’s expected score with `1 - value` when writing White-oriented labels. Reject invalid, missing or non-finite outputs and log dropped mates.

- Keep Network 8’s control target, `0.75 × sigmoid(NAGS_cp / 400) + 0.25 × result`. For a Leela arm replace only the search term with its calibrated expected score. For a blend, start at equal teacher weights and test other weights only on development data.
- Keep native Leela WDL and NAGS cp in separate fields. Never copy an unrelated engine’s centipawn scale into the NAGS column. Prefer direct probability targets through a sidecar-aware loader. If a legacy export is required, use a versioned and tested clipped inverse sigmoid and quantify reconstruction loss. Never overwrite original scores.
- Fit calibration on a dedicated subset of training games. Compare uncalibrated and calibrated expected scores by phase and source. Report mean squared error, reliability by predicted-score bin, and WDL log loss when three-way probabilities and outcomes exist. Never optimise against the final test set.
- Direct human results reflect time pressure and mistakes. Begin with teacher-only direct human labels and compare a small reliable outcome weight. Treat unreliable outcomes as masked. For self-play retain the original outcome when rescoring. Use exact Syzygy outcomes where valid under the fifty-move rule. Separate cursed wins and blessed losses appropriately. Never let a weaker teacher overrule an exact known result.
- Preserve a separate pool of difficult decisions for analysis. Use deeper positions from NAGS’s own games to target failures. Exclude all external benchmark openings and Stockfish-selected test examples from training.

## 7. Train the candidate networks

Use the existing NNUE trainers and native integer evaluator. Implement a single experiment runner that materialises explicit, reproducible configs and unique output folders. Never use the ambiguous historical `current` design as the Network 8 baseline. Select `kb4-screlu-b8` explicitly.

### First isolate the source and teacher effects

| Candidate | Positions | Teacher | Main question |
| --- | --- | --- | --- |
| N8 | Frozen released model | Historical | What does the shipped engine achieve? |
| N9-A | Fresh NAGS self-play | NAGS | What does a new generation of self-play buy? |
| N9-B | Same positions as A | Leela | Does changing the teacher help on the same games? |
| N9-C | Lichess-inclusive mixed pool | NAGS | Does the source mix help with the same teacher? |
| N9-D | Same positions as C | Leela | What does Leela add to the full human-inclusive recipe? |
| N9-E | Same positions as C | Blended | Does combining both teachers beat the stronger single teacher? |
| N9-L | Direct Lichess-only pool | Leela | How far can the archive alone take us? |

Use the same architecture, data partitions, row counts, schedule and seeds for the initial comparisons. Hold outcome weighting fixed within teacher comparisons. Exact tablebase rows remain identical in both mixed arms. If an engine drops records, compare the shared retained subset and report exclusions. Keep both equal-data and equal-compute views. Screen cheaply and advance promising candidates to matches. A new data recipe must include Lichess in the final externally supervised run. Report a stronger independent baseline honestly if that is what the tests show.

### Then isolate the architecture

1. **Control** — v3, four mirrored king buckets, width 256, SCReLU, eight outputs, 20 epochs from scratch, Adam, batch 16,384, cosine learning rate 0.001 to 0.00001. Profile real memory use. Keep the best development checkpoint and the final checkpoint.
2. **Warm start** — same architecture initialised from the Network 8 export or verified checkpoint, 10 and 20 epochs. Compare with training from scratch. Loading weights into a new optimiser differs from resuming the same run.
3. **First capacity increase** — v3, eight mirrored king buckets, width 256, SCReLU, eight outputs. This increases input weights from 786,432 to 1,572,864. Train from scratch on the winning recipe and compare at equal time. Validate incrementally updated accumulators against full recomputation.
4. **Interaction model** — v4, four king buckets, pairwise activation, hidden layers 16 and 32. Compare identical data and checkpoint-selection rules. Verify integer parity, refresh cost, throughput, fixed-node decisions and equal-time matches.
5. **Later trials** — test 16 king buckets, pawn-pair or threat features one at a time, behind appropriate new format versions if needed. Measure every change. A historical 512-wide experiment searched about 25% fewer nodes per second and lost 48.2 ± 25.4 Elo. Quantisation-aware training and bias correction previously failed gain tests. Do not enable them by default based on loss alone.

Profile the existing fused and embedding feature paths on the RTX 3060. Follow the repository’s three alternating timing pairs and loss checks. Use bounded streaming, group-local permutations and double buffering. Include the full shuffle, optimiser, activation, model and validation allocations in the fit estimate. Store RNG state, file order, cursor, schedule, optimiser, best epoch, calibration, source/teacher manifests and training config. Commit checkpoints via temporary file and atomic replacement. Keep a previous recoverable generation. Prove interrupted training resumes correctly.

## 8. Deliver one Windows workflow and a live dashboard

Create a thin CLI under `tools/nnue/` that orchestrates the reusable modules. Include a commented example configuration, machine-specific ignored overrides, optional dependency installation, a Windows PowerShell launcher and Linux-compatible tests. Do not make the native build or existing trainer require a GPU or Leela. Resolve paths safely when they contain spaces.

The following is the **requested interface to implement**. These commands are not present in the reviewed checkout. Supply equivalent tested commands if the actual names differ. The first four commands must be inexpensive and safe to run on a clean checkout after setup.

```powershell
python tools/nnue/network9.py doctor --config runs/n9.local.json
python tools/nnue/network9.py plan --config runs/n9.local.json --profile mixed --target 100000000
python tools/nnue/network9.py smoke --config runs/n9.local.json --fixture
python tools/nnue/network9.py benchmark --config runs/n9.local.json --positions 10000
python tools/nnue/network9.py run --config runs/n9.local.json --profile mixed --target 1000000 --run n9-pilot
python tools/nnue/network9.py status --run n9-pilot
python tools/nnue/network9.py resume --run n9-pilot
python tools/nnue/network9.py dashboard --run n9-pilot
python tools/nnue/network9.py verify --run n9-pilot
```

- Provide profiles for `mixed`, `lichess-only` and `nags-only`, a source-month list or range, exact target size, separate step commands for ingest, generate, score, mix, train and match, plus dry-run and planned resource limits. Keep `plan` read-only with respect to existing runs. Require deliberate selection of a production profile and target. Never launch a billion-row run as part of a test.
- The dashboard should run locally, bind to loopback and work without cloud services. Provide a terminal status fallback. Show each stage’s progress, recent throughput, estimated completion range after warm-up, available disk, RAM/VRAM when measurable, last successful checkpoint, queue depth, active version and errors.
- Show games inspected, accepted games by rating and time control, duplicates, rejections by reason, records per phase, teacher coverage, direct vs continued Lichess positions, raw vs unique counts, active training and validation curves, export error, and match wins/draws/losses with test status. Clearly distinguish measured, projected, paused, failed and unavailable values.
- Keep structured append-only events and machine-readable run summaries. Implement clean pause, restart and graceful Ctrl+C. Recover expired leases without overwriting completed work. Use a single-writer lock per run. Refuse changed inputs, binaries, weights, filters, evaluator settings or incompatible manifests on resume. A new experiment gets a new run ID.

### Resource and rollout plan

| Stage | Work | Evidence needed before expansion |
| --- | --- | --- |
| Local fixture | Small deterministic games covering both sides, all special moves and failures | Parse, encode, history replay, split, score, mix, train a tiny model, export and load. Exercise the offline fallback. |
| 10k positions | Real Lichess sample plus NAGS positions. Benchmark CPU alone, GPU alone and overlap | Record raw batch and search rates separately, GPU use, VRAM, CPU, disk, error rate and stable throughput. |
| 1M records | First end-to-end PC pilot | Verify real scores, source proportions and reproducibility. Kill and resume each stage. Demonstrate a loadable candidate. Measure shortfalls. |
| 10M records | Matched source and teacher comparisons | Select finalists on common development data and exploratory matches. Avoid ruling out larger architectures solely on tiny datasets. |
| 100M records | Full Lichess-inclusive recipe, fresh control and architecture challenge | Completed regression checks, certified split, independent candidate matches and a credible disk/time projection. |
| 250M then 500M | Nested samples, fixed holdouts, tested source mix | Compare each step against its predecessor. Test equal epochs and matched optimiser updates. Compare playing gains per additional day of work. |
| 1B records | Stretch run only after measuring 500M | Require a demonstrable gain, external improvement, affordable measured throughput and sufficient storage. If those fail, report the bottleneck before further scaling. |

At 32 bytes each, 100M rows occupy 3.2 GB, 500M occupy 16 GB and 1B occupy 32 GB in decimal units. These figures exclude source archives, histories, labels, indexes, sort partitions, alternate candidates and checkpoints. Calculate maximum simultaneous disk use from measured pilot bytes per row plus a configurable reserve. Provide a dry-run cleanup list. Do not delete source files automatically.

The previous PC produced roughly 1,465 NAGS positions per second and took 365–393 seconds per 201.7M-row epoch on the four-bucket design. Those figures are historical. Measure the new pipeline before forecasting. For a billion positions, even 1,000 complete labels per second requires about 11.6 days of continuous scoring. Report wall time for overlapping stages using the slower stage plus queue fill, drain and serial work. Do not assume a GPU inference rate is a deep-search rate.

## 9. Improve search independently

Freeze the search for network comparisons, then freeze the winning network for search comparisons. Repeat the mistake census on at least 3,000 fresh decisions from real timed games. In the historical sample 27 of 48 errors disappeared with more nodes, ten were classified as selectivity and eleven as evaluation. Forty-two reference moves were quiet. These observations justify tests, without prescribing the result.

- Instrument quiet-move ordering, late-move reductions, re-searches, futility pruning, exchange evaluation and time spent per root move. Preserve a zero-overhead release build with statistics disabled.
- Test extending the best-move stability window beyond four iterations. Compare expected reduction in decision error per extra node against the existing changes, score-drop and root-node-share rules. Keep the hard clock limit and move overhead intact.
- Test a one-ply reduction discount on high-history quiet defensive moves separately from other pruning changes. Tune late-move reductions, futility, null move, exchange margins and singular search in small independent groups using existing SPSA tools. Use a distinct validation book and retest compiled constants in a normal release build.
- Measure one, two and four threads separately. Record time losses, repeated work and actual strength. Assess opening diversity on unseen families. For endings, report draw saves, conversion and correct results by material, with engine probing off for diagnostic accuracy and identical tablebase access for competitive matches.
- Include rook vs bishop, rook vs knight, two knights vs king, pawn races and rook-and-pawn endings. Avoid broad draw scaling without a new experiment. A previous hand-written rule improved isolated tablebase classifications but failed its playing-strength match.

## 10. Prove the result and hand it over

### Test matrix

- **Regression.** Existing C++ and Python suites, UCI start and stop, perft, legal moves, NNUE parity, old checkpoint fixtures, historical shard resume, and native baseline bench. Keep costly online and CUDA tests conditional, with a deterministic mock path in CI and genuinely executed GPU tests reported separately.
- **Data integrity.** Small PGN and compressed fixtures with bad checksums, truncation, malformed notation, castling, legal and pinned en passant, promotion, repetition, black-to-move starts, bots, missing ratings, timeouts and injected evaluation comments. Include duplicate transpositions across months and holdouts. Verify no final test rows or known group collisions reach training.
- **Teacher.** Fixed asymmetric positions to catch colour reversal, a near-equal example, exact wins/draws/losses, WDL sum checks, history round trips, batch reordering, engine hangs, unsupported options and changed weight files. Validate raw scalar versus batched inference at fixed settings. Mark search nondeterminism explicitly.
- **Recovery.** Interrupt downloads, decompression, scoring, mixing and training at inconvenient boundaries. Check checksum failures, stale locks, low disk, OOM and equal-sized substituted inputs. Verify no rows are lost, duplicated or silently assigned another teacher. Use constrained-memory smoke tests to catch growth proportional to the entire corpus.
- **Candidate quality.** Compare frozen Network 8 with each finalist in the same executable via `EvalFile` where compatible. Verify the actual network loaded. Use separate appropriately compiled engines and equivalent optimisations for width changes. Run fixed-node tests for diagnosis and equal-time matches for promotion.

### Strength gates

1. Before training, record the baseline against a pinned official unrestricted Stockfish 19 binary. Start with 200 fresh opening pairs at 10+0.1. Record the exact command, CPU, network and binary hashes, threads, hash size, adjudication and opening checksum. Use identical resources, one thread each, 64 MB hash, MultiPV 1, no pondering, strength limits off and the same tablebase conditions. Play one pair at a time. Disable score-based resignations for external comparisons.
2. Predeclare the primary Network 9 vs Network 8 test. Use the repository’s paired sequential test at 3+0.03, hypotheses [0, +10] Elo, 5% error rates and an 8,000-game cap. Reverse colours. Use sufficiently many distinct openings and report all attempts. A cap without a decision is inconclusive.
3. Require a 10+0.1 non-regression check [−5, 0], cap 6,000 games. Do not describe non-regression as proof of a positive gain. Repeat the winning recipe with a new seed and unopened test book. Compare the final network plus search against the original frozen binary.
4. Maintain separate Stockfish 16 and 19 node ladders. If unrestricted matches are lopsided, add intermediate opponents. Use the same external matched conditions before and after, report W/D/L and intervals grouped by opening pair, and audit all forfeits.
5. For a claim of beating Stockfish, define a longer primary match such as 60+0.6, size it from pilot variance in advance and require a lower 95% paired score bound above 50%. Replicate independently. A world-leading claim also requires results against several other leading engines under comparable published conditions.

### Definition of done

Deliver the implementation, tests, example configs, Windows setup and restart guide, dashboard, source attribution, and a run manifest with measured results. Provide one exact command to launch the next verified stage on the training PC. State every untested dependency or hardware limitation. Keep pipeline readiness, GPU validation, completed training, match evidence and release status separate.

If the current environment has no GPU or weights, complete the CPU and mock integration work, verify real NAGS scoring, and provide the precise Windows GPU validation command. Never substitute invented throughput, mock Elo or a smoke-test network for measured production results. Make the final report name the exact candidate, sources, teacher, training settings, effective unique rows, compute cost, tests and release recommendation. Leave Network 8 recoverable and the default unchanged until a deliberate promotion.

### Primary references

- [NAGS repository and project conventions](https://github.com/Cossy179/NAGS) · [Training plan](https://github.com/Cossy179/NAGS/blob/main/docs/STRENGTH_PLAN.md) · [Compatibility](https://github.com/Cossy179/NAGS/blob/main/docs/COMPATIBILITY.md)
- [Lichess Open Database](https://database.lichess.org/) · [Published standard archive list](https://database.lichess.org/standard/list.txt) · [Official checksums](https://database.lichess.org/standard/sha256sums.txt)
- [Leela download and backends](https://lczero.org/play/download/) · [Parameters and history](https://lczero.org/play/configuration/flags/) · [Network choices](https://lczero.org/play/networks/bestnets/) · [Source and bindings](https://github.com/LeelaChessZero/lc0)
- [Stockfish 19 release and rescoring approach](https://stockfishchess.org/blog/2026/stockfish-19/) · [Official binaries](https://stockfishchess.org/download/)
