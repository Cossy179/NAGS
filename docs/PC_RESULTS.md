# Results from the training PC

Results of the tasks in `docs/PC_TASKS.md`, run on the Windows PC (AMD Ryzen 5 3500X, 6 cores / 6 threads,
RTX 3060 12 GB, 16 GB RAM, Visual Studio 2019 Build Tools, Python 3.13) from branch `pc/results`, which
starts at `integ/round3` `7464810`. `$T` = 6, `$C` = 5. Commands ran from `C:\Users\Alex\Documents\code\NAGS-round3`;
`$PY` is `C:\Users\Alex\Documents\code\NAGS-main\.venv\Scripts\python.exe`.

The user chose to run sections 0-5 first and report before section 6, to drop the planned kb8 training for
now, and to keep their rule that GPU training never overlaps data generation or a match (stricter than
rule 5).

## 0. Setup and checks (2026-10-26)

Checkout: `git worktree add ..\NAGS-round3 origin/integ/round3`, then `git switch -c pc/results`. The first
attempt started downloading the 1 GB Git LFS file `AJ-CORR-PGN-000.pgn` into the worktree, which no task
needs; it was stopped and the worktree recreated with `GIT_LFS_SKIP_SMUDGE=1` (1 s instead of minutes).
Build: `cmake -B build`, `cmake --build build --config Release --parallel` (32 s).

| Check | Result | Expected |
|---|---|---|
| `ctest --test-dir build --build-config Release` | `100% tests passed, 0 tests failed out of 49` | 49/49 |
| `nags_basic bench` | `Nodes searched  : 1417097` | 1417097 |
| `nags_fast bench` | `Nodes searched  : 1340613` | 1340613 |
| `nags_enhanced bench` | `Nodes searched  : 1528850` | 1528850 |
| `nags bench` | `Nodes searched  : 1528850` | 1528850 |
| `pip install -r requirements.txt -r requirements-onnx.txt` | the CUDA torch kept; torch_geometric 2.8.1 and onnxruntime 1.31.1 added | keeps CUDA torch |
| torch | `2.11.0+cu128 True NVIDIA GeForce RTX 3060` | `True` and the GPU |
| `pytest -q -rs` | `359 passed, 1 skipped, 794 warnings in 383.44s (0:06:23)`; skipped: `tests\python\test_funnel.py:148: sends SIGINT to a POSIX process group (Ctrl-C)` | all pass, the funnel SIGINT test skipped |

All as expected. The two Windows-only failures seen on `main` (`test_sprt.py::test_engine_paths_stay_whole`,
`test_ladder.py::test_anchor_and_rate`) pass on `integ/round3`. Time: about 30 minutes, mostly pytest and the
LFS detour.

## 1. Cross-machine check of resumable self-play (2026-10-26)

As in `docs/PC_TASKS.md` with `$T` = 6: `nags_datagen --out runs\xm\pc.bin --nodes 5000 --seed 77 --first-game 0
--games 400 --threads 6` started with `Start-Process`, killed with `Stop-Process -Force` after 15 s (the file
had 971,616 bytes), then the same command again.

```
nags_datagen: games 0-399, 323 already written, 77 to play
nags_datagen: evaluation NNUE embedded
1 shard(s), 400 games: consistent
games 400 identical to the VM: True first differing game: []
header equal: True
# nags_datagen games v2 seed=77 nodes=5000 random-plies=8 max-opening-score=400 hash=16 repetition=first format=bin network=embedded network-fnv=c7c60e3d6a52e155 search=1528850
```

Kill point N = 323. Time: 19 s in all. The MSVC build plays the VM's (GCC) games exactly, across a hard kill
and a resume at 6 threads, so data from this PC and from the VM are the same games for the same seed.

Sections 3 and 4 name `runs\xm\ref.bin`, which no step creates (the repo holds only its index,
`docs/data/ref_seed77_n5000_g400.games`). Since `runs\xm\pc.bin` holds the same 400 games (checked above),
sections 3 and 4 use `runs\xm\pc.bin` instead.

## 2. Network 8's training checkpoint (2026-10-26)

Searched `D:\NAGS` and `C:\Users\Alex\Documents\code` (the round's data directory is `D:\NAGS\data`):

```
FullName                                       Length LastWriteTime
D:\NAGS\data\net_kb4_201667886_e20.nnue.ckpt 11858755 15/10/2026 21:23:18
```

The `.nnue` next to it, `D:\NAGS\data\net_kb4_201667886_e20.nnue` (1,581,692 bytes), is byte-identical to
`nets\nags.nnue` (SHA-256 equal). Section 4's `--check` confirms the checkpoint itself.

## 3. The real quantization error of network 8 (2026-10-26)

```
$PY tools\nnue\quant_error.py --net D:\NAGS\data\net_kb4_201667886_e20.nnue.ckpt --data runs\xm\pc.bin --positions 40000 --json runs\quant_net8.json
D:\NAGS\data\net_kb4_201667886_e20.nnue.ckpt: 37195 positions; |eval| mean 400 cp, p50 214, p99 1838
total (float - engine): mean 9.40 cp, p50 7.48, p90 20.50, p99 32.21, max 47.13, bias +5.76, sign changes 530
  by output bucket (mean/p99): 0: 7.89/24.9, 1: 7.33/23.2, 2: 6.69/22.8, 3: 8.35/26.0, 4: 6.95/22.8, 5: 7.35/24.1, 6: 6.72/23.4, 7: 21.01/38.6
weights (float - rounded): mean 9.40 cp, p50 7.45, p90 20.53, p99 32.14, max 47.27, bias +5.77, sign changes 569
  by output bucket (mean/p99): 0: 8.02/25.5, 1: 7.35/23.5, 2: 6.61/22.7, 3: 8.33/26.3, 4: 6.92/22.7, 5: 7.33/23.9, 6: 6.71/23.5, 7: 21.07/38.7
arithmetic (rounded - engine): mean 0.51 cp, p50 0.51, p90 0.91, p99 1.00, max 1.02, bias -0.01, sign changes 0
  by output bucket (mean/p99): 0: 0.52/1.0, 1: 0.51/1.0, 2: 0.52/1.0, 3: 0.51/1.0, 4: 0.51/1.0, 5: 0.51/1.0, 6: 0.51/1.0, 7: 0.51/1.0
```

The 400 reference games (37,195 positions, all there are; network 8 never trained on seed 77). Time: 6 s.
Network 8 loses 9.4 cp on average to quantization, with a systematic +5.8 cp bias; nearly all of it is the
rounding of the weights (integer arithmetic adds 0.51 cp). Output bucket 7 (the most pieces: openings) is
much the worst, 21.0 cp mean against 6.7-8.4 for the others. For comparison, the VM measured 17.0 cp mean,
bias +6.9 cp and arithmetic 0.51 cp on a fine-tuned derivative of network 8.

## 4. Bias-corrected network 8 and its SPRTs (2026-10-26)

```
$PY tools\nnue\reexport.py --ckpt D:\NAGS\data\net_kb4_201667886_e20.nnue.ckpt --data runs\xm\pc.bin --positions 20000 --out nets\candidates\net8_corrected.nnue --check nets\nags.nnue
the plain export of net_kb4_201667886_e20.nnue.ckpt is nets\nags.nnue, byte for byte
wrote nets\candidates\net8_corrected.nnue: output biases corrected on 18597 positions
  plain     export on 18598 other positions: float - engine 9.39 cp mean, p50 7.47, bias +5.75, sign changes 271
  corrected export on 18598 other positions: float - engine 6.04 cp mean, p50 4.91, bias +0.00, sign changes 119
```

Time: 7 s. The checkpoint is network 8's (byte-for-byte check). The engine loads the corrected file
(`info string NNUE evaluation: nets/candidates/net8_corrected.nnue`); its evaluation of the start position
is 62 cp against network 8's 41 (the start position is in output bucket 7, whose quantization error is the
largest, 21.0 cp in section 3).

Launching: the template's `Start-Process`, run from the Claude app's shell, still leaves the match inside
the app's Windows job (checked earlier with `IsProcessInJob`: such processes report `True`), so an app
update would end it. The matches were therefore started from a `.cmd` file opened through `explorer.exe`,
which puts them outside the job (`False`).

The match, from `runs\net8c_stc.cmd` (opened through `explorer.exe`; `--concurrency 5`), as in the plan:
```
tools\sprt.py --engine build\Release\nags_enhanced.exe --engine build\Release\nags_enhanced.exe --name net8-corrected --name net8 --option1 EvalFile=nets\candidates\net8_corrected.nnue --tc 3+0.03 --sprt 0 10 --games 8000 --concurrency 5 --openings tools\openings\nags_balanced.epd --resign-adjudication 4 1000 --pgnout runs\net8c_stc.pgn
```
The fingerprint line names the corrected file for `net8-corrected` (`eval 62 ... nnue nets\candidates\net8_corrected.nnue`,
eval_file_sha256 `a2b816bc...`) and the embedded network for `net8` (`eval 41`), both with engine SHA-256
`e8979c06...`. Final lines (21:55 to 22:37, 42 minutes):
```
Games 1770: +406 =943 -421 | penta [34, 214, 404, 199, 34] | Elo -2.9 ± 10.1 | LLR -2.99 [-2.94, 2.94] for [0, 10]
Endings: threefold_repetition 672, adjudication: black resigns 422, adjudication: white resigns 396, fifty_moves 135, insufficient_material 124, checkmate 8, adjudication: max plies 8, stalemate 4, net8-corrected lost on time 1
Forfeits: net8-corrected: 1 lost on time
H0 accepted: net8-corrected is not stronger by 10 Elo
```

**H0.** On network 8 the bias correction removes the export's bias and a third of its error (9.39 to 6.04 cp)
but does not play better: −2.9 ± 10.1. So the 10+0.1 check was not run, and nothing changes. The VM's
+13.8 ± 10.7 was on a fine-tuned derivative of network 8, whose quantization error was larger (17.0 cp mean).

| Change | Test | Result | Elo | Bench |
|--------|------|--------|-----|-------|
| Bias-corrected export of network 8 (`tools/nnue/reexport.py`: output biases corrected on 18,597 positions of seed 77; float-to-engine error 6.04 cp instead of 9.39, bias 0) vs network 8 | SPRT [0, 10], 3+0.03, 5 at a time on the Windows PC | H0 after 1770 games (+406 =943 -421; 1 loss on time by the corrected network) | −2.9 ± 10.1 | – (not adopted) |

## 5. GPU training overhead (2026-10-27)

From `runs\gpu_profile.cmd` (opened through `explorer.exe`), as in the plan with `$D = "D:\NAGS\data\selfplay_*.bin"`
(network 8's 201.7M positions, read only with `--no-data-cache`; nothing was written to `D:\NAGS\data`):

```
profile: 50 batches of 16384 on cuda, median ms per batch (each phase synchronised): data 2.37, forward 7.18, backward 22.45, step 0.88, loss read 0.06; total 32.94
profile: end to end 531,020 positions/s reading the loss every batch, 551,024 reading it every 100 (1.04x)

(with --sync-every 100)
profile: 50 batches of 16384 on cuda, median ms per batch (each phase synchronised): data 1.94, forward 6.73, backward 21.77, step 0.77, loss read 0.05; total 31.26
profile: end to end 543,781 positions/s reading the loss every batch, 548,324 reading it every 100 (1.01x)

(one real epoch each way)
epoch   1  train 0.009246  val 0.008673  (393s)      runs\ep1_sync1.nnue,   history[0].seconds = 392.8
epoch   1  train 0.009246  val 0.008673  (389s)      runs\ep1_sync100.nnue, history[0].seconds = 389.1
same network: True     (SHA-256 1be1c89249b660614f5c818fbde8f8e7dc4f2467c9ef7822cf9f4f703591012c for both)
```

`--sync-every 100` saves **0.9%** of the epoch (389.1 s against 392.8 s) and gives the same network byte for
byte. The 1.04x of the first profile is warm-up (the second profile, run right after, gives 1.01x). Under the
plan's 3% threshold, so run_round's default should stay at 1. The backward pass is 68% of a batch; the data
gathering 6-7%. Loading the data: 58 s for the content hash the first time, then 4-21 s (cached by the OS),
and 4-63 s to move 201.7M positions into GPU memory. Time: 17 minutes in all.

An epoch of the `kb4` design on these 201.7M positions took 389-393 s here with `integ/round3`'s `train.py`,
against 365 s with `main`'s `train.py` at `07cf0ae` in the October round on the same PC (about 7% slower;
not investigated).

## Summary of sections 0-5

Everything in sections 0-3 came out as expected: the same benches, all tests passing, the PC's self-play
identical to the VM's game for game, and network 8's checkpoint found. Network 8 loses 9.4 cp to
quantization (bias +5.8 cp, 21 cp in the opening bucket). The bias-corrected export removes the bias but
does not play better than network 8 (H0, −2.9 ± 10.1 after 1770 games), so `nets\nags.nnue` stays.
`--sync-every 100` saves 0.9% on the 3060, below the 3% threshold. Sections 6-8 wait for the user.

## Before section 6: review findings (2026-10-30)

**Branch handoff.** The revised `PC_TASKS.md` (on `fix/round3-review` `2384ebb`) says to merge
`origin/integ/round3` before section 6, but `integ/round3` is still `7464810` (2026-10-26): its 10 newer
commits, including `docs/pc_env.example.ps1`, are only on `fix/round3-review`. Following the instructions as
written would leave the PC on the old code. `fix/round3-review` also holds an engine change whose gate is
undecided (the stalemate test with a piece left in quiescence, `06f55df`: bench 1528850 → 1584695 with the
two new bench endgames), so it was not merged here yet: section 6 runs on it only if its non-regression SPRT
passes (the user's decision), otherwise the user decides.

**The stalemate change's non-regression SPRT, rerun on the PC.** The VM's run stopped undecided at 2422 games
(+608 =1236 −578, +4.3 ± 8.6, LLR +1.77) and its log stayed on the VM, so it cannot be resumed here; it is run
again from the start under its original plan (`tools/funnel.py --kind fix`: SPRT [−5, 0] at 3+0.03, cap 6000),
5 games at a time. Candidate: `fix/round3-review` `2384ebb` in a separate worktree `..\NAGS-fix` (benches
1479785 / 1372714 / 1584695 / 1584695, ctest 49/49). Base: this worktree's `integ/round3` `7464810` build
(1528850), whose engine sources are those of the VM run's base `fa21bd2` (`git diff fa21bd2 7464810 -- src/
CMakeLists.txt nets/` is empty). Started 2026-10-30 21:39 from `..\NAGS-fix\runs\stalemate_pc.cmd` (through
`explorer.exe`); funnel: `stalemate-piece: bench 1584695 against 1528850; stages nonreg [-5, 0] 3+0.03 cap 6000`.

**Network 9 step 0.1 (2026-12-26).** The Windows rerun remains unverified. Neither `main` at `cf5ee5a` nor
`pc/results` at `01f91bc` records a decision. The Linux Cloud workspace had no NAGS job running and no
Windows worktrees, launcher, `result.json` or `nonreg.log` for this match. Its final score and forfeits
are unknown. The 2,422 games above belong to the earlier VM run. The user confirmed proceeding in Cloud
without `06f55df`. No match was started or resumed here.

**Detached-job helpers fixed** (`docs/pc_env.example.ps1`, added here from `fix/round3-review` with these
changes):
- `Start-Detached` checks every command's exit code: the first one other than 0 stops the job and is logged
  (`[NAME] command 2 of 3 exited with code 7: stopped, the commands after it did not run`). Negative codes
  (crashes) count too. Redirections in the generated lines come first (`>>"log" echo ...`), since
  `echo ... code 7>> log` would redirect handle 7.
- One copy at a time: the `.cmd` holds `runs\NAME.lock` open for writing while it runs (`9>"lock" call :job`).
  A second copy cannot open it and exits with code 3, noted in `runs\NAME.refused.log` (the running copy holds
  `runs\NAME.log` open, so the note cannot go there) and shown for 10 s. `Resume-Detached` refuses a running
  job before starting anything (`Test-DetachedRunning`). The lock needs no cleanup: Windows releases it when
  the job's processes end, however they end.
- `$SHARDS`'s loop variable was `$s`, which (PowerShell names ignore case) overwrote a caller's `$S`.

Tested on this PC in a scratch directory (not the worktrees):

| Test | Result |
|---|---|
| commands exiting 0, 7, then 0 | the first ran, the second logged `exited with code 7: stopped`, the third did not run |
| a command exiting with −1073741819 (access violation) | logged with that code, the next did not run |
| all commands exit 0 | all ran, `[NAME] all 2 commands finished` |
| `Resume-Detached` on a running job | refused: `long is running (runs\long.lock is in use)` |
| the `.cmd` started a second time directly (`cmd /c`) and through `explorer.exe` while the first ran | both exited at once (exit code 3 for the direct one), two lines in `long2.refused.log`; the job ran once |
| only the `.cmd`'s `cmd.exe` killed while its program ran | the program kept running and the lock stayed held until it ended, then was released |
| `$S` set before loading the file | kept |

Exiting with STATUS_CONTROL_C_EXIT (−1073741510) makes `cmd` ask "Terminate batch job (Y/N)?" itself, as for a
real Ctrl+C: the window then waits for the answer.
