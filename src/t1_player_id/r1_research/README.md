# R1 S0 / S4 / S2d integration (2026-11-14)

This is an isolated R1 copy/integration of PR #11 at `326340b631ec4a7a0d569e09ee5d71b24d778a2f`.
The original `r2_support`, Common and R2 sources are unchanged. Use module invocations from the repository root.

## Inputs prepared locally

`exp/t1/r1_research/seq/train_L96.npz` contains 530,230 unique train games, 6,461 players, colors, rank, source game identity and move hashes. Its JSON sidecar records split, raw-data, assignments and cache hashes. Episodes use only eligible train players with at least 15 games, identically in both objectives.

`exp/t1/r1_research/sims/` and `seq/sims_L96.pkl` contain eight pilot/validation development rounds. All 24 regenerated questions/candidates/answer-file SHA256 values match the handover. These files include restricted competition data and remain ignored by Git. Holdout answers are never accessed.

To rebuild into a **new** support directory:

```bash
python -m src.t1_player_id.r1_research.prepare_train --root . \
  --training data/raw/aicup2026-go-v1.1/training --out exp/t1/r1_research/seq/train_L96.npz
python -m src.t1_player_id.r1_research.prepare_development --root . \
  --training data/raw/aicup2026-go-v1.1/training --sup exp/t1/r1_research
```

## S0

`train_seq.py` retains the handover architecture, default training recipe, sampling, canonicalization and schedule. Best uses unrounded V2 e0/e1/e2 mean only. Other rounds are development diagnostics. Each epoch retains its log and adds pre-clipping gradient norms and a fixed RNG-neutral eval-mode train probe (no-margin classification, same/other-player cosine and embedding variance). Resume rejects changed training settings and a missing state. Recomputed scores are produced only by `dump_scores.py` with an explicit checkpoint.

`contracts.py` provides the single stable argsort for metrics and submission writing. Nonfinite scores fail closed. The independent validator reopens CSV and checks the exact official question universe, five distinct actual pool members, row width and invalid/missing cells.

Encoder checkpoints from the original trainer do **not** contain an ArcFace head. Original `state.pt` may contain head and optimizer, but neither run03 checkpoint nor state is present here. Do not call this a reproduced run03 or full-state continuation. `train_sets` restores a head only with a verified identical class/cache mapping; otherwise it records `REINITIALIZED_HEAD_AND_OPTIMIZER`. Both matched experiments start a new AdamW optimizer. Step-boundary resume of a new experiment restores the full optimizer and Python/NumPy/Torch/all-CUDA/sampler RNG states; frozen-stage transitions are determined from the restored step.

## S4

`dump_scores` exports all eight full matrices and per-game embeddings plus a checkpoint-bound SHA manifest. `train_stats` builds the train-only center and fixed train cohort with disjoint 10-reference / up-to-20-query games. `fusion` compares density lambda 0/0.5/1 (k=10), color prototypes with pseudo-game shrinkage 5, train centering + re-normalization, and AS-norm with std floor 0.05. AS-norm and density are alternatives. Global, N-specific and globally shrunk pooled color weight corrections use only 11 coarse alpha values. No 12-cell grid is fitted.

Use `--baseline-scores` for **run03 checkpoint** score exports when comparing a changed encoder. Without this option the report explicitly describes a same-checkpoint backend control, not a win against run03. Both sides must have identical simulation cache hash and question/candidate ordering. Outputs include per-round and selection metrics, N/color strata, top-1, paired question deltas and original-player grouped bootstrap with seed 20261114 and 2,000 resamples. e3/e4 and V1 e2 remain exploratory diagnostics.

`--conservative` uses fixed BLAKE2 hashed fp2 counts with no candidate-pool IDF and no cross-query density. Center and AS-norm remain train-only. This changes the fingerprint representation and must be measured separately. The original fp2+run03 pipeline is retained unchanged. Candidate-pool IDF and all-query density have unresolved official-rule questions; no test-candidate training or query pseudo-labels are implemented.

`official_predict` takes explicit checkpoint, frozen fusion recipe and official test directory, uses the same backend and ranking, and records checkpoint/epoch, simulation/official score hashes, fusion hash, raw input hashes and CSV output hash. It rechecks inputs and reopens the written CSV. It never uploads.

## S2d and matched ArcFace

`train_sets --mode s2d` uses P=32, 10 reference games, K uniformly sampled from 1/2/3/5 and cosine prototype softmax (temperature 0.1). `--mode arcface` uses exactly the same eligible train-player pool, sampler sequence, game exposures, accumulated episodes, step budget, encoder start, freeze phase, LR and optimizer. Both preserve target colors and optionally sample an entire same-rank episode (`--hard-probability 0.5`). No capacity or batch/LR changes are used to address memory: `--microbatch` controls activation checkpointing with dropout RNG replay, independently of effective P/K/accumulation. The default low LR is 1e-5, with 100 projection-only steps before backbone unfreezing, BF16, grad clipping 1.0. The original encoder projection is reused, no additional inference-only head is needed.

New training saves the final checkpoint, not a claimed best. Evaluate explicitly and compare **fused** results with `adoption.py`; delta V2 <0.005 or failure to beat ArcFace blocks mainline adoption. The gate still requires a human review of N=1/2, white-only, V1 degradation, per-round stability and matched training logs. It never promotes or uploads automatically.

## H200 commands

The local host is RTX 5060, not H200. `/mnt/aicup/r1-player-id` does not exist locally. Therefore H200 hardware, NAS permission and real-data benchmark are **unverified**. Scripts resolve their own deployed repository location and Python, fail on missing inputs/active GPU processes, use exclusive shared locks, and create new timestamped runs. Do not run two training scripts concurrently. Real training requires successful 20-step benchmarks of both objectives on the same GPU/checkpoint/cache. Default microbatch is 16; change only this if memory requires it, and rerun both benchmarks with the same microbatch before changing production settings.

Once the repository and prepared inputs are present on the H200, these commands have no dummy path to replace; the checkpoint is requested interactively and checked:

```bash
cd /mnt/aicup/r1-player-id
read -r -p 'Existing run03 encoder checkpoint absolute path: ' R1_INIT
test -f "$R1_INIT" || exit 2
bash src/t1_player_id/r1_research/h200/benchmark_r1.sh "$R1_INIT"
bash src/t1_player_id/r1_research/h200/train_arcface_control.sh "$R1_INIT"
bash src/t1_player_id/r1_research/h200/train_s2d.sh "$R1_INIT"
bash src/t1_player_id/r1_research/h200/monitor_r1.sh
read -r -p 'Completed candidate checkpoint absolute path: ' R1_CANDIDATE
test -f "$R1_CANDIDATE" || exit 2
bash src/t1_player_id/r1_research/h200/evaluate_r1.sh "$R1_CANDIDATE" "$R1_INIT"
```

Repeat evaluation separately for ArcFace and S2d; compare their report files through `adoption.py`. The evaluation script only generates development results. Creating an official CSV is a separate explicit command. If original head recovery is mandatory, pass `--require-original-head`; the current missing artifacts will block it rather than silently mislabel the control.

## Evidence limits

The 3-step full-dimension local GPU benchmark uses **synthetic** data and a random encoder. It validates execution/shape/memory only. It is not a substitute for either real-data benchmark or a measured identification gain. The original run03 fusion JSON and log provide historical scores only; missing original weights, score caches, submission CSV and full submission SHA prevent run03 reproduction and genuine S4/S2d comparison.
