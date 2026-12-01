#!/usr/bin/env bash
# Run the preregistered HD1 specialist on R2 using the Plan B outputs in OUT.
# Preregistration: exp/t1/r1_local_20261123/prereg_hd1_20261123.json
#
# Required env:
#   REPO       checkout containing ee0d9f0
#   OUT        existing Plan B work directory
#   TRAINING   official training_v1.1 directory
#   TESTS      directory with the 8 R1 v2 test CSVs
# Optional env:
#   STAGES     space-separated subset of "check list train embed signal pack" (default: all)
#   PY         Python interpreter (default: python3)
#   DEVICE     model device (default: cuda)
# Usage:
#   REPO=/repo OUT=/work/plan_b TRAINING=/data/training_v1.1 TESTS=/data/tests \
#     bash /repo/src/t1_player_id/r1_research/h200/hd1_on_r2.sh
#   Set STAGES="check" to run just the preflight.

set -euo pipefail
umask 002
trap 'printf "EXIT=%s\n" "$?"' EXIT

: "${REPO:?}" "${OUT:?}" "${TRAINING:?}" "${TESTS:?}"
STAGES=${STAGES:-"check list train embed signal pack"}
PY=${PY:-python3}
DEVICE=${DEVICE:-cuda}

# Resolve relative paths against the caller's directory before entering REPO.
for name in REPO OUT TRAINING TESTS; do
  [[ ${!name} = /* ]] || printf -v "$name" '%s/%s' "$PWD" "${!name}"
done
if [[ $PY == */* && $PY != /* ]]; then
  PY=$PWD/$PY
fi
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8

M=src.t1_player_id.r1_research
H=$OUT/hsl; TRAIN=$H/train_moves; DEV=$H/v2dev_moves; OFF=$H/v2official_moves
SUP=$OUT/sup; MD=$OUT/models; EMB=$OUT/emb; SIG=$OUT/sig
HD=$OUT/hd1; GAMES=$HD/hd1_games.txt; RELEASE=$HD/release; ARCHIVE=$HD/r1_hd1_release.tar.gz
LOGS=$OUT/logs
mkdir -p "$LOGS"
shopt -s nullglob

stage() { echo "=== $(date -u +%FT%TZ) $*"; }
sha() { sha256sum < "$1" | cut -d' ' -f1; }
skip() { [ -e "$1" ] && { echo "skip (exists): $1"; return 0; }; return 1; }
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }

done_or_partial() {
  local output=$1 marker=$2
  if [[ -f $marker ]]; then
    echo "skip (complete): $output"
    return 0
  fi
  if [[ -e $output || -L $output ]]; then
    printf 'Partial output: %s (missing %s). Remove %s by hand before retrying.\n' "$output" "$marker" "$output" >&2
    exit 6
  fi
  return 1
}

check() {
  local split=$REPO/data/splits/r1/assignments.csv
  local path missing=0
  local shards=("$TRAIN"/train_shard_*.npz)
  git -C "$REPO" log -1 --format='code %H %s'
  git -C "$REPO" merge-base --is-ancestor ee0d9f0 HEAD || {
    echo "REPO HEAD must contain ee0d9f0" >&2
    exit 3
  }

  for path in "$split" "$REPO/data/splits/r1/split_manifest.json" "$TRAINING/train_A.csv" \
      "$TRAIN/manifest.json" "$DEV"/hsl_v2_e{0..4}.npz "$OFF"/hsl_{pub2,priv2}.npz \
      "$SUP"/sims/v2_e{0..4}/{candidates,questions}.csv \
      "$TESTS"/player_identification_{test,candidates}2_{public,private}.csv; do
    if [[ ! -f $path ]]; then
      echo "Missing input: $path" >&2
      missing=1
    fi
  done
  if (( ${#shards[@]} == 0 )); then
    echo "Missing input: $TRAIN/train_shard_*.npz" >&2
    missing=1
  fi
  if (( missing )); then
    exit 3
  fi

  [[ $(sha "$split") == 9941054634840e77a49d5baa366c44d5f2f09b9e1e17104cda2946437d851883 ]] || {
    echo "R1 split SHA-256 mismatch: $split" >&2
    exit 3
  }
  "$PY" -B -c '
from pathlib import Path
import sys

for name in sys.argv[1:]:
    compile(Path(name).read_bytes(), name, "exec")
' src/t1_player_id/r1_research/{hd_specialist,hsl_seqmodel,humansl_extract_modes,humansl_features}.py
  "$PY" -B - "$DEVICE" <<'PY'
import sys
import torch

available = torch.cuda.is_available()
print(f"torch={torch.__version__} torch.cuda.is_available()={available}")
if sys.argv[1] == "cuda" and not available:
    sys.exit("DEVICE=cuda requires torch CUDA support and an available GPU")
PY
  "$PY" -B - "$TRAINING/train_A.csv" "${shards[0]}" \
    "$SUP/sims/v2_e0/candidates.csv" "$TESTS/player_identification_candidates2_public.csv" <<'PY'
import csv
import re
import sys

import numpy as np
from src.t1_player_id.r1_research.hd_specialist import hd_of

csv.field_size_limit(2**31 - 1)

def first_sgf(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return next(csv.DictReader(stream), {}).get("sgf_content", "")

training, shard, *candidates = sys.argv[1:]
if "HD[" not in first_sgf(training):
    sys.exit(f"TRAINING is not v1.1: {training}")

with np.load(shard, allow_pickle=False) as arrays:
    if "game_id" not in arrays or "player_id" not in arrays:
        sys.exit(f"Missing game_id or player_id array: {shard}")
    ids = arrays["game_id"]
    if (ids.ndim != 1 or ids.dtype.kind != "U" or not len(ids)
            or arrays["player_id"].shape != ids.shape
            or any(not re.fullmatch(r"train_[A-Z]+\.csv:[0-9]+", game) for game in ids)):
        sys.exit(f"Invalid training game_id array: {shard}")

for path in candidates:
    try:
        hd = hd_of(first_sgf(path))
    except (ValueError, csv.Error) as error:
        sys.exit(f"{path}: {error}")
    print(f"{path}: first candidate HD={hd}")
PY
  if ! nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader; then
    if [[ $DEVICE == cuda ]]; then
      exit 3
    fi
    echo "nvidia-smi unavailable"
  fi
  echo "CHECK OK"
}

overlap() {
  "$PY" -B - "$TRAIN" "$GAMES" <<'PY'
from pathlib import Path
import sys

import numpy as np

train, games = map(Path, sys.argv[1:])
listed = set(games.read_text(encoding="utf-8").splitlines())
remaining = listed.copy()
for shard in sorted(train.glob("train_shard_*.npz")):
    with np.load(shard, allow_pickle=False) as arrays:
        remaining.difference_update(arrays["game_id"])

present = len(listed) - len(remaining)
print(f"listed={len(listed)} present={present} absent={len(remaining)}")
if not listed or present * 100 < len(listed) * 99:
    sys.exit(5)
PY
}

list() {
  done_or_partial "$GAMES" "$GAMES.json" || "$PY" -u -m "$M.hd_specialist" train-list \
    --root "$REPO" --training "$TRAINING" --hd 1 --out "$GAMES"
  overlap
}

train() {
  local manifest_sha games_sha
  if done_or_partial "$MD/H1.pt" "$MD/H1.json"; then
    return
  fi
  # A train-only invocation still validates the list before using the GPU.
  if ! has list; then
    overlap
  fi
  manifest_sha=$(sha "$TRAIN/manifest.json")
  games_sha=$(sha "$GAMES")
  "$PY" -u -m "$M.hsl_seqmodel" train --train-dir "$TRAIN" --train-manifest-sha256 "$manifest_sha" --out "$MD/H1.pt" \
    --d-model 256 --layers 4 --heads 8 --seed 48 --out-dim 256 --max-moves 160 --steps 20000 --players 128 --refs 5 \
    --lr 3e-4 --weight-decay 0.05 --warmup 500 --temperature 0.1 --val-fraction 0.05 --eval-every 500 --device "$DEVICE" \
    --bf16 --dropout 0.1 --move-drop 0.2 --crop-prob 0.5 --ema 0.999 --games-file "$GAMES" --games-file-sha256 "$games_sha"
}

embed() {
  local part input model_sha=
  mkdir -p "$EMB"
  for part in dev off; do
    done_or_partial "$EMB/H1_$part" "$EMB/H1_$part/manifest.json" && continue
    case $part in dev) input=$DEV;; off) input=$OFF;; esac
    if [[ -z $model_sha ]]; then
      if [[ ! -f $MD/H1.json ]]; then
        echo "Missing embed input: $MD/H1.json. Complete the train stage first." >&2
        exit 3
      fi
      model_sha=$(sha "$MD/H1.pt")
    fi
    "$PY" -u -m "$M.hsl_seqmodel" embed --model "$MD/H1.pt" --model-sha256 "$model_sha" \
      --hsl-in "$input" --out "$EMB/H1_$part" --device "$DEVICE"
  done
}

signal() {
  mkdir -p "$SIG"
  if ! done_or_partial "$SIG/HD1_dev" "$SIG/HD1_dev/manifest.json"; then
    if [[ ! -f $EMB/H1_dev/manifest.json ]]; then
      echo "Missing signal input: $EMB/H1_dev/manifest.json. Complete the embed stage first." >&2
      exit 3
    fi
    "$PY" -u -m "$M.hd_specialist" signal \
      --emb "$EMB/H1_dev" --mode dev --sup "$SUP" --hd 1 --out "$SIG/HD1_dev"
  fi
  if ! done_or_partial "$SIG/HD1_off" "$SIG/HD1_off/manifest.json"; then
    if [[ ! -f $EMB/H1_off/manifest.json ]]; then
      echo "Missing signal input: $EMB/H1_off/manifest.json. Complete the embed stage first." >&2
      exit 3
    fi
    "$PY" -u -m "$M.hd_specialist" signal \
      --emb "$EMB/H1_off" --mode official --test-dir "$TESTS" --hd 1 --out "$SIG/HD1_off"
  fi
}

directory_sums() (
  cd "$1"
  # Use stable ordering and relative paths, with sha256sum's filename escaping.
  find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
)

pack() {
  local work archive part
  if ! skip "$RELEASE"; then
    work=$(mktemp -d "$HD/.release.XXXXXXXX")
    chmod 775 "$work"
    mkdir -p "$work"/{sig/HD1_dev,sig/HD1_off,models,hd1,logs}
    for part in dev off; do
      cp -- "$SIG/HD1_$part/manifest.json" "$SIG/HD1_$part"/score_*.npz "$work/sig/HD1_$part/"
    done
    cp -- "$MD/H1.json" "$work/models/"
    cp -- "$GAMES.json" "$work/hd1/"
    cp -- "$LOGS"/hd1_*.log "$work/logs/"
    directory_sums "$work" > "$work/SHA256SUMS"
    mv -T -- "$work" "$RELEASE"
  fi
  if ! skip "$ARCHIVE"; then
    archive=$(mktemp "$HD/.r1_hd1_release.XXXXXXXX")
    tar -czf "$archive" -C "$HD" release
    chmod 664 "$archive"
    mv -T -- "$archive" "$ARCHIVE"
  fi
  sha256sum -- "$ARCHIVE"
}

artifacts=()
for step in check list train embed signal pack; do
  if has "$step"; then
    log=$LOGS/hd1_$step.log
    stage "$step" | tee -a "$log"
    "$step" 2>&1 | tee -a "$log"
    case $step in
      list) artifacts+=("$GAMES" "$GAMES.json");;
      train) artifacts+=("$MD/H1.pt" "$MD/H1.json");;
      embed) artifacts+=("$EMB/H1_dev" "$EMB/H1_off");;
      signal) artifacts+=("$SIG/HD1_dev" "$SIG/HD1_off");;
      pack) artifacts+=("$RELEASE" "$ARCHIVE");;
    esac
  fi
done

for artifact in "${artifacts[@]}"; do
  if [[ -f $artifact ]]; then
    digest=$(sha "$artifact")
  elif [[ -d $artifact ]]; then
    digest=$(directory_sums "$artifact" | sha256sum | cut -d' ' -f1)
  else
    continue
  fi
  printf 'ARTIFACT sha256=%s %s\n' "$digest" "$artifact"
done
