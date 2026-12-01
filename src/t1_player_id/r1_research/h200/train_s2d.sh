#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ $# -eq 1 ]] || { echo "Usage: $0 existing_encoder_checkpoint" >&2; exit 2; }
R1_INIT="$(realpath "$1")"; shift
r1_ready "$R1_INIT"
"$R1_PY" -m "$R1_MOD.benchmark_gate" --sup "$R1_SUP" --checkpoint "$R1_INIT"
exec "$R1_PY" -m "$R1_MOD.train_sets" --mode s2d --cache "$R1_SUP/seq/train_L96.npz" \
  --init "$R1_INIT" --out "$R1_SUP/runs/s2d_$(date -u +%Y%m%dT%H%M%S)_$$" \
  --players 32 --steps 2000 --microbatch "$R1_MICROBATCH" --accum 1 --lr 1e-5 --freeze-steps 100 \
  --temperature 0.1 --amp --seed 42 --lock "$R1_SUP/gpu.lock"
