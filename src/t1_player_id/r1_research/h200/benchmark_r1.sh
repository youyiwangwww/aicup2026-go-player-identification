#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ $# -eq 1 ]] || { echo "Usage: $0 existing_encoder_checkpoint" >&2; exit 2; }
R1_INIT="$(realpath "$1")"
r1_ready "$R1_INIT"
R1_BENCH="$R1_SUP/benchmark_$(date -u +%Y%m%dT%H%M%S)_$$"
for mode in arcface s2d; do
  "$R1_PY" -m "$R1_MOD.train_sets" --mode "$mode" --cache "$R1_SUP/seq/train_L96.npz" \
    --init "$R1_INIT" --out "$R1_BENCH/$mode" --players 32 --steps 20 --microbatch "$R1_MICROBATCH" \
    --accum 1 --lr 1e-5 --freeze-steps 2 --amp --seed 42 --save-every 20 --lock "$R1_SUP/gpu.lock"
done
"$R1_PY" -m "$R1_MOD.benchmark_gate" --sup "$R1_SUP" --checkpoint "$R1_INIT" --record "$R1_BENCH"
