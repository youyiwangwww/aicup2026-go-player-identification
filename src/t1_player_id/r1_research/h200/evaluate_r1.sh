#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
[[ $# -eq 2 ]] || { echo "Usage: $0 candidate_checkpoint incumbent_run03_checkpoint" >&2; exit 2; }
R1_INIT="$(realpath "$1")"
R1_BASE="$(realpath "$2")"
r1_ready "$R1_INIT"
R1_EVAL="$R1_SUP/evaluation_$(date -u +%Y%m%dT%H%M%S)_$$"
mkdir "$R1_EVAL"
"$R1_PY" -m "$R1_MOD.dump_scores" --sup "$R1_SUP" --checkpoint "$R1_INIT" --out "$R1_EVAL/scores"
"$R1_PY" -m "$R1_MOD.dump_scores" --sup "$R1_SUP" --checkpoint "$R1_BASE" --out "$R1_EVAL/incumbent_scores"
"$R1_PY" -m "$R1_MOD.train_stats" --cache "$R1_SUP/seq/train_L96.npz" --checkpoint "$R1_INIT" --out "$R1_EVAL/train_stats.npz"
for version in legacy conservative; do
  R1_EXTRA=()
  [[ "$version" == conservative ]] && R1_EXTRA=(--conservative)
  "$R1_PY" -m "$R1_MOD.fusion" --sup "$R1_SUP" --scores "$R1_EVAL/scores" --out "$R1_EVAL/$version" \
    --incumbent "$R1_ROOT/docs/r1_handover_20261114/run03/fusion_fp2.json" \
    --baseline-scores "$R1_EVAL/incumbent_scores" \
    --train-stats "$R1_EVAL/train_stats.npz" "${R1_EXTRA[@]}"
done
echo "Completed development fused comparisons: $R1_EVAL"
