#!/usr/bin/env bash
set -euo pipefail
R1_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$R1_ROOT"
if [[ -x "$R1_ROOT/.venv/bin/python" ]]; then
  R1_PY="$R1_ROOT/.venv/bin/python"
elif [[ -x "$R1_ROOT/../.venv/bin/python" ]]; then
  R1_PY="$R1_ROOT/../.venv/bin/python"
else
  R1_PY="$(command -v python3)"
fi
R1_SUP="$R1_ROOT/exp/t1/r1_research"
R1_MOD=src.t1_player_id.r1_research
R1_MICROBATCH="${R1_MICROBATCH:-16}"
export R1_MICROBATCH
export OMP_NUM_THREADS=4
export PYTHONHASHSEED=42
mkdir -p "$R1_SUP"

r1_ready() {
  local initial="$1"
  [[ -r "$initial" ]] || { echo "Missing encoder checkpoint: $initial" >&2; exit 2; }
  [[ -r "$R1_SUP/seq/train_L96.npz.json" ]] || { echo "Missing auditable train cache" >&2; exit 2; }
  [[ -r "$R1_SUP/seq/sims_L96.pkl" ]] || { echo "Missing development sims cache" >&2; exit 2; }
  local processes
  processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  [[ -z "$processes" ]] || { echo "GPU compute processes already active: $processes" >&2; exit 2; }
  "$R1_PY" -m "$R1_MOD.preflight" --root "$R1_ROOT" --sup "$R1_SUP" --checkpoint "$initial" \
    --out "$R1_SUP/preflight_$(date -u +%Y%m%dT%H%M%S)_$$.json"
  "$R1_PY" -m "$R1_MOD.gpu_gate"
}
