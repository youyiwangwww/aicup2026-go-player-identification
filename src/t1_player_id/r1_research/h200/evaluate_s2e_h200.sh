#!/usr/bin/env bash
set -euo pipefail
R1_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$R1_REPO"
R1_PY="${R1_PYTHON:-python3}"
exec "$R1_PY" -m src.t1_player_id.r1_research.s2e_evaluate --repo "$R1_REPO" "$@"
