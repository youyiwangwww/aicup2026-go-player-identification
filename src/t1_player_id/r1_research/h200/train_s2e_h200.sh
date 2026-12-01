#!/usr/bin/env bash
set -euo pipefail
# Resolve this deployed checkout; never embed the Windows development location.
R1_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$R1_REPO"
R1_PY="${R1_PYTHON:-python3}"
"$R1_PY" -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)'
exec "$R1_PY" -m src.t1_player_id.r1_research.s2e_h200 train --repo "$R1_REPO" "$@"
