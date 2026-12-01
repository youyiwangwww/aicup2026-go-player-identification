#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
nvidia-smi
free -h
ps -eo pid,etime,%cpu,%mem,args | awk '/r1_research.train_sets/ && !/awk/'
find "$R1_SUP/runs" -maxdepth 2 -name log.jsonl -exec tail -n 1 {} \;
