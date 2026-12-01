"""Environment and resource audit; never reads holdout answers."""
import argparse
import json
import os
import platform
import subprocess
from pathlib import Path
import torch
from .contracts import write_json, sha256, git_command

def command(args):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=30)
        return {"exit": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": str(e)}

def inspect(root, sup, checkpoint=None):
    root, sup = Path(root).resolve(), Path(sup).resolve()
    gpu = torch.cuda.is_available()
    result = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cuda_available": gpu, "bf16": gpu and torch.cuda.is_bf16_supported(),
              "gpu": [{"name": torch.cuda.get_device_name(i), "bytes": torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())],
              "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
              "memory": command(["free", "-b"]), "nvidia_smi": command(["nvidia-smi"]),
              "gpu_processes": command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]),
              "target": {"path": "/mnt/aicup/r1-player-id", "exists": Path("/mnt/aicup/r1-player-id").exists(), "writable": os.access("/mnt/aicup/r1-player-id", os.W_OK)},
              "root": str(root), "sup": str(sup), "git": command(git_command("rev-parse", "HEAD")),
              "inputs": {str(p): p.exists() for p in [root/"training", root/"data/raw/aicup2026-go-v1.1/training", root/"data/splits/r1/assignments.csv", root/"data/splits/r1/split_manifest.json", sup/"seq/train_L96.npz", sup/"seq/sims_L96.pkl", root/"data/raw/player_identification_v2_tests_20261108/tests"]}}
    for name in ("memory.max", "cpu.max"):
        p = Path("/sys/fs/cgroup")/name
        result[name] = p.read_text().strip() if p.exists() else None
    result["checkpoint"] = {"path": str(checkpoint), "sha256": sha256(checkpoint)} if checkpoint and Path(checkpoint).is_file() else "MISSING"
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--root", default="."); p.add_argument("--sup", default="exp/t1/r1_research")
    p.add_argument("--checkpoint"); p.add_argument("--out", required=True)
    a = p.parse_args(); report = inspect(a.root, a.sup, a.checkpoint)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); write_json(a.out, report)
    print(json.dumps(report, indent=2))
