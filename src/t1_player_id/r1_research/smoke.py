"""Explicitly SYNTHETIC local GPU smoke; never a real-data/H200 benchmark."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .train_seq import Enc
from .train_sets import parser, train
from .contracts import sha256, write_json

def run(out, device="cuda"):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    if device.startswith("cuda"):
        import subprocess
        active = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if active:
            raise RuntimeError("GPU compute process already running")
    rng = np.random.default_rng(42); n, length = 32*15, 96
    cache = out/"synthetic_train.npz"
    np.savez(cache, tok=rng.integers(0, 361, (n, length), dtype=np.int16),
             col=np.tile(np.arange(length)%2, (n, 1)).astype(np.int8), tcol=np.arange(n, dtype=np.int16)%2,
             hd=np.zeros(n, np.int8), y=np.repeat(np.arange(32), 15), players=np.array([f"synthetic_{i}" for i in range(32)]),
             game_id=np.array([f"g{i}" for i in range(n)]), moves_hash=np.array([f"synthetic_hash_{i}" for i in range(n)]),
             partition=np.full(n, "train"), rank=np.full(n, "1D"))
    write_json(str(cache)+".json", {"partition": "train", "cache_sha256": sha256(cache), "split_hash": "SYNTHETIC", "data_hash": "SYNTHETIC"})
    torch.manual_seed(123)
    model = Enc(96, 256, 6)
    checkpoint = out/"synthetic_encoder.pt"
    torch.save({"model": model.state_dict(), "cfg": {"L": 96, "d": 256, "layers": 6, "canon": True}, "epoch": None}, checkpoint)
    reports = {}
    for mode in ("arcface", "s2d"):
        args = ["--mode", mode, "--cache", str(cache), "--init", str(checkpoint), "--out", str(out/mode),
                "--device", device, "--steps", "3", "--players", "32", "--microbatch", "8", "--accum", "1",
                "--freeze-steps", "1", "--save-every", "3", "--lock", str(out/"gpu.lock")]
        if device.startswith("cuda"): args.append("--amp")
        reports[mode] = train(parser().parse_args(args))
    write_json(out/"smoke_report.json", {"evidence": "SYNTHETIC_LOCAL_GPU_ONLY", "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else "cpu", "results": reports})

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--device", default="cuda")
    a = p.parse_args(); run(a.out, a.device)
