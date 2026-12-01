import argparse
import json
from pathlib import Path
from .contracts import sha256, verify_hash, write_json
import torch
import os

def gate(sup, checkpoint, record=None):
    sup = Path(sup); path = sup/"benchmark_pass.json"
    cache = sup/"seq/train_L96.npz"
    identity = {"checkpoint_sha256": sha256(checkpoint), "cache_sha256": sha256(cache), "gpu": torch.cuda.get_device_name(), "microbatch": int(os.environ.get("R1_MICROBATCH", "16"))}
    if record:
        for mode in ("arcface", "s2d"):
            d = Path(record)/mode
            config = json.loads((d/"config.json").read_text())
            report = json.loads((d/"summary_step20.json").read_text())
            if report["completed_steps"] != 20 or config["init_sha256"] != identity["checkpoint_sha256"] or config["train_cache_sha256"] != identity["cache_sha256"]:
                raise ValueError("benchmark incomplete or mismatched")
            if config["microbatch"] != identity["microbatch"] or config["players"] != 32 or config["accum"] != 1 or not config["amp"]:
                raise ValueError("benchmark effective batch/precision/microbatch mismatch")
        # Preserve old benchmark passes; append a new version and atomically update pointer.
        version = sup/("benchmark_pass_"+Path(record).name+".json")
        payload = identity | {"directory": str(Path(record).resolve()), "status": "PASS"}
        write_json(version, payload)
        with path.with_suffix(".tmp").open("w") as f:
            json.dump(payload, f, indent=2)
        os.replace(path.with_suffix(".tmp"), path)
    saved = json.loads(path.read_text())
    if any(saved[k] != v for k, v in identity.items()):
        raise ValueError("benchmark hardware/input mismatch")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--sup", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--record")
    a = p.parse_args(); gate(a.sup, a.checkpoint, a.record)
