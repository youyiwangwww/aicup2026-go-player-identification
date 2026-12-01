"""Fail closed before real GPU training."""
from pathlib import Path
import os
import torch

def check():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA/BF16 unavailable")
    root = Path.cwd()
    if not os.access(root, os.W_OK):
        raise PermissionError(root)
    # Confirm actual NAS write, not just mode bits; remove only our exclusive probe.
    probe = root/"exp/t1/r1_research"/f"write_probe_{os.getpid()}"
    with probe.open("x") as f:
        f.write("write test\n"); f.flush(); os.fsync(f.fileno())
    probe.unlink()
    print({"gpu": torch.cuda.get_device_name(), "bf16": True, "write": "PASS"})

if __name__ == "__main__": check()
