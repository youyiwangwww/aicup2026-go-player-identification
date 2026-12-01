"""Checkpoint-specific train-only center and fixed reference/query shape cohort."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .train_seq import encoder_from_cfg, canon_np
from .train_sets import micro_embeddings
from .backend import train_center, l2
from .contracts import sha256, verify_hash, write_json

def build(cache, checkpoint, out, device="cuda", batch=128, seed=20261114, cohort_size=1000):
    z = np.load(cache, allow_pickle=False)
    meta = json.loads(Path(str(cache)+".json").read_text())
    verify_hash(cache, meta["cache_sha256"])
    if meta["partition"] != "train" or set(z["partition"].tolist()) != {"train"}:
        raise ValueError("train-only cache required")
    ck = torch.load(checkpoint, weights_only=False, map_location="cpu"); cfg = ck["cfg"]
    model = encoder_from_cfg(cfg, device)
    model.load_state_dict(ck["model"]); model.eval()
    arrays = {k: z[k] for k in ("tok", "col", "tcol", "hd")}
    if cfg.get("canon"):
        arrays["tok"] = canon_np(arrays["tok"], arrays["col"], arrays["tcol"])
    embs = []
    with torch.no_grad():
        for i in range(0, len(z["y"]), batch):
            embs.append(micro_embeddings(model, arrays, np.arange(i, min(i+batch, len(z["y"]))), torch.device(device), batch, device.startswith("cuda"), False).cpu().numpy())
    e = np.concatenate(embs); center = train_center(e, z["partition"])
    groups = {int(p): np.flatnonzero(z["y"] == p) for p in np.unique(z["y"])}
    eligible = sorted(p for p, ids in groups.items() if len(ids) >= 30)
    if len(eligible) < 2:
        raise ValueError("cohort requires >=2 train players with >=30 games")
    rng = np.random.default_rng(seed)
    players = rng.choice(eligible, min(cohort_size, len(eligible)), replace=False)
    selected = np.stack([rng.choice(groups[int(p)], 30, replace=False) for p in players])
    output = {"center": center, "cohort_ref": l2(e[selected[:, :10]].mean(1)), "cohort_players": z["players"][players]}
    for n in (1, 2, 3, 5, 10, 15, 20):
        output[f"cohort_query_{n}"] = l2(e[selected[:, 10:10+n]].mean(1))
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        np.savez(f, **output)
    write_json(str(out)+".json", {"partition": "train", "checkpoint_sha256": sha256(checkpoint),
               "cache_sha256": sha256(cache), "split_hash": meta["split_hash"], "data_hash": meta["data_hash"],
               "seed": seed, "cohort_players": len(players), "cohort_games_per_player": 30, "sha256": sha256(out)})

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("cache", "checkpoint", "out"):
        p.add_argument("--"+arg, required=True)
    p.add_argument("--device", default="cuda"); p.add_argument("--batch", type=int, default=128)
    a = p.parse_args(); build(a.cache, a.checkpoint, a.out, a.device, a.batch)
