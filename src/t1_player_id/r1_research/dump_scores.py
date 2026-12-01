"""Explicit checkpoint -> all approved simulation scores and per-game embeddings."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from . import train_seq as TS
from .contracts import EPISODES, sha256, write_json, verify_hash, code_identity


def export(sup, checkpoint, out, device="cuda", batch=128):
    sup, out = Path(sup), Path(out)
    checkpoint_hash = sha256(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    verify_hash(checkpoint, checkpoint_hash)
    cfg = ck["cfg"]
    model = TS.encoder_from_cfg(cfg, device)
    model.load_state_dict(ck["model"]); model.eval()
    sims_path = sup/"seq"/f"sims_L{cfg['L']}.pkl"
    with sims_path.open("rb") as f:
        sims = pickle.load(f)
    if set(sims) != set(EPISODES):
        raise ValueError("require exactly the eight approved dev episodes; holdout forbidden")
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"checkpoint": str(Path(checkpoint).resolve()), "checkpoint_sha256": checkpoint_hash,
                "pooling": cfg.get("pooling", "all"),
                "code": code_identity(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "epoch": ck.get("epoch"), "step": ck.get("step"), "encoder_only": "head" not in ck,
                "has_optimizer": "opt" in ck, "sims_cache_sha256": sha256(sims_path), "scores": {}}
    T = TS.sym_tables().to(device)
    with torch.no_grad():
        for ep in EPISODES:
            s = sims[ep]; pids = sorted(s["cand"])
            cand, owner, query, qowner = [], [], [], []
            for i, p in enumerate(pids):
                cand.extend(s["cand"][p]); owner.extend([i]*len(s["cand"][p]))
            for i, (qid, games) in enumerate(s["questions"]):
                query.extend(games); qowner.extend([i]*len(games))
            def embedding(games):
                if cfg.get("canon"):
                    games = TS.canon_games(games)
                return TS.embed(model, games, T, device, 1 if cfg.get("canon") else 8, bs=batch).cpu().numpy()
            ce, qe = embedding(cand), embedding(query)
            from .backend import prototypes, l2
            c, _ = prototypes(ce, owner, [g[2] for g in cand], len(pids))
            q = np.zeros((len(s["questions"]), ce.shape[1]), np.float32)
            np.add.at(q, qowner, qe)
            path = out/f"scores_{ep}.npz"
            np.savez(path, sim=l2(q)@c.T, pids=np.array(pids), qids=np.array([q for q, _ in s["questions"]]),
                     candidate_embeddings=ce, candidate_owner=np.array(owner), candidate_color=np.array([g[2] for g in cand]),
                     query_embeddings=qe, query_owner=np.array(qowner), query_color=np.array([g[2] for g in query]))
            manifest["scores"][ep] = sha256(path)
    verify_hash(checkpoint, manifest["checkpoint_sha256"])
    write_json(out/"scores_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sup", required=True); p.add_argument("--checkpoint", required=True); p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda"); p.add_argument("--batch", type=int, default=128)
    a = p.parse_args(); print(json.dumps(export(a.sup, a.checkpoint, a.out, a.device, a.batch), indent=2))
