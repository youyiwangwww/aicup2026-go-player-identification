"""Matched exposure ArcFace control / S2d trainer. Step-boundary resume only."""
import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as recompute
from .train_seq import Enc, Arc, canon_np, encoder_from_cfg
from .episodic import EpisodeSampler, prototype_loss
from .contracts import sha256, write_json, verify_hash, code_identity


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def backbone_trainable(model, enabled):
    for name, param in model.named_parameters():
        param.requires_grad_(enabled or name.startswith("proj."))


def micro_embeddings(model, arrays, ids, device, microbatch, amp, recompute_activations=True):
    outputs = []
    flat = np.asarray(ids).reshape(-1)
    for start in range(0, len(flat), microbatch):
        ix = flat[start:start+microbatch]
        args = [torch.as_tensor(arrays[k][ix], dtype=torch.long, device=device) for k in ("tok", "col", "tcol", "hd")]
        def forward(*inputs):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                return model(*inputs)
        if recompute_activations and model.training and torch.is_grad_enabled():
            outputs.append(recompute(forward, *args, use_reentrant=False, preserve_rng_state=True))
        else:
            outputs.append(forward(*args))
    return torch.cat(outputs)


def train(a):
    if a.steps < 1 or a.accum < 1 or a.microbatch < 1 or a.freeze_steps < 0:
        raise ValueError("invalid training budget")
    out = Path(a.out)
    if a.resume:
        if not (out/"state.pt").is_file():
            raise FileNotFoundError("resume requires existing state.pt")
    else:
        out.mkdir(parents=True, exist_ok=False)
    # Atomic exclusive lock protects both modes on one device; no implicit stale-lock deletion.
    lock = Path(a.lock)
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        return _train(a, out)
    finally:
        lock.unlink()


def _train(a, out):
    device = torch.device(a.device)
    if a.amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("AMP BF16 requested without supported CUDA")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    z = np.load(a.cache, allow_pickle=False)
    meta = json.loads(Path(a.cache+".json").read_text())
    verify_hash(a.cache, meta["cache_sha256"])
    for key in ("partition", "game_id", "rank", "moves_hash"):
        if key not in z:
            raise ValueError(f"auditable train cache missing {key}; rebuild with prepare_train")
    if meta["partition"] != "train" or len(np.unique(z["moves_hash"])) != len(z["y"]):
        raise ValueError("invalid train provenance or duplicate game content")
    arrays = {k: z[k] for k in ("tok", "col", "tcol", "hd", "y")}
    initial_hash = sha256(a.init)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    verify_hash(a.init, initial_hash)
    cfg = ck["cfg"]
    if arrays["tok"].shape[1] != cfg["L"]:
        raise ValueError("sequence length differs from encoder start")
    model = encoder_from_cfg(cfg, device)
    model.load_state_dict(ck["model"], strict=True)
    if cfg.get("canon"):
        arrays["tok"] = canon_np(arrays["tok"], arrays["col"], arrays["tcol"])
    head = Arc(int(arrays["y"].max())+1, model.proj.out_features).to(device)
    head_status = "unused_s2d" if a.mode == "s2d" else "REINITIALIZED_HEAD_AND_OPTIMIZER"
    # A head is valid only when its class mapping/cache provenance is identical.
    if a.mode == "arcface" and "head" in ck and ck.get("train_cache_sha256") == meta["cache_sha256"]:
        head.load_state_dict(ck["head"], strict=True)
        head_status = "RESTORED_HEAD_NEW_OPTIMIZER"
    if a.require_original_head and head_status != "RESTORED_HEAD_NEW_OPTIMIZER":
        raise ValueError("original ArcFace head/class mapping cannot be verified")
    backbone = [p for n, p in model.named_parameters() if not n.startswith("proj.")]
    projection = list(model.proj.parameters()) + (list(head.parameters()) if a.mode == "arcface" else [])
    opt = torch.optim.AdamW([{"params": backbone, "lr": a.lr}, {"params": projection, "lr": a.lr}],
                            betas=(0.9, 0.98), weight_decay=0.05)
    sampler = EpisodeSampler(arrays["y"], z["game_id"], z["partition"], z["rank"],
                             p=a.players, references=10, seed=a.seed, hard_probability=a.hard_probability)
    settings = vars(a).copy()
    settings.update(init_sha256=initial_hash, train_cache_sha256=meta["cache_sha256"],
                    split_hash=meta["split_hash"], data_hash=meta["data_hash"], head_status=head_status,
                    torch=torch.__version__, cuda=torch.version.cuda, encoder_cfg=cfg)
    settings["code"] = code_identity()
    start, exposures, best = 0, 0, -1.0
    if a.resume:
        state = torch.load(out/"state.pt", map_location="cpu", weights_only=False)
        for key in settings:
            if key not in ("resume", "stop_after") and settings[key] != state["settings"][key]:
                raise ValueError(f"resume setting changed: {key}")
        model.load_state_dict(state["model"]); head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        sampler.load_state_dict(state["sampler"]); restore_rng(state["rng"])
        start, exposures = state["step"], state["exposures"]
    else:
        write_json(out/"config.json", settings)
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    params = list(model.parameters()) + (list(head.parameters()) if a.mode == "arcface" else [])
    for step in range(start, a.steps):
        backbone_trainable(model, step >= a.freeze_steps)
        model.train(); head.train(); opt.zero_grad(set_to_none=True)
        losses, ks = [], []
        for _ in range(a.accum):
            episode = sampler.sample(); ids = episode["indices"]; ks.append(episode["K"])
            emb = micro_embeddings(model, arrays, ids, device, a.microbatch, a.amp)
            if a.mode == "s2d":
                loss = prototype_loss(emb.reshape(a.players, 10+episode["K"], -1), 10, a.temperature)
            else:
                labels = torch.as_tensor(arrays["y"][ids.reshape(-1)], device=device, dtype=torch.long)
                loss, _ = head(emb, labels, a.margin)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            (loss/a.accum).backward()
            exposures += ids.size; losses.append(float(loss.detach()))
        grad = float(torch.nn.utils.clip_grad_norm_(params, a.clip, error_if_nonfinite=True))
        opt.step()
        rec = {"step": step+1, "loss": float(np.mean(losses)), "gradient_norm": grad,
               "exposures": exposures, "query_K": ks, "backbone_frozen": step < a.freeze_steps,
               "lr": a.lr, "seconds": time.perf_counter()-t0}
        with (out/"log.jsonl").open("a") as f:
            f.write(json.dumps(rec, allow_nan=False)+"\n")
        if (step+1) % a.save_every == 0 or step+1 == a.steps or (a.stop_after and step+1 == a.stop_after):
            state = {"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                     "step": step+1, "exposures": exposures, "cfg": cfg, "epoch": None,
                     "rng": rng_state(), "sampler": sampler.state_dict(), "settings": settings,
                     "train_cache_sha256": meta["cache_sha256"]}
            torch.save(state, out/"state.pt.tmp"); os.replace(out/"state.pt.tmp", out/"state.pt")
            torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": None, "step": step+1,
                        "train_cache_sha256": meta["cache_sha256"]}, out/"ckpt_last.pt.tmp")
            os.replace(out/"ckpt_last.pt.tmp", out/"ckpt_last.pt")
        if a.stop_after and step+1 >= a.stop_after:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-t0
    summary = {"mode": a.mode, "completed_steps": step+1, "seconds": elapsed,
               "exposures_total": exposures, "head_status": head_status,
               "peak_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
               "last_checkpoint_sha256": sha256(out/"ckpt_last.pt"),
               "evaluation": "NOT_RUN: explicit dump_scores + fused evaluation required"}
    with (out/f"summary_step{step+1}.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))
    return summary


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("s2d", "arcface"), required=True)
    ap.add_argument("--cache", required=True); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--amp", action="store_true")
    ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--stop-after", type=int, default=0)
    ap.add_argument("--players", type=int, default=32); ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--freeze-steps", type=int, default=100); ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=0.2); ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--hard-probability", type=float, default=0.5); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-every", type=int, default=100); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--require-original-head", action="store_true")
    ap.add_argument("--lock", default="exp/t1/r1_research/gpu.lock")
    return ap


if __name__ == "__main__":
    train(parser().parse_args())
