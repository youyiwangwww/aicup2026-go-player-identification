"""Dev-only candidate-pool adaptation; never produces official submissions."""
import argparse
import copy
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import train_seq as TS
from .backend import prototypes, l2
from .contracts import EPISODES, sha256, verify_hash, write_json, code_identity
from .episodic import prototype_loss
from .train_sets import backbone_trainable, micro_embeddings

RULE_STATUS = "dev-only; uses candidate-pool games with candidate IDs as labels; official use requires organizer clarification"


@torch.no_grad()
def score(model, s, cfg, tables, device, batch):
    """Keep dump_scores.export's enumeration, dtypes and scoring verbatim."""
    model.eval()
    pids = sorted(s["cand"])
    cand, owner, query, qowner = [], [], [], []
    for i, p in enumerate(pids):
        cand.extend(s["cand"][p]); owner.extend([i]*len(s["cand"][p]))
    for i, (qid, games) in enumerate(s["questions"]):
        query.extend(games); qowner.extend([i]*len(games))

    def embedding(games):
        if cfg.get("canon"):
            games = TS.canon_games(games)
        return TS.embed(model, games, tables, device, 1 if cfg.get("canon") else 8, bs=batch).cpu().numpy()

    ce, qe = embedding(cand), embedding(query)
    c, _ = prototypes(ce, owner, [g[2] for g in cand], len(pids))
    q = np.zeros((len(s["questions"]), ce.shape[1]), np.float32)
    np.add.at(q, qowner, qe)
    return dict(sim=l2(q)@c.T, pids=np.array(pids), qids=np.array([q for q, _ in s["questions"]]),
                candidate_embeddings=ce, candidate_owner=np.array(owner), candidate_color=np.array([g[2] for g in cand]),
                query_embeddings=qe, query_owner=np.array(qowner), query_color=np.array([g[2] for g in query]))


def candidate_arrays(candidates, cfg):
    # This helper deliberately accepts candidates only, never the episode/questions.
    games, indices = [], []
    for pid in sorted(candidates):
        group = candidates[pid]
        if len(group) != 10:
            raise ValueError("V2 adaptation requires exactly ten games per candidate")
        indices.append(np.arange(len(games), len(games)+10))
        games.extend(group)
    if not games:
        raise ValueError("empty candidate pool")
    if cfg.get("canon"):
        games = TS.canon_games(games)
    arrays = {"tok": np.stack([g[0] for g in games]), "col": np.stack([g[1] for g in games]),
              "tcol": np.array([g[2] for g in games]), "hd": np.array([g[3] for g in games])}
    return arrays, indices


def export(sup, checkpoint, out_root, steps=(50, 100, 200), players=32, lr=1e-5,
           freeze_steps=25, temperature=0.1, seed=42, microbatch=16, amp=False,
           device="cuda", batch=128):
    steps = sorted(set(steps))
    if (not steps or min(steps) < 0 or players < 1 or microbatch < 1 or batch < 1
            or freeze_steps < 0 or not np.isfinite(lr) or lr <= 0
            or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("invalid adaptation settings")
    device = torch.device(device)
    if amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("AMP BF16 requested without supported CUDA")
    root = Path(out_root)
    # Reject all pre-existing target directories before creating any output.
    for n in steps:
        if (root/f"tta_{n}").exists():
            raise FileExistsError(root/f"tta_{n}")
    initial_hash = sha256(checkpoint)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    verify_hash(checkpoint, initial_hash)
    cfg = ck["cfg"]
    model = TS.encoder_from_cfg(cfg, device)
    model.load_state_dict(ck["model"])
    # Independent CPU snapshot, including when the model itself runs on CPU.
    initial = copy.deepcopy(ck["model"])
    sims_path = Path(sup)/"seq"/f"sims_L{cfg['L']}.pkl"
    with sims_path.open("rb") as f:
        sims = pickle.load(f)
    if set(sims) != set(EPISODES):
        raise ValueError("require exactly approved dev episodes; holdout forbidden")
    if any(not ep.startswith(("v1_", "v2_")) for ep in EPISODES):
        raise ValueError("unknown development episode version")
    settings = dict(steps=steps, players=players, lr=lr, freeze_steps=freeze_steps,
                    temperature=temperature, seed=seed, microbatch=microbatch,
                    amp=amp, device=str(device), batch=batch, weight_decay=0.05,
                    betas=[0.9, 0.98], clip=1.0, query_K=[1, 2, 3, 5],
                    recompute_activations=True, rule_status=RULE_STATUS)
    base = dict(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=initial_hash,
                pooling=cfg.get("pooling", "all"), code=code_identity(), torch=torch.__version__,
                cuda=torch.version.cuda, epoch=ck.get("epoch"), step=ck.get("step"),
                encoder_only="head" not in ck, has_optimizer="opt" in ck,
                sims_cache_sha256=sha256(sims_path), scores={})
    manifests = {}
    for n in steps:
        (root/f"tta_{n}").mkdir(parents=True, exist_ok=False)
        manifests[n] = copy.deepcopy(base)
        manifests[n]["tta"] = dict(settings, target_steps=n, episodes={})
    tables = TS.sym_tables().to(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for ordinal, ep in enumerate(EPISODES):
        model.load_state_dict(initial)
        backbone_trainable(model, True)
        episode_seed = seed + ordinal
        random.seed(episode_seed); np.random.seed(episode_seed); torch.manual_seed(episode_seed)
        rng = np.random.default_rng(episode_seed)
        s = sims[ep]
        sync(); start = time.perf_counter()
        losses, curve = [], []

        def save(n, payload=None):
            sync(); scoring_start = time.perf_counter()
            if payload is None:
                payload = score(model, s, cfg, tables, device, batch)
            path = root/f"tta_{n}"/f"scores_{ep}.npz"
            np.savez(path, **payload)
            sync()
            manifests[n]["scores"][ep] = sha256(path)
            manifests[n]["tta"]["episodes"][ep] = dict(
                seed=episode_seed, adapted=ep.startswith("v2_") and n > 0,
                completed_steps=n if ep.startswith("v2_") else 0,
                loss_curve=copy.deepcopy(curve), last_loss=losses[-1] if losses else None,
                mean_loss=float(np.mean(losses)) if losses else None,
                seconds=time.perf_counter()-start, scoring_seconds=time.perf_counter()-scoring_start)

        if ep.startswith("v1_"):
            payload = score(model, s, cfg, tables, device, batch)
            for n in steps:
                save(n, payload)
            continue
        arrays, indices = candidate_arrays(s["cand"], cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.05)
        if 0 in steps:
            save(0)
        for step in range(1, max(steps)+1):
            backbone_trainable(model, step > freeze_steps)
            model.train(); opt.zero_grad(set_to_none=True)
            chosen = rng.choice(len(indices), min(players, len(indices)), replace=False)
            k = int(rng.choice([1, 2, 3, 5]))
            # prototype_loss expects reference games first, then query games:
            # permutation[:10-K] is support, permutation[10-K:] is query.
            ids = np.stack([rng.permutation(indices[i]) for i in chosen])
            emb = micro_embeddings(model, arrays, ids, device, microbatch, amp)
            loss = prototype_loss(emb.reshape(len(chosen), 10, -1), 10-k, temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite adaptation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            if step % 10 == 0 or step in steps:
                curve.append(dict(step=step, loss=losses[-1], mean_last_10=float(np.mean(losses[-10:]))))
            if step in steps:
                save(step)
    verify_hash(checkpoint, initial_hash)
    for n in steps:
        write_json(root/f"tta_{n}"/"scores_manifest.json", manifests[n])
    return manifests


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sup", required=True); p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-root", required=True)
    p.add_argument("--steps", type=int, nargs="+", default=[50, 100, 200])
    p.add_argument("--players", type=int, default=32); p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--freeze-steps", type=int, default=25)
    p.add_argument("--temperature", type=float, default=0.1); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--microbatch", type=int, default=16); p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="cuda"); p.add_argument("--batch", type=int, default=128)
    return p


if __name__ == "__main__":
    print(json.dumps(export(**vars(parser().parse_args())), indent=2))
