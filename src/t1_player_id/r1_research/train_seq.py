"""R1 exploratory sequence encoder: first-L-ply Transformer + ArcFace over R1 `train` players (laptop GPU, BF16).

Not an R1 registry run. Selection data = dev sims built from R1 pilot+validation players (never trained on).
Usage:
  python -I train_seq.py <support_dir> --name run01 [--L 96 --layers 6 --d 256 --epochs 12 --batch 512 --lr 1e-3]
  --bench 200   : run 200 steps, print throughput / memory and exit
Outputs <support_dir>/runs/<name>/: log.jsonl, ckpt_last.pt, ckpt_best.pt, scores_<ep>.npz (final, full-pool scores)
"""
import argparse, json, math, os, pickle, time, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contracts import ranks, best_selection, EPISODES, sha256, code_identity

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 362
TR = [lambda x, y: (x, y), lambda x, y: (y, x), lambda x, y: (18 - x, y), lambda x, y: (y, 18 - x),
      lambda x, y: (x, 18 - y), lambda x, y: (18 - y, x), lambda x, y: (18 - x, 18 - y), lambda x, y: (18 - y, 18 - x)]


def canon_np(tok, col, tcol):
    """Rotate/reflect each game so the target player's first two own moves are lexicographically minimal
    (the same canonical orientation as the opening fingerprint). tok/col: (N, L) int arrays, tcol: (N,)."""
    T = sym_tables().numpy()
    own = (col == tcol[:, None]) & (tok < 361)
    c = np.cumsum(own, 1)
    i0 = np.argmax(own & (c == 1), 1)
    i1 = np.argmax(own & (c == 2), 1)
    r = np.arange(len(tok))
    m0, m1 = tok[r, i0].astype(np.int64), tok[r, i1].astype(np.int64)
    keys = []
    for k in range(8):
        a, b = T[k][m0], T[k][m1]
        keys.append(((a % 19 * 19 + a // 19) * 19 + b % 19) * 19 + b // 19)  # order by (x0', y0', x1', y1')
    kbest = np.argmin(np.stack(keys, 1), 1)
    return np.take_along_axis(T[kbest], tok.astype(np.int64), 1).astype(tok.dtype)


def canon_games(games):
    if not games:
        return games
    tok = np.stack([g[0] for g in games]); col = np.stack([g[1] for g in games]); tc = np.array([g[2] for g in games])
    ct = canon_np(tok, col, tc)
    return [(ct[i],) + tuple(g[1:]) for i, g in enumerate(games)]


def sym_tables():
    T = np.zeros((8, 363), np.int64)
    for k, f in enumerate(TR):
        for y in range(19):
            for x in range(19):
                x2, y2 = f(x, y)
                T[k, y * 19 + x] = y2 * 19 + x2
        T[k, 361], T[k, 362] = 361, 362
    return torch.from_numpy(T)


class Enc(nn.Module):
    def __init__(self, L, d=256, layers=6, heads=8, emb=256, drop=0.1, pooling="all"):
        super().__init__()
        if pooling not in ("all", "target"):
            raise ValueError("pooling must be all or target")
        self.pooling = pooling  # Metadata only: no new state_dict keys or RNG draws.
        self.tok = nn.Embedding(363, d, padding_idx=PAD)
        self.own = nn.Embedding(3, d)
        self.pos = nn.Embedding(L, d)
        self.tc = nn.Embedding(2, d)
        self.hd = nn.Embedding(2, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, emb)

    def forward(self, tok, col, tcol, hd):
        if tok.shape[1] == 0:
            raise ValueError("sequence width must be positive; use PAD for empty games")
        own = torch.where(col == 2, 2, (col != tcol[:, None]).long())
        x = self.tok(tok) + self.own(own) + self.pos.weight[None, :tok.shape[1]] + self.tc(tcol)[:, None] + self.hd(hd)[:, None]
        pad = tok == PAD
        if self.pooling == "all":
            # Literal legacy path, including its historical empty-input behavior.
            h = self.norm(self.tr(x, src_key_padding_mask=pad))
            m = (~pad).float()[..., None]
            h = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return F.normalize(self.proj(h).float(), dim=-1)
        # Fully padded rows have no softmax support. Unmask one attention position
        # only for those invalid/empty games, then exclude it from the readout.
        attention_pad = pad
        empty = pad.all(1)
        if empty.any():
            attention_pad = pad.clone()
            attention_pad[empty, 0] = False
        h = self.norm(self.tr(x, src_key_padding_mask=attention_pad))
        valid = (~pad) & (col == tcol[:, None])  # PASS=361 remains eligible.
        m = valid.float()[..., None]
        h = (h * m).sum(1) / m.sum(1).clamp(min=1)
        e = F.normalize(self.proj(h).float(), dim=-1)
        # No evidence -> zero embedding, not a learned projection-bias identity.
        return torch.where(valid.any(1)[:, None], e, torch.zeros_like(e))


def encoder_from_cfg(cfg, device="cpu"):
    """Old encoder-only / full-state checkpoints default to the original readout."""
    return Enc(cfg["L"], cfg["d"], cfg["layers"], pooling=cfg.get("pooling", "all")).to(device)


def validate_resume_config(old, new):
    for key in ("L", "d", "layers", "epochs", "batch", "lr", "margin", "balance", "seed", "canon", "pooling", "immutable_checkpoints", "input_manifest_sha256"):
        default = "all" if key == "pooling" else False if key == "immutable_checkpoints" else None
        if old.get(key, default) != new.get(key, default):
            raise ValueError(f"resume configuration changed: {key}")
    if old.get("immutable_checkpoints") and old.get("code") != new.get("code"):
        raise ValueError("immutable run resume requires identical code identity")


def save_exclusive(path, payload):
    # Never replace a checkpoint, including on a repeated/interrupted epoch.
    with open(path, "xb") as f:
        torch.save(payload, f)


def epoch_artifact(out, prefix, epoch):
    path = os.path.join(out, f"{prefix}_epoch{epoch:02d}.pt")
    # A crash between encoder/state commit may leave an orphan. Retain it;
    # replay the epoch from the previous complete RNG state to a new artifact.
    if os.path.exists(path):
        path = os.path.join(out, f"{prefix}_epoch{epoch:02d}_attempt{time.time_ns()}.pt")
    return path


def checkpoint_pointer(out, name, path):
    pointer = os.path.join(out, name + ".json")
    with open(pointer + ".tmp", "w") as f:
        json.dump({"file": os.path.basename(path), "sha256": sha256(path)}, f)
    os.replace(pointer + ".tmp", pointer)


def resolve_pointer(out, name):
    with open(os.path.join(out, name + ".json")) as f:
        p = json.load(f)
    if os.path.basename(p["file"]) != p["file"]:
        raise ValueError("invalid checkpoint pointer")
    path = os.path.join(out, p["file"])
    if sha256(path) != p["sha256"]:
        raise ValueError("checkpoint pointer hash mismatch")
    return path


class Arc(nn.Module):
    def __init__(self, C, emb, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(C, emb) * 0.01)
        self.scale = scale

    def forward(self, e, y, margin):
        cos = e.float() @ F.normalize(self.W.float(), dim=-1).T
        th = torch.acos(cos.gather(1, y[:, None]).clamp(-1 + 1e-6, 1 - 1e-6))
        logits = cos.scatter(1, y[:, None], torch.cos(th + margin)) * self.scale
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean()


@torch.no_grad()
def embed(model, games, T, dev, tta=8, bs=4096):
    """games: list of (tok[L], col[L], tcol, hd) -> (n, emb) L2-normalised, mean over `tta` symmetries."""
    tok = torch.from_numpy(np.stack([g[0] for g in games]).astype(np.int64)).to(dev)
    col = torch.from_numpy(np.stack([g[1] for g in games]).astype(np.int64)).to(dev)
    tc = torch.tensor([g[2] for g in games], device=dev)
    hd = torch.tensor([g[3] for g in games], device=dev)
    out = torch.zeros(len(games), model.proj.out_features, device=dev)
    for k in range(tta):
        for i in range(0, len(games), bs):
            with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16, enabled=torch.device(dev).type == "cuda"):
                out[i:i + bs] += model(T[k][tok[i:i + bs]], col[i:i + bs], tc[i:i + bs], hd[i:i + bs])
    return F.normalize(out, dim=-1)


def wtop5(r):
    r = np.asarray(r, float)
    return float(np.where(r <= 5, np.exp(-(r - 1)), 0).mean())


@torch.no_grad()
def eval_eps(model, sims, sim_dir, eps, T, dev, tta, save_dir=None):
    was_training = model.training
    model.eval()
    res = {}
    for ep in eps:
        S = sims[ep]
        pids = sorted(S["cand"])
        flat, owner = [], []
        for i, p in enumerate(pids):
            flat += S["cand"][p]; owner += [i] * len(S["cand"][p])
        E = embed(model, flat, T, dev, tta)
        owner_t = torch.tensor(owner, device=dev)
        C = torch.zeros(len(pids), E.shape[1], device=dev).index_add_(0, owner_t, E)
        C = F.normalize(C, dim=-1)
        qflat, qown = [], []
        for i, (qid, g) in enumerate(S["questions"]):
            qflat += g; qown += [i] * len(g)
        QE = embed(model, qflat, T, dev, tta)
        Q = F.normalize(torch.zeros(len(S["questions"]), E.shape[1], device=dev).index_add_(0, torch.tensor(qown, device=dev), QE), dim=-1)
        sim = (Q @ C.T).cpu().numpy()
        ans = {}
        for l in open(os.path.join(sim_dir, ep, "answer_key.jsonl"), encoding="utf-8"):
            j = json.loads(l); ans[j["question_id"]] = j
        pos = {p: i for i, p in enumerate(pids)}
        rows = []
        for qi, (qid, g) in enumerate(S["questions"]):
            rank = int(ranks(sim[qi:qi+1], np.array([pos[ans[qid]["answer"]]]))[0])
            cols = {x[2] for x in g}
            rows.append((len(g), "mix" if len(cols) > 1 else ("B" if 0 in cols else "W"), rank))
        r = np.array([x[2] for x in rows])
        res[ep] = {"wtop5": wtop5(r), "top1": float((r == 1).mean()),
                   "byN": {int(n): round(wtop5([x[2] for x in rows if x[0] == n]), 4) for n in sorted({x[0] for x in rows})},
                   "byC": {c: round(wtop5([x[2] for x in rows if x[1] == c]), 4) for c in sorted({x[1] for x in rows})}}
        if save_dir:
            np.savez(os.path.join(save_dir, f"scores_{ep}.npz"), sim=sim.astype(np.float32), pids=np.array(pids),
                     qids=np.array([q for q, _ in S["questions"]]))
    model.train(was_training)
    return res


@torch.no_grad()
def train_probe(model, head, tok, col, tc, hd, y, size=512):
    idx = torch.randperm(len(y), generator=torch.Generator().manual_seed(20261114))[:size].to(y.device)
    was_training = model.training; model.eval()
    e = torch.cat([model(tok[i], col[i], tc[i], hd[i]) for i in idx.split(64)])
    logits = e @ F.normalize(head.W, dim=-1).T
    same = y[idx, None] == y[idx][None, :]; same.fill_diagonal_(False)
    other = y[idx, None] != y[idx][None, :]; sim = e@e.T
    result = {"accuracy_no_margin": float((logits.argmax(1) == y[idx]).float().mean()),
              "same_cosine": float(sim[same].mean()) if same.any() else None,
              "other_cosine": float(sim[other].mean()) if other.any() else None,
              "embedding_std": float(e.std(0, unbiased=False).mean()), "size": len(idx)}
    model.train(was_training)
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sup"); ap.add_argument("--name", required=True)
    ap.add_argument("--L", type=int, default=96); ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=0.2); ap.add_argument("--balance", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=2); ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pooling", choices=("all", "target"), default="all")
    ap.add_argument("--immutable-checkpoints", action="store_true")
    ap.add_argument("--input-manifest")
    ap.add_argument("--canon", action="store_true", help="canonical orientation (no random symmetry, eval TTA=1)")
    ap.add_argument("--resume", action="store_true", help="continue from <run>/state.pt (saved after every epoch)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    out = os.path.join(a.sup, "runs", a.name)
    os.makedirs(out, exist_ok=a.resume)
    if a.input_manifest and not a.resume:
        with open(a.input_manifest, "rb") as source, open(os.path.join(out, "inputs.json"), "xb") as dest:
            dest.write(source.read())
    z = np.load(os.path.join(a.sup, "seq", f"train_L{a.L}.npz"))
    ztok = canon_np(z["tok"], z["col"], z["tcol"]) if a.canon else z["tok"]
    tok = torch.from_numpy(ztok.astype(np.int64)).to(dev)
    col = torch.from_numpy(z["col"].astype(np.int64)).to(dev)
    tcol = torch.from_numpy(z["tcol"].astype(np.int64)).to(dev)
    hd = torch.from_numpy(z["hd"].astype(np.int64)).to(dev)
    y = torch.from_numpy(z["y"].astype(np.int64)).to(dev)
    C = int(y.max()) + 1
    cnt = np.bincount(z["y"], minlength=C)
    w = torch.from_numpy(cnt[z["y"]] ** (-a.balance)).float().to(dev)
    sims = pickle.load(open(os.path.join(a.sup, "seq", f"sims_L{a.L}.pkl"), "rb"))
    if set(sims) != set(EPISODES):
        raise ValueError("only approved development episodes allowed")
    if a.canon:
        for S in sims.values():
            S["cand"] = {p: canon_games(g) for p, g in S["cand"].items()}
            S["questions"] = [(q, canon_games(g)) for q, g in S["questions"]]
    tta = 1 if a.canon else 8
    sim_dir = os.path.join(a.sup, "sims")
    T = sym_tables().to(dev)
    model = Enc(a.L, a.d, a.layers, pooling=a.pooling).to(dev)
    head = Arc(C, 256).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.98), weight_decay=0.05)
    N = len(y)
    spe = N // a.batch
    total = spe * a.epochs if not a.bench else a.bench
    if total < 1:
        raise ValueError("empty training budget")
    warm = max(1, min(500, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
    cfg = vars(a) | {"train_games": N, "classes": C, "steps": total, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    cfg["code"] = code_identity()
    cfg["input_manifest_sha256"] = sha256(a.input_manifest) if a.input_manifest else None
    print(json.dumps(cfg), flush=True)
    log = open(os.path.join(out, "log.jsonl"), "a")
    log.write(json.dumps({"config": cfg}) + "\n")
    step, best, t0, start = 0, -1, time.time(), 1
    sp = os.path.join(out, "state.pt")
    if a.resume and a.immutable_checkpoints:
        sp = resolve_pointer(out, "resume")
    if a.resume and not os.path.isfile(sp):
        raise FileNotFoundError("resume requires an existing state.pt")
    if a.resume and os.path.exists(sp):
        st = torch.load(sp, weights_only=False, map_location=dev)
        validate_resume_config(st["cfg"], cfg)
        model.load_state_dict(st["model"]); head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, best, start = st["step"], st["best"], st["epoch"] + 1
        torch.set_rng_state(st["rng_cpu"].cpu()); torch.cuda.set_rng_state(st["rng_cuda"].cpu())
        if "rng_numpy" in st:
            np.random.set_state(st["rng_numpy"]); random.setstate(st["rng_python"])
        log.write(json.dumps({"resumed_after_epoch": st["epoch"]}) + "\n")
        print(json.dumps({"resumed_after_epoch": st["epoch"]}), flush=True)
    for epoch in range(start, a.epochs + 1):
        torch.cuda.synchronize()
        epoch_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        idx = torch.multinomial(w, spe * a.batch, replacement=True).view(spe, a.batch)
        run_l, run_a, grad_sum, grad_max = 0.0, 0.0, 0.0, 0.0
        for b in range(spe):
            i = idx[b]
            k = torch.zeros(a.batch, dtype=torch.long, device=dev) if a.canon else torch.randint(0, 8, (a.batch,), device=dev)
            tk = torch.gather(T[k], 1, tok[i])
            margin = a.margin * min(1.0, step / 2000)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(tk, col[i], tcol[i], hd[i])
            loss, acc = head(e, y[i], margin)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            grad_sum += gn; grad_max = max(grad_max, gn)
            opt.step(); sched.step(); step += 1
            run_l += loss.item() if b % 50 == 0 else 0; run_a += acc.item() if b % 50 == 0 else 0
            if a.bench and step >= a.bench:
                torch.cuda.synchronize()
                dt = time.time() - t0
                print(json.dumps({"bench_steps": step, "sec": round(dt, 1), "samples_per_s": round(step * a.batch / dt), "epoch_min_est": round(spe * dt / step / 60, 1),
                                  "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "loss": round(loss.item(), 3)}), flush=True)
                r = eval_eps(model, sims, sim_dir, ["v2_e0"], T, dev, tta)
                print(json.dumps({"eval_v2_e0_after_bench": r, "eval_sec": round(time.time() - t0 - dt, 1)}), flush=True)
                return
        n_log = len(range(0, spe, 50))
        torch.cuda.synchronize()
        compute_seconds = time.perf_counter()-epoch_start
        rec = {"epoch": epoch, "step": step, "loss": round(run_l / n_log, 4), "train_acc": round(run_a / n_log, 4),
               "accuracy_scope": "original recipe sampled every 50 steps, no-margin cosine accuracy",
               "train_seconds": compute_seconds, "games_per_second": spe*a.batch/compute_seconds,
               "peak_memory_bytes": torch.cuda.max_memory_allocated(),
               "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 1),
               "gradient_norm_mean": grad_sum/spe, "gradient_norm_max": grad_max,
               "train_probe": train_probe(model, head, tok, col, tcol, hd, y)}
        if epoch % a.eval_every == 0 or epoch == a.epochs:
            final = epoch == a.epochs
            eps = [e for e in sorted(sims) if e.startswith("v2")] + (["v1_e0", "v1_e1", "v1_e2"] if final else ["v1_e0"])
            r = eval_eps(model, sims, sim_dir, eps, T, dev, tta)
            v2 = best_selection(r)
            v1 = float(np.mean([r[e]["wtop5"] for e in r if e.startswith("v1")]))
            rec |= {"v2_mean": round(v2, 4), "v1_mean": round(v1, 4), "eval": r}
            if not a.immutable_checkpoints:
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, os.path.join(out, "ckpt_last.pt"))
            if v2 > best:
                best = v2
                if not a.immutable_checkpoints:
                    torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": epoch}, os.path.join(out, "ckpt_best.pt"))
                rec["selected_best"] = True
        epoch_path = epoch_artifact(out, "ckpt", epoch) if a.immutable_checkpoints else os.path.join(out, f"ckpt_epoch{epoch:02d}.pt")
        payload = {"model": model.state_dict(), "cfg": cfg, "epoch": epoch}
        if a.immutable_checkpoints:
            save_exclusive(epoch_path, payload)
        else:
            torch.save(payload, epoch_path)
        if a.immutable_checkpoints and "eval" in rec:
            checkpoint_pointer(out, "last", epoch_path)
            if rec.get("selected_best"):
                checkpoint_pointer(out, "best", epoch_path)
        rec["checkpoint_sha256"] = sha256(epoch_path)
        rec["checkpoint"] = epoch_path
        log.write(json.dumps(rec) + "\n"); log.flush()
        state = {"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "best": best, "epoch": epoch, "cfg": cfg,
                    "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state(),
                    "rng_numpy": np.random.get_state(), "rng_python": random.getstate()}
        if a.immutable_checkpoints:
            state_path = epoch_artifact(out, "state", epoch)
            save_exclusive(state_path, state)
            checkpoint_pointer(out, "resume", state_path)
        else:
            torch.save(state, sp + ".tmp")
            os.replace(sp + ".tmp", sp)
        print(json.dumps({k: v for k, v in rec.items() if k != "eval"}), flush=True)


if __name__ == "__main__":
    main()
