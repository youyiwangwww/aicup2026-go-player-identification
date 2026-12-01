"""Frozen r2 official inference plus an optional HumanSL signal; never uploads."""
import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r2_support"))
import fusion as U
import prep_seq as P
import train_seq as TS

from . import backend, contracts, official_predict
from .humansl_eval import hsl_scores

POOLS = official_predict.POOLS
csv.field_size_limit(10**9)


def enumerate_pool(test_dir, pool, L):
    qf, cf, _ = POOLS[pool]
    def read(name):
        with (Path(test_dir)/name).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    candidates, questions = read(cf), read(qf)
    cand = {}
    def game(sgf, color):
        if color not in ("B", "W"):
            raise ValueError("invalid official color")
        t, c = P.encode(sgf, L)
        return t, c, int(color == "W"), min(P.hd_of(sgf), 1)
    for r in candidates:
        cand.setdefault(r["player_id"], []).append(game(r["sgf_content"], r["color"]))
    pids = sorted(cand)
    flat, owner, qflat, qown = [], [], [], []
    for i, p in enumerate(pids):
        flat += cand[p]; owner += [i]*len(cand[p])
    for i, r in enumerate(questions):
        if int(r["num_games"]) < 1:
            raise ValueError("num_games must be positive")
        for k in range(1, int(r["num_games"])+1):
            qflat.append(game(r[f"sgf_{k}"], r[f"color_{k}"])); qown.append(i)
    arrays = dict(pids=np.array(pids), qids=np.array([r["question_id"] for r in questions]),
                  candidate_owner=np.array(owner), query_owner=np.array(qown),
                  candidate_color=np.array([g[2] for g in flat]), query_color=np.array([g[2] for g in qflat]))
    return arrays, flat, qflat, np.array([int(r["num_games"]) for r in questions])


def base_scores(pool, test_dir, model, cfg, T, fusion, device="cuda"):
    qf, cf, kind = POOLS[pool]
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copyfile(Path(test_dir)/cf, Path(tmp)/"candidates.csv")
        shutil.copyfile(Path(test_dir)/qf, Path(tmp)/"questions.csv")
        pids, qids, FP = U.fp_matrix(tmp, U.fp_kw("fp2", kind))
    arrays, flat, qflat, Ns = enumerate_pool(test_dir, pool, cfg["L"])
    if list(arrays["pids"]) != pids or list(arrays["qids"]) != qids:
        raise ValueError("fingerprint enumeration mismatch")
    canon = bool(cfg.get("canon")); tta = 1 if canon else 8
    E = TS.embed(model, TS.canon_games(flat) if canon else flat, T, device, tta)
    C = Fn.normalize(torch.zeros(len(pids), E.shape[1], device=device).index_add_(
        0, torch.tensor(arrays["candidate_owner"], device=device), E), dim=-1)
    QE = TS.embed(model, TS.canon_games(qflat) if canon else qflat, T, device, tta)
    Q = Fn.normalize(torch.zeros(len(qids), E.shape[1], device=device).index_add_(
        0, torch.tensor(arrays["query_owner"], device=device), QE), dim=-1)
    NN = (Q @ C.T).cpu().numpy()
    f = fusion[kind]
    variant = max(("plain", "csls"), key=lambda v: f[v]["fused"]["sel_mean"])
    alpha = {int(k): v for k, v in f[variant]["alpha_by_N"].items()}
    tf = U.csls if variant == "csls" else (lambda S: S)
    a = np.array([alpha[int(n)] for n in Ns])[:, None]
    S = (1-a)*U.z(tf(FP)) + a*U.z(tf(NN))
    return pids, qids, S, {"variant": variant, "alpha_by_N": alpha}


class Projection:
    def __init__(self, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(obj, dict) or obj.get("type") != "linear_l2":
            raise ValueError("invalid projection format")
        w, b = obj.get("weight"), obj.get("bias")
        ni, no = obj.get("in_dim"), obj.get("out_dim")
        if (type(ni) is not int or type(no) is not int or min(ni, no) < 1
                or not isinstance(w, torch.Tensor) or w.shape != (no, ni)
                or not w.is_floating_point() or not torch.isfinite(w).all()
                or "bias" not in obj or (b is not None and (
                    not isinstance(b, torch.Tensor) or b.shape != (no,)
                    or not b.is_floating_point() or not torch.isfinite(b).all()))):
            raise ValueError("invalid projection dimensions/weights/bias")
        self.weight = w.float().numpy(); self.bias = None if b is None else b.float().numpy()

    def apply(self, x):
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != self.weight.shape[1] or not np.isfinite(x).all():
            raise ValueError("projection input mismatch")
        y = x @ self.weight.T
        return y if self.bias is None else y + self.bias


def load_hsl(path, expected, projection=None):
    with np.load(path, allow_pickle=False) as z:
        h = dict(z)
    for key, value in expected.items():
        if key not in h or not np.array_equal(h[key], value):
            raise ValueError(f"HSL alignment mismatch: {key}")
    if projection is not None:
        for prefix in ("candidate", "query"):
            h[prefix+"_residual"] = projection.apply(h[prefix+"_residual"])
    score, counts = hsl_scores(h)
    for prefix in ("candidate", "query"):
        valid = h[prefix+"_valid"]
        counts[prefix+"_valid_games"] = int(valid.sum())
        counts[prefix+"_invalid_games"] = int((~valid).sum())
    counts["valid_queries"] = len(expected["qids"])-counts["invalid_queries"]
    counts["valid_candidates"] = len(expected["pids"])-counts["invalid_candidates"]
    return score, counts


def predict(test_dir, checkpoint, checkpoint_sha256, fusion, fusion_sha256, out,
            beta_v1, beta_v2, hsl_dir=None, hsl_manifest_sha256=None,
            projection=None, projection_sha256=None, device="cuda"):
    out, test_dir = Path(out), Path(test_dir)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if not np.isfinite([beta_v1, beta_v2]).all():
        raise ValueError("finite betas required")
    if (beta_v1 != 0 or beta_v2 != 0) and hsl_dir is None:
        raise ValueError("nonzero beta requires --hsl-dir")
    inputs = {str(checkpoint): checkpoint_sha256, str(fusion): fusion_sha256}
    for path, expected in ((hsl_dir, hsl_manifest_sha256), (projection, projection_sha256)):
        if (path is None) != (expected is None):
            raise ValueError("optional artifact and SHA must be supplied together")
    if hsl_dir is not None:
        inputs[str(Path(hsl_dir)/"manifest.json")] = hsl_manifest_sha256
    if projection is not None:
        inputs[str(projection)] = projection_sha256
    for path, expected in inputs.items():
        contracts.verify_hash(path, expected)
    if hsl_dir is not None:
        json.loads((Path(hsl_dir)/"manifest.json").read_text(encoding="utf-8"))
    proj = Projection(projection) if projection is not None else None
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    model = TS.Enc(cfg["L"], cfg["d"], cfg["layers"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    T = TS.sym_tables().to(device)
    frozen = json.loads(Path(fusion).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    rows, pools, score_hashes = [], {}, {}
    for pool, (qf, cf, kind) in POOLS.items():
        for name in (qf, cf):
            inputs[str(test_dir/name)] = contracts.sha256(test_dir/name)
        pids, qids, S, rule = base_scores(pool, test_dir, model, cfg, T, frozen, device)
        beta = beta_v1 if kind == "v1" else beta_v2
        hsl, counts = np.empty((0, 0), dtype=np.float32), None
        if beta != 0:
            path = Path(hsl_dir)/f"hsl_{pool}.npz"
            inputs[str(path)] = contracts.sha256(path)
            expected, _, _, _ = enumerate_pool(test_dir, pool, cfg["L"])
            hsl, counts = load_hsl(path, expected, proj)
            S = S + beta*backend.z(hsl)
        contracts.finite_scores(S)
        top = np.argsort(-S, 1, kind="stable")[:, :5]
        rows.extend([q]+[pids[j] for j in top[i]] for i, q in enumerate(qids))
        pools[pool] = dict(rule=rule, beta=beta, hsl_used=beta != 0, hsl_counts=counts,
                           questions=len(qids), candidates=len(pids),
                           margin_top1_top2_median=float(np.median(np.sort(S, 1)[:, -1]-np.sort(S, 1)[:, -2])))
        path = out/f"scores_{pool}.npz"
        np.savez(path, S=S, pids=pids, qids=qids, hsl=hsl)
        score_hashes[path.name] = contracts.sha256(path)
    path = out/"submission_player.csv"
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(contracts.HEADER); w.writerows(rows)
    validation = contracts.validate_submission(path, official_predict.official_universe(test_dir))
    for name, expected in inputs.items():
        contracts.verify_hash(name, expected)
    manifest = dict(inputs_sha256=inputs, pools=pools, validation=validation,
                    output_sha256=contracts.sha256(path), scores_sha256=score_hashes, upload="NOT_PERFORMED")
    contracts.write_json(out/"manifest.json", manifest)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("test-dir", "checkpoint", "checkpoint-sha256", "fusion", "fusion-sha256", "out"):
        p.add_argument("--"+name, required=True)
    for name in ("beta-v1", "beta-v2"):
        p.add_argument("--"+name, required=True, type=float)
    for name in ("hsl-dir", "hsl-manifest-sha256", "projection", "projection-sha256"):
        p.add_argument("--"+name)
    p.add_argument("--device", default="cuda")
    return predict(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
