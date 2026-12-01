"""Frozen simulation recipe -> official 1600 rows, re-read validation, no upload."""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import torch
from . import train_seq as TS
from .prep_seq import encode, hd_of
from .fingerprint import matrix
from .backend import embedding_scores, density, fuse
from .contracts import HEADER, stable_order, sha256, verify_hash, validate_submission, write_json

POOLS = {
    "pub": ("player_identification_test_public.csv", "player_identification_candidates_public.csv", "v1"),
    "priv": ("player_identification_test_private.csv", "player_identification_candidates_private.csv", "v1"),
    "pub2": ("player_identification_test2_public.csv", "player_identification_candidates2_public.csv", "v2"),
    "priv2": ("player_identification_test2_private.csv", "player_identification_candidates2_private.csv", "v2"),
}

def official_universe(test_dir):
    universe = {}
    for qf, cf, _ in POOLS.values():
        with (Path(test_dir)/cf).open(newline="", encoding="utf-8-sig") as f:
            pool = {r["player_id"] for r in csv.DictReader(f)}
        with (Path(test_dir)/qf).open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                q = r["question_id"]
                if q in universe:
                    raise ValueError("duplicate official question")
                universe[q] = pool
    return universe

def predict(test_dir, checkpoint, fusion, out, device="cuda", batch=128):
    csv.field_size_limit(10**9)
    test_dir, out = Path(test_dir), Path(out)
    fusion_hash = sha256(fusion)
    frozen = json.loads(Path(fusion).read_text())
    verify_hash(checkpoint, frozen["checkpoint_sha256"])
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    if frozen.get("pooling", cfg.get("pooling", "all")) != cfg.get("pooling", "all"):
        raise ValueError("frozen recipe/checkpoint pooling mismatch")
    if ck.get("epoch") != frozen["epoch"]:
        raise ValueError("checkpoint epoch mismatch")
    recipe = frozen["recipe"]; options = recipe["options"]
    if frozen["conservative"] and options.get("density", 0):
        raise ValueError("conservative recipe cannot use query density")
    stats = None
    if frozen.get("train_stats"):
        verify_hash(frozen["train_stats"], frozen["train_stats_sha256"])
        stats = dict(np.load(frozen["train_stats"], allow_pickle=False))
    universe = official_universe(test_dir)
    if len(universe) != 1600:
        raise ValueError("official question count must be exactly 1600")
    model = TS.encoder_from_cfg(cfg, device)
    model.load_state_dict(ck["model"]); model.eval(); T = TS.sym_tables().to(device)
    out.mkdir(parents=True, exist_ok=False)
    all_rows, files, score_hashes = [], {}, {}
    def game(sgf, color):
        t, c = encode(sgf, cfg["L"])
        if color not in ("B", "W"):
            raise ValueError("invalid official color")
        return t, c, int(color == "W"), min(hd_of(sgf), 1)
    def embed(games):
        if cfg.get("canon"):
            games = TS.canon_games(games)
        with torch.no_grad():
            return TS.embed(model, games, T, device, 1 if cfg.get("canon") else 8, bs=batch).cpu().numpy()
    for pool, (qf, cf, kind) in POOLS.items():
        files[qf], files[cf] = sha256(test_dir/qf), sha256(test_dir/cf)
        with tempfile.TemporaryDirectory(dir=out) as temporary:
            td = Path(temporary)
            shutil.copyfile(test_dir/qf, td/"questions.csv"); shutil.copyfile(test_dir/cf, td/"candidates.csv")
            pids, qids, fp = matrix(td, kind, frozen["conservative"])
        cand = {p: [] for p in pids}
        with (test_dir/cf).open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                cand[r["player_id"]].append(game(r["sgf_content"], r["color"]))
        ce_games, co, qe_games, qo, ns, colors = [], [], [], [], [], []
        for i, p in enumerate(pids):
            ce_games.extend(cand[p]); co.extend([i]*len(cand[p]))
        with (test_dir/qf).open(newline="", encoding="utf-8-sig") as f:
            qrows = list(csv.DictReader(f))
        if qids != [r["question_id"] for r in qrows]:
            raise ValueError("query ordering mismatch")
        for i, r in enumerate(qrows):
            n = int(r["num_games"]); ns.append(n)
            cols = [r[f"color_{j}"] for j in range(1, n+1)]
            colors.append("mix" if len(set(cols)) > 1 else cols[0])
            qe_games.extend([game(r[f"sgf_{j}"], r[f"color_{j}"]) for j in range(1, n+1)])
            qo.extend([i]*n)
        cache = {"pids": pids, "qids": qids, "candidate_embeddings": embed(ce_games), "query_embeddings": embed(qe_games),
                 "candidate_owner": np.array(co), "query_owner": np.array(qo),
                 "candidate_color": np.array([g[2] for g in ce_games]), "query_color": np.array([g[2] for g in qe_games])}
        nn = embedding_scores(cache, options, stats)
        score = fuse(density(fp, options.get("density", 0)), nn, ns, colors, recipe["rules"][kind])
        top = stable_order(score)[:, :5]
        for i, q in enumerate(qids):
            all_rows.append([q]+[pids[j] for j in top[i]])
        score_path = out/f"scores_{pool}.npz"
        np.savez(score_path, scores=score, qids=qids, pids=pids)
        score_hashes[pool] = sha256(score_path)
    output = out/"submission_player.csv"
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n"); writer.writerow(HEADER); writer.writerows(all_rows)
    validation = validate_submission(output, universe)
    verify_hash(checkpoint, frozen["checkpoint_sha256"])
    verify_hash(fusion, fusion_hash)
    for filename, expected in files.items():
        verify_hash(test_dir/filename, expected)
    write_json(out/"manifest.json", {"epoch": ck.get("epoch"), "step": ck.get("step"),
               "pooling": cfg.get("pooling", "all"),
               "checkpoint_sha256": sha256(checkpoint), "fusion_sha256": fusion_hash,
               "simulation_scores_sha256": frozen["scores_sha256"], "official_scores_sha256": score_hashes,
               "inputs_sha256": files, "output_sha256": sha256(output), "validation": validation,
               "conservative": frozen["conservative"], "upload": "NOT_PERFORMED"})
    return validation

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("test-dir", "checkpoint", "fusion", "out"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--device", default="cuda"); p.add_argument("--batch", type=int, default=128)
    a = p.parse_args(); print(predict(a.test_dir, a.checkpoint, a.fusion, a.out, a.device, a.batch))
