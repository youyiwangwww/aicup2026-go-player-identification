"""R1 local simulation episodes in the OFFICIAL test format (V1 = original, V2 = new few-shot mixed-color).

Player pool = R1 split partitions never used to TRAIN any R1 model (default dev = pilot + validation).
Only games with HD<=1 (the official test has only HD 0/1); every game >= 100 moves already.

V2 episode: 600 candidates x 10 random games (B/W as drawn), 400 questions N in {1,2,3,5} x 100,
            400 distinct target players (>= 15 HD<=1 games) + 200 distractors (>= 10 games), query games
            drawn at random from the target's games not used as references.
V1 episode: 400 candidates x 100 black games, 400 questions N in {5,10,15,20} x 100, all black,
            every candidate is a target (>= 100 + N black HD<=1 games).

Usage: python -I gen_sim.py <repo_root> <analysis_out_dir> <sim_out_dir> [--partitions pilot,validation]
         [--v2-episodes 5] [--v1-episodes 3] [--seed 20261113]
Writes per episode: questions.csv, candidates.csv, answer_key.jsonl (private), manifest.json.
"""
import argparse, csv, hashlib, json, os, pickle, random
from collections import Counter, defaultdict

csv.field_size_limit(10**9)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_sgf(root, keys, training_dir=None):
    need = defaultdict(set)
    for fn, row in keys:
        need[fn].add(row)
    out = {}
    for fn, rows in need.items():
        with open(os.path.join(training_dir or os.path.join(root, "training_v1.1"), fn), newline="", encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f), start=1):
                if i in rows:
                    out[fn, i] = r["sgf_content"]
    return out


def write_episode(d, prefix, questions, cands, sgf, meta):
    os.makedirs(d, exist_ok=False)
    qcols = ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)]
    with open(os.path.join(d, "questions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(qcols)
        for q in questions:
            g = q["games"]
            w.writerow([q["qid"], len(g)] + [sgf[k] for k, _ in g] + [""] * (20 - len(g)) + [c for _, c in g] + [""] * (20 - len(g)))
    gid = 0
    with open(os.path.join(d, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "player_id", "sgf_content", "color"])
        for c in cands:
            for k, col in c["games"]:
                gid += 1
                w.writerow([f"{prefix}_g_{gid:07d}", c["pid"], sgf[k], col])
    with open(os.path.join(d, "answer_key.jsonl"), "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps({"question_id": q["qid"], "answer": q["answer"], "num_games": len(q["games"]),
                                "colors": [c for _, c in q["games"]], "rank": q["rank"],
                                "games": [{"source": k[0], "row": k[1]} for k, _ in q["games"]]}) + "\n")
    with open(os.path.join(d, "candidate_sources.jsonl"), "w", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps({"player_id": c["pid"], "orig_player": c["orig"], "partition": c["part"],
                                "games": [{"source": k[0], "row": k[1], "color": col} for k, col in c["games"]]}) + "\n")
    meta["files"] = {fn: sha(os.path.join(d, fn)) for fn in ("questions.csv", "candidates.csv", "answer_key.jsonl")}
    json.dump(meta, open(os.path.join(d, "manifest.json"), "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("ana"); ap.add_argument("out")
    ap.add_argument("--partitions", default="pilot,validation")
    ap.add_argument("--v2-episodes", type=int, default=5)
    ap.add_argument("--v1-episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--training-dir")
    a = ap.parse_args()
    parts = set(a.partitions.split(","))
    if not parts or not parts <= {"pilot", "validation"}:
        raise ValueError("only pilot/validation allowed; train and holdout forbidden")
    table = pickle.load(open(os.path.join(a.ana, "game_table.pkl"), "rb"))
    split_manifest = json.load(open(os.path.join(a.root, "data/splits/r1/split_manifest.json")))
    games = defaultdict(list)  # pid -> [((fn,row), color)]
    rank, part = {}, {}
    for fn, row, pid, rk, prt, col, hd, n in table:
        if prt in parts and 0 <= hd <= 1:
            games[pid].append(((fn, row), col))
            rank[pid], part[pid] = rk, prt
    for pid in games:
        games[pid].sort()
    os.makedirs(a.out, exist_ok=False)
    plan = []
    # ---------------- V2 ----------------
    for e in range(a.v2_episodes):
        rng = random.Random(f"{a.seed}-v2-{e}")
        prefix = f"simv2e{e}"
        tgt_ok = sorted(p for p, g in games.items() if len(g) >= 15)
        targets = rng.sample(tgt_ok, 400)
        rest = sorted(p for p, g in games.items() if len(g) >= 10 and p not in set(targets))
        distract = rng.sample(rest, 200)
        ns = [1] * 100 + [2] * 100 + [3] * 100 + [5] * 100
        rng.shuffle(ns)
        members = targets + distract
        rng.shuffle(members)
        pid_of = {p: f"{prefix}_p_{i + 1:04d}" for i, p in enumerate(members)}
        cands, questions = [], []
        refs = {}
        for p in members:
            g = games[p][:]
            rng.shuffle(g)
            refs[p] = g
            cands.append({"pid": pid_of[p], "orig": p, "part": part[p], "games": g[:10]})
        qlist = []
        for p, n in zip(targets, ns):
            qlist.append({"answer": pid_of[p], "rank": rank[p], "games": refs[p][10:10 + n], "orig": p})
        rng.shuffle(qlist)
        for i, q in enumerate(qlist):
            q["qid"] = f"{prefix}_q_{i + 1:04d}"
        plan.append(("V2", e, prefix, qlist, cands))
    # ---------------- V1 ----------------
    blk = {p: [x for x in g if x[1] == "B"] for p, g in games.items()}
    for e in range(a.v1_episodes):
        rng = random.Random(f"{a.seed}-v1-{e}")
        prefix = f"simv1e{e}"
        ok = sorted(p for p, g in blk.items() if len(g) >= 120)
        members = rng.sample(ok, 400)
        ns = [5] * 100 + [10] * 100 + [15] * 100 + [20] * 100
        rng.shuffle(ns)
        pid_of = {p: f"{prefix}_p_{i + 1:04d}" for i, p in enumerate(members)}
        cands, qlist = [], []
        for p, n in zip(members, ns):
            g = blk[p][:]
            rng.shuffle(g)
            cands.append({"pid": pid_of[p], "orig": p, "part": part[p], "games": g[:100]})
            qlist.append({"answer": pid_of[p], "rank": rank[p], "games": g[100:100 + n], "orig": p})
        cands.sort(key=lambda c: c["pid"])
        rng.shuffle(qlist)
        for i, q in enumerate(qlist):
            q["qid"] = f"{prefix}_q_{i + 1:04d}"
        plan.append(("V1", e, prefix, qlist, cands))
    keys = {k for _, _, _, ql, cs in plan for x in ql + cs for k, _ in x["games"]}
    sgf = load_sgf(a.root, keys, a.training_dir)
    for kind, e, prefix, qlist, cands in plan:
        used = [k for x in qlist + cands for k, _ in x["games"]]
        assert len(used) == len(set(used)), "game reused inside an episode"
        meta = {"kind": kind, "episode": e, "seed": f"{a.seed}-{kind.lower()}-{e}", "partitions": sorted(parts),
                "split_hash": split_manifest["split_hash"], "data_hash_v1.0": split_manifest["data_hash"],
                "sgf_text_source": "training_v1.1 (root has HD[n]; moves identical to v1.0)",
                "filter": "HD<=1 games only (official test has HD 0/1 only)",
                "pool_size": len(cands), "questions": len(qlist),
                "N": dict(sorted(Counter(len(q["games"]) for q in qlist).items())),
                "query_colors": dict(Counter(c for q in qlist for _, c in q["games"])),
                "candidate_colors": dict(Counter(c for x in cands for _, c in x["games"])),
                "mixed_color_questions": sum(1 for q in qlist if len({c for _, c in q["games"]}) > 1),
                "target_partitions": dict(Counter(part[q["orig"]] for q in qlist)),
                "distractors": len(cands) - len({q["answer"] for q in qlist}),
                "checks": {"query_candidate_game_overlap": 0, "answer_in_pool": all(q["answer"] in {c["pid"] for c in cands} for q in qlist)}}
        write_episode(os.path.join(a.out, f"{kind.lower()}_e{e}"), prefix, qlist, cands, sgf, meta)
        print(kind, e, {k: meta[k] for k in ("pool_size", "questions", "N", "query_colors", "mixed_color_questions", "target_partitions", "distractors")}, flush=True)


if __name__ == "__main__":
    main()
