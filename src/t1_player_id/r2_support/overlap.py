"""Train <-> R1 test-set game overlap (exact move-sequence match, root props ignored).

Usage: python -I overlap.py <repo_root> <out_dir>
Writes: train_index.pkl (hash -> list of (pid, color, rank, file, row, nmoves)), test_rows.pkl, overlap_summary.json
"""
import csv, hashlib, json, os, pickle, re, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

csv.field_size_limit(10**9)
MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def mhash(sgf):
    mv = MOVE.findall(sgf)
    s = "".join(c + (p or "--") for c, p in mv)
    return hashlib.sha1(s.encode()).digest()[:12], len(mv)


def hd_of(sgf):
    m = re.search(r"HD\[(\d+)\]", sgf[:200])
    return int(m.group(1)) if m else None


def index_train(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            h, n = mhash(r["sgf_content"])
            out.append((h, r["player_id"], r["color"], r["rank"], os.path.basename(path), i, n))
    return out


def main(root, out):
    os.makedirs(out, exist_ok=True)
    tdir = os.path.join(root, "training")
    files = sorted(os.path.join(tdir, f) for f in os.listdir(tdir) if f.endswith(".csv"))
    with Pool(5) as p:
        parts = p.map(index_train, files)
    idx = defaultdict(list)
    for part in parts:
        for h, pid, col, rank, fn, i, n in part:
            idx[h].append((pid, col, rank, fn, i, n))
    print("train games", sum(len(p) for p in parts), "distinct hashes", len(idx), flush=True)

    tests = os.path.join(root, "data/raw/player_identification_v2_tests_20261108/tests")
    rows = []  # (pool, kind, qid_or_pid, slot, color, hash, nmoves, hd)
    for pool, cand, test in [("pub", "player_identification_candidates_public.csv", "player_identification_test_public.csv"),
                             ("priv", "player_identification_candidates_private.csv", "player_identification_test_private.csv"),
                             ("pub2", "player_identification_candidates2_public.csv", "player_identification_test2_public.csv"),
                             ("priv2", "player_identification_candidates2_private.csv", "player_identification_test2_private.csv")]:
        with open(os.path.join(tests, cand), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                h, n = mhash(r["sgf_content"])
                rows.append((pool, "cand", r["player_id"], r["game_id"], r["color"], h, n, hd_of(r["sgf_content"])))
        with open(os.path.join(tests, test), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = int(r["num_games"])
                for j in range(1, k + 1):
                    s = r[f"sgf_{j}"]
                    h, n = mhash(s)
                    rows.append((pool, "query", r["question_id"], j, r[f"color_{j}"], h, n, hd_of(s)))
    pickle.dump(rows, open(os.path.join(out, "test_rows.pkl"), "wb"))
    pickle.dump(dict(idx), open(os.path.join(out, "train_index.pkl"), "wb"))

    summ = {}
    for pool in ["pub", "priv", "pub2", "priv2"]:
        for kind in ["cand", "query"]:
            sel = [r for r in rows if r[0] == pool and r[1] == kind]
            hit = [r for r in sel if r[5] in idx]
            same_col = sum(1 for r in hit if any(t[1] == r[4] for t in idx[r[5]]))
            summ[f"{pool}/{kind}"] = {"games": len(sel), "in_train": len(hit), "frac": round(len(hit) / max(1, len(sel)), 4),
                                      "in_train_same_color_row": same_col,
                                      "in_train_long(>=30 moves)": sum(1 for r in hit if r[6] >= 30)}
    # within-test duplicates across pools
    c = Counter(r[5] for r in rows)
    summ["test_internal_dup_hashes"] = sum(1 for v in c.values() if v > 1)
    json.dump(summ, open(os.path.join(out, "overlap_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
