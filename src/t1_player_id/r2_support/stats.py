"""R1 data analysis: per-game table + train/test distribution comparison + V1/V2 simulation eligibility.

Usage: python -I stats.py <repo_root> <out_dir>
"""
import csv, json, os, pickle, re, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

csv.field_size_limit(10**9)
MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HDR = re.compile(r"HD\[(\d+)\]")


def scan(path):
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            s = r["sgf_content"]
            m = HDR.search(s[:200])
            out.append((os.path.basename(path), i, int(m.group(1)) if m else -1, len(MOVE.findall(s))))
    return out


def q(a, ps=(0, .05, .25, .5, .75, .95, 1)):
    a = np.asarray(a)
    return [round(float(x), 1) for x in np.quantile(a, ps)] if len(a) else None


def main(root, out):
    asg = {}
    with open(os.path.join(root, "data/splits/r1/assignments.csv"), newline="") as f:
        for r in csv.DictReader(f):
            asg[r["source"], int(r["row"])] = (r["player_id"], r["rank"], r["partition"])
    tdir = os.path.join(root, "training_v1.1")
    files = sorted(os.path.join(tdir, f) for f in os.listdir(tdir) if f.endswith(".csv"))
    with Pool(5) as p:
        parts = p.map(scan, files)
    # color from v1.0 index built in overlap step (same rows)
    idx = pickle.load(open(os.path.join(out, "train_index.pkl"), "rb"))
    color = {}
    for v in idx.values():
        for pid, col, rank, fn, i0, n in v:
            color[fn, i0 + 1] = col
    table = []
    for part in parts:
        for fn, row, hd, n in part:
            pid, rank, prt = asg[fn, row]
            table.append((fn, row, pid, rank, prt, color[fn, row], hd, n))
    pickle.dump(table, open(os.path.join(out, "game_table.pkl"), "wb"))

    rep = {}
    # ---- training by partition
    for prt in ["train", "pilot", "validation", "holdout"]:
        sel = [t for t in table if t[4] == prt]
        hd = Counter(min(t[6], 2) for t in sel)
        per = defaultdict(lambda: [0, 0, 0, 0])  # B all, W all, B hd<=1, W hd<=1
        for t in sel:
            k = 0 if t[5] == "B" else 1
            per[t[2]][k] += 1
            if t[6] <= 1:
                per[t[2]][k + 2] += 1
        tot01 = np.array([v[2] + v[3] for v in per.values()])
        b01 = np.array([v[2] for v in per.values()])
        rep[f"train:{prt}"] = {
            "players": len(per), "games": len(sel),
            "color": dict(Counter(t[5] for t in sel)),
            "HD(0/1/>=2)": [hd[0], hd[1], hd[2]],
            "moves_q": q([t[7] for t in sel]),
            "games_per_player_q(HD<=1)": q(tot01),
            "black_games_per_player_q(HD<=1)": q(b01),
            "eligible_V2(>=15 HD<=1 games, both colors)": int(sum(1 for v in per.values() if v[2] + v[3] >= 15 and v[2] >= 1 and v[3] >= 1)),
            "eligible_V2_strict(>=20 HD<=1 games)": int((tot01 >= 20).sum()),
            "eligible_V1(>=120 black HD<=1 games)": int((b01 >= 120).sum()),
            "eligible_V1_loose(>=105 black HD<=1)": int((b01 >= 105).sum()),
            "rank_of_players": dict(Counter(next(t[3] for t in sel if t[2] == p) for p in list(per)[:0])) or None,
        }
    # rank distribution of players per partition (players, not games)
    prank = {}
    for t in table:
        prank[t[2]] = (t[3], t[4])
    for prt in ["train", "pilot", "validation", "holdout"]:
        rep[f"train:{prt}"]["players_by_rank"] = dict(sorted(Counter(r for r, p in prank.values() if p == prt).items()))
    # ---- test
    rows = pickle.load(open(os.path.join(out, "test_rows.pkl"), "rb"))
    for pool in ["pub", "priv", "pub2", "priv2"]:
        for kind in ["cand", "query"]:
            sel = [r for r in rows if r[0] == pool and r[1] == kind]
            d = {"games": len(sel), "color": dict(Counter(r[4] for r in sel)),
                 "HD": dict(Counter(r[7] for r in sel)), "moves_q": q([r[6] for r in sel])}
            if kind == "cand":
                per = defaultdict(Counter)
                for r in sel:
                    per[r[2]][r[4]] += 1
                d["players"] = len(per)
                d["games_per_player"] = dict(Counter(sum(c.values()) for c in per.values()))
                d["single_color_players"] = sum(1 for c in per.values() if len(c) == 1)
                d["black_share_per_player_q"] = q([c["B"] / sum(c.values()) for c in per.values()], (0, .1, .5, .9, 1))
            else:
                qs = defaultdict(list)
                for r in sel:
                    qs[r[2]].append(r[4])
                d["questions"] = len(qs)
                d["N"] = dict(sorted(Counter(len(v) for v in qs.values()).items()))
                d["mixed_color_questions_by_N"] = {n: sum(1 for v in qs.values() if len(v) == n and len(set(v)) > 1) for n in sorted({len(v) for v in qs.values()})}
            rep[f"test:{pool}/{kind}"] = d
    # training HD<=1 moves for comparison, by color
    rep["train_all_HD<=1:moves_q"] = q([t[7] for t in table if t[6] <= 1])
    rep["train_all:min_moves"] = int(min(t[7] for t in table))
    json.dump(rep, open(os.path.join(out, "stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
