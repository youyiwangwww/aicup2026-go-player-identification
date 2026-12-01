"""Tokenise games for the R1 sequence encoder (exploratory, R2-side support; not an R1 registry run).

Training set: R1 split partition `train` only, HD<=1 games, both colours (label = player index).
Dev sims: every candidate / query game of sims/v1_e*, sims/v2_e* (labels stay in answer_key.jsonl).
Token per ply: coordinate index y*19+x (pass=361, pad=362) and mover colour (0=B, 1=W, 2=pad); first L plies.

Usage: python -I prep_seq.py <repo_root> <support_dir> [L=96]
Writes <support_dir>/seq/train_L{L}.npz and <support_dir>/seq/sims_L{L}.pkl
"""
import csv, os, pickle, re, sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

csv.field_size_limit(10**9)
MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
PASS, PAD = 361, 362


def encode(sgf, L):
    tok = np.full(L, PAD, np.int16)
    col = np.full(L, 2, np.int8)
    for i, (c, p) in enumerate(MOVE.findall(sgf)[:L]):
        tok[i] = (ord(p[1]) - 97) * 19 + (ord(p[0]) - 97) if len(p) == 2 else PASS
        col[i] = 0 if c == "B" else 1
    return tok, col


def hd_of(sgf):
    m = re.search(r"HD\[(\d+)\]", sgf[:200])
    return int(m.group(1)) if m else 0


def work(args):
    path, rows, L = args
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            if i in rows:
                out[i] = encode(r["sgf_content"], L)
    return os.path.basename(path), out


def main(root, sup, L=96):
    L = int(L)
    table = pickle.load(open(os.path.join(sup, "results", "game_table.pkl"), "rb"))
    sel = [t for t in table if t[4] == "train" and 0 <= t[6] <= 1]
    players = sorted({t[2] for t in sel})
    pidx = {p: i for i, p in enumerate(players)}
    by_file = defaultdict(set)
    for t in sel:
        by_file[t[0]].add(t[1])
    with Pool(5) as pool:
        res = dict(pool.map(work, [(os.path.join(root, "training", fn), rows, L) for fn, rows in sorted(by_file.items())]))
    N = len(sel)
    tok = np.empty((N, L), np.int16); col = np.empty((N, L), np.int8)
    tcol = np.empty(N, np.int8); hd = np.empty(N, np.int8); y = np.empty(N, np.int32)
    for k, (fn, row, pid, rk, prt, c, h, n) in enumerate(sel):
        tok[k], col[k] = res[fn][row]
        tcol[k] = 0 if c == "B" else 1
        hd[k] = h
        y[k] = pidx[pid]
    os.makedirs(os.path.join(sup, "seq"), exist_ok=True)
    np.savez(os.path.join(sup, "seq", f"train_L{L}.npz"), tok=tok, col=col, tcol=tcol, hd=hd, y=y, players=np.array(players))
    print("train games", N, "players", len(players), flush=True)

    sims = {}
    sd = os.path.join(sup, "sims")
    for ep in sorted(os.listdir(sd)):
        d = os.path.join(sd, ep)
        if not os.path.isdir(d):
            continue
        cand = defaultdict(list)
        with open(os.path.join(d, "candidates.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t, c = encode(r["sgf_content"], L)
                cand[r["player_id"]].append((t, c, 0 if r["color"] == "B" else 1, min(hd_of(r["sgf_content"]), 1)))
        qs = []
        with open(os.path.join(d, "questions.csv"), newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                n = int(r["num_games"])
                g = []
                for k in range(1, n + 1):
                    t, c = encode(r[f"sgf_{k}"], L)
                    g.append((t, c, 0 if r[f"color_{k}"] == "B" else 1, min(hd_of(r[f"sgf_{k}"]), 1)))
                qs.append((r["question_id"], g))
        sims[ep] = {"cand": dict(cand), "questions": qs}
        print(ep, len(cand), len(qs), flush=True)
    pickle.dump(sims, open(os.path.join(sup, "seq", f"sims_L{L}.pkl"), "wb"))


if __name__ == "__main__":
    main(*sys.argv[1:])
