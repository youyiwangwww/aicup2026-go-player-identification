"""Opening-fingerprint TF-IDF retrieval on R1 simulation episodes (no training, no labels used for fitting).

Token = own move i (first K own non-pass moves) after the 8-fold symmetry that minimises the first two own moves,
plus prefix tokens of length 2..4 (as in R2 playerid_20261107/fingerprints.py), tagged with the player's color.
Candidate profile = mean over its games of binary token sets x IDF (IDF from the candidate pool games), L2-normalised.

Usage: python -I fp_eval.py <sim_dir> [K ...]   -> prints per-episode / per-N / per-color metrics, writes fp_scores.json
"""
import csv, json, math, os, re, sys
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

csv.field_size_limit(10**9)
MOVE = re.compile(r";([BW])\[([a-s]{0,2})\]")
TR = [lambda x, y: (x, y), lambda x, y: (y, x), lambda x, y: (18 - x, y), lambda x, y: (y, 18 - x),
      lambda x, y: (x, 18 - y), lambda x, y: (18 - y, x), lambda x, y: (18 - x, 18 - y), lambda x, y: (18 - y, 18 - x)]


def toks(sgf, color, K, tag=True, seq=(2, 3, 4)):
    mv = [(ord(p[0]) - 97, ord(p[1]) - 97) for c, p in MOVE.findall(sgf) if c == color and len(p) == 2][:K]
    if not mv:
        return set()
    best = min(range(8), key=lambda t: (TR[t](*mv[0]), TR[t](*mv[1]) if len(mv) > 1 else (0, 0)))
    c = [TR[best](*p) for p in mv]
    pre = color if tag else ""
    out = {f"{pre}{i}:{p}" for i, p in enumerate(c)}
    out |= {f"{pre}s{k}:" + "|".join(map(str, c[:k])) for k in seq if len(c) >= k}
    return out


def score_ranks(ranks):
    r = np.asarray(ranks)
    w = np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)
    return {"wtop5": round(float(w.mean()), 4), "top1": round(float((r == 1).mean()), 4), "top5": round(float((r <= 5).mean()), 4), "n": int(len(r))}


def run_episode(d, K, tag=True):
    cand = defaultdict(list)
    with open(os.path.join(d, "candidates.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cand[r["player_id"]].append(toks(r["sgf_content"], r["color"], K, tag))
    pids = sorted(cand)
    df = Counter()
    ndoc = 0
    for g in cand.values():
        for s in g:
            df.update(s); ndoc += 1
    vocab = {t: i for i, t in enumerate(df)}
    idf = np.array([math.log((1 + ndoc) / (1 + df[t])) + 1 for t in vocab])

    def vec(sets):
        c = Counter()
        for s in sets:
            c.update(s)
        idx = [vocab[t] for t in c if t in vocab]
        val = np.array([c[t] / len(sets) for t in c if t in vocab]) * idf[idx] if idx else np.array([])
        return idx, val

    rows, cols, vals = [], [], []
    for i, p in enumerate(pids):
        idx, val = vec(cand[p])
        rows += [i] * len(idx); cols += idx; vals += list(val)
    C = sparse.csr_matrix((vals, (rows, cols)), shape=(len(pids), len(vocab)))
    C = sparse.diags(1 / (np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()) + 1e-12)) @ C
    ans = {}
    with open(os.path.join(d, "answer_key.jsonl"), encoding="utf-8") as f:
        for l in f:
            j = json.loads(l); ans[j["question_id"]] = j
    out = []
    with open(os.path.join(d, "questions.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["num_games"])
            sets = [toks(r[f"sgf_{k}"], r[f"color_{k}"], K, tag) for k in range(1, n + 1)]
            idx, val = vec(sets)
            q = sparse.csr_matrix((val, ([0] * len(idx), idx)), shape=(1, len(vocab)))
            sims = np.asarray((C @ q.T).todense()).ravel()
            a = ans[r["question_id"]]
            t = sims[pids.index(a["answer"])]
            rank = 1 + int((sims > t).sum()) + int(((sims == t).sum() - 1) / 2)  # mid-rank on ties
            cols_ = {r[f"color_{k}"] for k in range(1, n + 1)}
            out.append({"qid": r["question_id"], "n": n, "rank": rank, "ctype": "mixed" if len(cols_) > 1 else cols_.pop(),
                        "lvl": a["rank"]})
    return out


def main():
    sim = sys.argv[1]
    Ks = [int(x) for x in sys.argv[2:]] or [8]
    res = {}
    for K in Ks:
        for kind in ("v1", "v2"):
            eps = sorted(e for e in os.listdir(sim) if e.startswith(kind + "_"))
            allr = []
            per_ep = []
            for e in eps:
                o = run_episode(os.path.join(sim, e), K)
                allr += o
                per_ep.append(score_ranks([x["rank"] for x in o])["wtop5"])
            byN = {n: score_ranks([x["rank"] for x in allr if x["n"] == n]) for n in sorted({x["n"] for x in allr})}
            byC = {c: score_ranks([x["rank"] for x in allr if x["ctype"] == c]) for c in sorted({x["ctype"] for x in allr})}
            LV = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
            byL = {l: score_ranks([x["rank"] for x in allr if x["lvl"] == l])["wtop5"] for l in LV}
            res[f"K{K}/{kind}"] = {"all": score_ranks([x["rank"] for x in allr]), "per_episode_wtop5": per_ep,
                                   "by_N": byN, "by_color": byC, "by_level_wtop5": byL}
            print(f"K={K} {kind}: all {res[f'K{K}/{kind}']['all']} episodes {per_ep}")
            for n, v in byN.items():
                print(f"      N={n}: {v}")
            for c, v in byC.items():
                print(f"      {c}: {v}")
            print("      level:", byL, flush=True)
    json.dump(res, open(os.path.join(sim, "..", "fp_scores.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
