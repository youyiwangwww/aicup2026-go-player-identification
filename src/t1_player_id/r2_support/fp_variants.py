"""Variants of the opening fingerprint (V2 focus). Usage: python -I fp_variants.py <sim_dir> <variant> ...
variants: base8 | resp8 (own move + preceding opponent move pairs) | notag8 (B/W share tokens) | resp8notag | resp12
"""
import os, re, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_eval as F
MOVE = F.MOVE; TR = F.TR

def toks_v(sgf, color, K, tag=True, resp=False):
    allm = [(c, p) for c, p in MOVE.findall(sgf)]
    own = [(i, (ord(p[0]) - 97, ord(p[1]) - 97)) for i, (c, p) in enumerate(allm) if c == color and len(p) == 2][:K]
    if not own:
        return set()
    mv = [p for _, p in own]
    best = min(range(8), key=lambda t: (TR[t](*mv[0]), TR[t](*mv[1]) if len(mv) > 1 else (0, 0)))
    T = TR[best]
    c = [T(*p) for p in mv]
    pre = color if tag else ""
    out = {f"{pre}{i}:{p}" for i, p in enumerate(c)}
    out |= {f"{pre}s{k}:" + "|".join(map(str, c[:k])) for k in (2, 3, 4) if len(c) >= k}
    if resp:
        for j, (i, p) in enumerate(own):
            if i > 0 and len(allm[i - 1][1]) == 2:
                o = allm[i - 1][1]; o = T(ord(o[0]) - 97, ord(o[1]) - 97)
                d = (c[j][0] - o[0], c[j][1] - o[1])
                out.add(f"{pre}r:{o}>{c[j]}")
                if max(abs(d[0]), abs(d[1])) <= 3:
                    out.add(f"{pre}rd:{d}")
    return out

V = {"base8": dict(K=8), "resp8": dict(K=8, resp=True), "notag8": dict(K=8, tag=False),
     "resp8notag": dict(K=8, tag=False, resp=True), "resp12": dict(K=12, resp=True), "resp16": dict(K=16, resp=True)}


def main():
    sim = sys.argv[1]
    for name in sys.argv[2:]:
        kw = V[name]
        F.toks = lambda s, col, K, tag=True, kw=kw: toks_v(s, col, kw["K"], kw.get("tag", True), kw.get("resp", False))
        for kind in ("v2", "v1"):
            if kind == "v1" and name not in ("resp8",):
                continue
            eps = sorted(e for e in os.listdir(sim) if e.startswith(kind + "_"))
            allr = []
            for e in eps:
                allr += F.run_episode(os.path.join(sim, e), kw["K"])
            s = F.score_ranks([x["rank"] for x in allr])
            byN = {n: F.score_ranks([x["rank"] for x in allr if x["n"] == n])["wtop5"] for n in sorted({x["n"] for x in allr})}
            byC = {c: F.score_ranks([x["rank"] for x in allr if x["ctype"] == c])["wtop5"] for c in sorted({x["ctype"] for x in allr})}
            print(name, kind, s, "byN", byN, "byColor", byC, flush=True)


if __name__ == "__main__":
    main()
