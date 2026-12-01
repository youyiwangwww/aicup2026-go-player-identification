"""E3: corner joseki tokens added to the resp8 fingerprint. Usage: python -I fp_joseki.py <sims_dir> [plies=60] [klen=6]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_eval as F
import fp_variants as V

def joseki(sgf, color, plies=60, klen=6):
    seqs = {}
    for c, p in F.MOVE.findall(sgf)[:plies]:
        if len(p) != 2:
            continue
        x, y = ord(p[0]) - 97, ord(p[1]) - 97
        if x == 9 or y == 9:
            continue
        q = (x > 9, y > 9)
        x2, y2 = (18 - x if x > 9 else x), (18 - y if y > 9 else y)
        seqs.setdefault(q, []).append(("o" if c == color else "p", x2, y2))
    out = set()
    for q, s in seqs.items():
        s = s[:klen]
        if s[0][1] > s[0][2]:
            s = [(w, b, a) for w, a, b in s]
        for k in range(2, len(s) + 1):
            out.add("j:" + "|".join(f"{w}{a},{b}" for w, a, b in s[:k]))
    return out

def make(plies, klen, tag):
    def t(s, col, K, tag_=True):
        return V.toks_v(s, col, 8, tag, True) | {(col if tag else "") + x for x in joseki(s, col, plies, klen)}
    return t

sim = sys.argv[1]; plies = int(sys.argv[2]) if len(sys.argv) > 2 else 60; klen = int(sys.argv[3]) if len(sys.argv) > 3 else 6
for kind in ("v2", "v1"):
    F.toks = make(plies, klen, tag=(kind == "v1"))
    allr = []
    for e in sorted(x for x in os.listdir(sim) if x.startswith(kind + "_")):
        allr += F.run_episode(os.path.join(sim, e), 8)
    s = F.score_ranks([x["rank"] for x in allr])
    byN = {n: F.score_ranks([x["rank"] for x in allr if x["n"] == n])["wtop5"] for n in sorted({x["n"] for x in allr})}
    byC = {c: F.score_ranks([x["rank"] for x in allr if x["ctype"] == c])["wtop5"] for c in sorted({x["ctype"] for x in allr})}
    print(f"resp8+joseki(plies={plies},k={klen})", kind, s, "byN", byN, "byColor", byC, flush=True)
