"""Original fp2 or conservative fixed-hash fp2 without pool-fitted statistics."""
import csv
import hashlib
from collections import Counter, defaultdict
import numpy as np
from scipy import sparse
from ..r2_support import fusion as legacy


def matrix(directory, kind, conservative=False):
    if not conservative:
        return legacy.fp_matrix(str(directory), legacy.fp_kw("fp2", kind))
    def tokens(s, color):
        tag = kind == "v1"
        t = legacy.V.toks_v(s, color, 8, tag, True)
        t |= {(color if tag else "")+x for x in legacy.joseki(s, color, 60, 6)}
        return t
    dimensions = 262144
    def vec(games):
        c = Counter()
        for sgf, col in games:
            for t in tokens(sgf, col):
                index = int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") % dimensions
                c[index] += 1
        norm = max(np.sqrt(sum(v*v for v in c.values())), 1e-12)
        return {k: v/norm for k, v in c.items()}
    def csr(rows):
        values, indices, ptr = [], [], [0]
        for r in rows:
            values.extend(r.values()); indices.extend(r.keys()); ptr.append(len(values))
        return sparse.csr_matrix((values, indices, ptr), shape=(len(rows), dimensions))
    cand = defaultdict(list)
    with open(directory/"candidates.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cand[r["player_id"]].append((r["sgf_content"], r["color"]))
    pids, qids, qvec = sorted(cand), [], []
    with open(directory/"questions.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            qids.append(r["question_id"])
            qvec.append(vec([(r[f"sgf_{i}"], r[f"color_{i}"]) for i in range(1, int(r["num_games"])+1)]))
    return pids, qids, (csr(qvec) @ csr([vec(cand[p]) for p in pids]).T).toarray()
