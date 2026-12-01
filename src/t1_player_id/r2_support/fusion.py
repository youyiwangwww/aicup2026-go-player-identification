"""E2 fusion (fingerprint + neural) and E4 hubness correction (CSLS) on the dev sims.

Per question both scores are z-normalised over the candidate pool; s = (1-a) z_fp + a z_nn, a chosen per N on
selection episodes (V2: e0-e2, V1: e0-e1) and checked on the rest (V2: e3-e4, V1: e2). CSLS: s - mean(top-k of the
candidate's column), k=10, applied to each score before z-normalising.
Usage: python -I fusion.py <support_dir> <run_name>
"""
import json, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp_eval as F  # noqa: E402
import fp_variants as V  # noqa: E402  (module-level code runs only with argv; guarded below)

ALPHAS = [round(x, 2) for x in np.linspace(0, 1, 11)]
FP_VERSIONS = {"fp1": {"K": 8, "resp": True}, "fp2": {"K": 8, "resp": True, "joseki": (60, 6)}}


def fp_kw(version, kind):
    """kind 'v1' keeps colour tags (all black anyway); 'v2' shares B/W tokens."""
    return dict(FP_VERSIONS[version], tag=(kind == "v1"))


def joseki(sgf, color, plies=60, klen=6):
    """Per corner: first `klen` moves within the first `plies` plies (both sides, own/opponent tagged),
    folded to one corner frame and diagonal-normalised by the corner's first move; prefixes of length >= 2."""
    seqs = {}
    for c, p in V.MOVE.findall(sgf)[:plies]:
        if len(p) != 2:
            continue
        x, y = ord(p[0]) - 97, ord(p[1]) - 97
        if x == 9 or y == 9:
            continue
        x2, y2 = (18 - x if x > 9 else x), (18 - y if y > 9 else y)
        seqs.setdefault((x > 9, y > 9), []).append(("o" if c == color else "p", x2, y2))
    out = set()
    for s in seqs.values():
        s = s[:klen]
        if s[0][1] > s[0][2]:
            s = [(w, b, a) for w, a, b in s]
        for k in range(2, len(s) + 1):
            out.add("j:" + "|".join(f"{w}{a},{b}" for w, a, b in s[:k]))
    return out


def fp_matrix(d, kw):
    import csv
    from collections import Counter, defaultdict
    from scipy import sparse

    def tok(s, c):
        t = V.toks_v(s, c, kw["K"], kw.get("tag", True), kw.get("resp", False))
        if kw.get("joseki"):
            pre = c if kw.get("tag", True) else ""
            t |= {pre + x for x in joseki(s, c, *kw["joseki"])}
        return t
    cand = defaultdict(list)
    with open(os.path.join(d, "candidates.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cand[r["player_id"]].append(tok(r["sgf_content"], r["color"]))
    pids = sorted(cand)
    df, ndoc = Counter(), 0
    for g in cand.values():
        for s in g:
            df.update(s); ndoc += 1
    vocab = {t: i for i, t in enumerate(df)}
    idf = np.array([np.log((1 + ndoc) / (1 + df[t])) + 1 for t in vocab])

    def vec(sets):
        c = Counter()
        for s in sets:
            c.update(s)
        idx = [vocab[t] for t in c if t in vocab]
        v = np.zeros(len(vocab))
        v[idx] = np.array([c[t] / len(sets) for t in c if t in vocab]) * idf[idx]
        return v / (np.linalg.norm(v) + 1e-12)
    Cm = sparse.csr_matrix(np.stack([vec(cand[p]) for p in pids]))
    qids, Q = [], []
    with open(os.path.join(d, "questions.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["num_games"])
            qids.append(r["question_id"])
            Q.append(vec([tok(r[f"sgf_{k}"], r[f"color_{k}"]) for k in range(1, n + 1)]))
    return pids, qids, np.asarray((sparse.csr_matrix(np.stack(Q)) @ Cm.T).todense())


def z(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def csls(S, k=10):
    return S - np.sort(S, 0)[-k:].mean(0, keepdims=True)


def ranks(S, ans_idx):
    t = S[np.arange(len(S)), ans_idx]
    return 1 + (S > t[:, None]).sum(1)


def w5(r):
    return np.where(r <= 5, np.exp(-(r - 1.0)), 0.0)


def main(sup, run, fpv="fp2"):
    sims = os.path.join(sup, "sims")
    rd = os.path.join(sup, "runs", run)
    data = {}
    for ep in sorted(os.listdir(sims)):
        if not os.path.isdir(os.path.join(sims, ep)):
            continue
        nn = np.load(os.path.join(rd, f"scores_{ep}.npz"))
        pids, qids, FP = fp_matrix(os.path.join(sims, ep), fp_kw(fpv, ep[:2]))
        assert list(nn["pids"]) == pids and list(nn["qids"]) == qids
        ans = {}
        for l in open(os.path.join(sims, ep, "answer_key.jsonl"), encoding="utf-8"):
            j = json.loads(l); ans[j["question_id"]] = j
        pos = {p: i for i, p in enumerate(pids)}
        data[ep] = {"NN": nn["sim"], "FP": FP, "a": np.array([pos[ans[q]["answer"]] for q in qids]),
                    "N": np.array([ans[q]["num_games"] for q in qids])}
    out = {"fp": fpv}
    for kind, sel, chk in (("v2", ["v2_e0", "v2_e1", "v2_e2"], ["v2_e3", "v2_e4"]), ("v1", ["v1_e0", "v1_e1"], ["v1_e2"])):
        eps = sel + chk
        res = {}
        for use_csls in (False, True):
            tf = csls if use_csls else (lambda S: S)
            sc = {ep: {a: w5(ranks((1 - a) * z(tf(data[ep]["FP"])) + a * z(tf(data[ep]["NN"])), data[ep]["a"])) for a in ALPHAS} for ep in eps}
            Ns = sorted(set(data[eps[0]]["N"]))
            pick = {}
            for n in Ns:
                m = {a: np.mean(np.concatenate([sc[ep][a][data[ep]["N"] == n] for ep in sel])) for a in ALPHAS}
                pick[int(n)] = max(m, key=m.get)

            def total(ep, rule):
                return float(np.mean([sc[ep][rule(n)][i] for i, n in enumerate(data[ep]["N"])]))
            row = {}
            for name, rule in (("fp_only", lambda n: 0.0), ("nn_only", lambda n: 1.0), ("fused", lambda n: pick[int(n)])):
                row[name] = {"sel_mean": round(np.mean([total(ep, rule) for ep in sel]), 4),
                             "check_mean": round(np.mean([total(ep, rule) for ep in chk]), 4),
                             "per_episode": {ep: round(total(ep, rule), 4) for ep in eps},
                             "byN_all": {int(n): round(float(np.mean(np.concatenate([sc[ep][rule(n)][data[ep]["N"] == n] for ep in eps]))), 4) for n in Ns}}
            row["alpha_by_N"] = pick
            res["csls" if use_csls else "plain"] = row
        out[kind] = res
        for k2, row in res.items():
            print(kind, k2, "alpha", row["alpha_by_N"])
            for name in ("fp_only", "nn_only", "fused"):
                print(f"   {name:8s} sel {row[name]['sel_mean']:.4f} check {row[name]['check_mean']:.4f} byN {row[name]['byN_all']}")
    json.dump(out, open(os.path.join(rd, f"fusion_{fpv}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
