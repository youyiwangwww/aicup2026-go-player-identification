"""Shared S4 scoring; no learned or query-fitted state unless explicitly selected."""
import numpy as np
from .contracts import finite_scores, ranks, weighted5

def l2(x):
    x = np.asarray(x, np.float32)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite embeddings")
    return x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def train_center(e, partitions):
    if set(np.asarray(partitions).tolist()) != {"train"}:
        raise ValueError("train-only center required")
    return np.asarray(e).mean(0)

def centered(e, center):
    return l2(np.asarray(e)-center)

def prototypes(e, owners, colors, count, shrink=5.0):
    if shrink <= 0:
        raise ValueError("positive shrink required")
    e, owners, colors = l2(e), np.asarray(owners), np.asarray(colors)
    sums = np.zeros((count, e.shape[1]), np.float32)
    np.add.at(sums, owners, e)
    n = np.bincount(owners, minlength=count)
    if (n == 0).any():
        raise ValueError("empty prototype")
    means = sums/n[:, None]
    byc = []
    for c in (0, 1):
        mask = colors == c; s = np.zeros_like(sums)
        np.add.at(s, owners[mask], e[mask])
        nc = np.bincount(owners[mask], minlength=count)
        byc.append(l2((s+shrink*means)/(nc+shrink)[:, None]))
    return l2(means), np.stack(byc)

def color_scores(e, owners, colors, byc, count):
    owners, colors = np.asarray(owners), np.asarray(colors)
    result = np.zeros((count, byc.shape[1]), np.float32)
    total = np.bincount(owners, minlength=count)
    for c in (0, 1):
        mask = colors == c; s = np.zeros((count, e.shape[1]), np.float32)
        np.add.at(s, owners[mask], e[mask])
        n = np.bincount(owners[mask], minlength=count)
        result += (l2(s)@byc[c].T)*(n/np.maximum(total, 1))[:, None]
    return result

def density(scores, lam=0.0, k=10):
    scores = finite_scores(scores)
    if lam not in (0, 0.5, 1) or k < 1:
        raise ValueError("invalid density settings")
    return scores-lam*np.sort(scores, axis=0)[-min(k, len(scores)):].mean(0, keepdims=True)

def as_norm(scores, query_cohort, candidate_cohort, topk=100, std_floor=0.05):
    scores, q, c = map(finite_scores, (scores, query_cohort, candidate_cohort))
    if std_floor <= 0 or topk < 2 or len(q) != len(scores) or len(c) != scores.shape[1]:
        raise ValueError("invalid AS-norm shapes or floor")
    def moments(x):
        x = np.sort(x, axis=1)[:, -min(topk, x.shape[1]):]
        return x.mean(1), np.maximum(x.std(1), std_floor)
    qm, qs = moments(q); cm, cs = moments(c)
    return 0.5*((scores-qm[:, None])/qs[:, None]+(scores-cm[None, :])/cs[None, :])

def z(scores):
    scores = finite_scores(scores)
    return (scores-scores.mean(1, keepdims=True))/(scores.std(1, keepdims=True)+1e-9)

def embedding_scores(cache, options, train_stats=None):
    ce, qe = cache["candidate_embeddings"], cache["query_embeddings"]
    if options.get("center"):
        if train_stats is None:
            raise ValueError("train-only center required")
        ce, qe = centered(ce, train_stats["center"]), centered(qe, train_stats["center"])
    co, qo = cache["candidate_owner"], cache["query_owner"]
    c, byc = prototypes(ce, co, cache["candidate_color"], len(cache["pids"]), options.get("shrink", 5.0))
    q = np.zeros((len(cache["qids"]), ce.shape[1]), np.float32)
    np.add.at(q, qo, qe); q = l2(q)
    score = color_scores(qe, qo, cache["query_color"], byc, len(q)) if options.get("color_prototypes") else q@c.T
    if options.get("as_norm"):
        if options.get("density", 0) or train_stats is None:
            raise ValueError("AS-norm requires train cohort and cannot stack with density")
        qc = q@train_stats["cohort_ref"].T
        output = np.empty_like(score); ns = np.bincount(qo, minlength=len(q))
        for n in np.unique(ns):
            mask = ns == n
            output[mask] = as_norm(score[mask], qc[mask], c@train_stats[f"cohort_query_{int(n)}"].T,
                                   options.get("cohort_topk", 100), options.get("std_floor", 0.05))
        score = output
    return density(score, options.get("density", 0), 10)

def fuse(fp, nn, ns, colors, rule):
    a = np.array([rule["by_N"].get(str(int(n)), rule["global"])+rule.get("color_delta", {}).get(str(c), 0) for n, c in zip(ns, colors)])
    a = np.clip(a, 0, 1)[:, None]
    return (1-a)*z(fp)+a*z(nn)

def fit_weights(episodes, mode="global", shrink=200.0):
    grid = np.linspace(0, 1, 11)
    def choose(mask_fn):
        values = []
        for a in grid:
            rows = [weighted5(ranks((1-a)*z(e["FP"])+a*z(e["NN"]), e["a"]))[mask_fn(e)] for e in episodes]
            rows = np.concatenate(rows)
            values.append(rows.mean() if len(rows) else -1)
        return float(grid[np.argmax(values)])
    global_a = choose(lambda e: np.ones(len(e["a"]), bool))
    rule = {"global": global_a, "by_N": {}, "color_delta": {}}
    if mode in ("N", "color"):
        for n in sorted({int(n) for e in episodes for n in e["N"]}):
            rule["by_N"][str(n)] = choose(lambda e: e["N"] == n)
    if mode == "color":
        for c in ("B", "W", "mix"):
            n = sum(int((e["color"] == c).sum()) for e in episodes)
            rule["color_delta"][c] = (choose(lambda e: e["color"] == c)-global_a)*n/(n+shrink) if n else 0.0
    return rule

def paired_bootstrap(base, candidate, groups, seed=20261114, repeats=2000):
    delta, groups = np.asarray(candidate)-np.asarray(base), np.asarray(groups)
    if delta.shape != groups.shape or not len(delta):
        raise ValueError("paired original-player groups required")
    unique, inv = np.unique(groups, return_inverse=True)
    sums, counts = np.bincount(inv, weights=delta), np.bincount(inv)
    rng = np.random.default_rng(seed); boot = []
    for _ in range(repeats):
        ix = rng.integers(len(unique), size=len(unique)); boot.append(sums[ix].sum()/counts[ix].sum())
    return {"delta": float(delta.mean()), "ci95": np.quantile(boot, [0.025, 0.975]).tolist(), "players": len(unique), "repeats": repeats, "seed": seed}
