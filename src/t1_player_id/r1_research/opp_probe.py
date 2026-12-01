"""CPU-only, training-free opponent re-encounter diagnostic on dev simulations.

Uses the task's unsmoothed log(n/df) IDF and normalises games before averaging.
The reference fusion.fp_matrix instead uses smoothed IDF and averages raw games;
target_proto is consequently a sanity diagnostic, not an exact fp2 reproduction.
Candidate order is sorted player_id, matching fusion.fp_matrix.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

from src.t1_player_id.r2_support import fp_variants, fusion

csv.field_size_limit(10**9)
SCORES = ("target_proto", "opp_proto", "opp_max", "opp_top2")
THRESHOLDS = (0.6, 0.7, 0.8, 0.9, 0.95)
WEIGHTS = (0, 0.25, 0.5, 1, 2)


def tokens(sgf, color):
    """Exactly fp2 V2's inner tok (no colour prefix on joseki tokens)."""
    return fp_variants.toks_v(sgf, color, 8, False, True) | fusion.joseki(sgf, color, 60, 6)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def color(value):
    if value not in ("B", "W"):
        raise ValueError(f"Invalid colour: {value!r}")
    return value


def load_episode(directory):
    directory = Path(directory)
    candidates = read_csv(directory / "candidates.csv")
    questions = read_csv(directory / "questions.csv")
    answers = {}
    with (directory / "answer_key.jsonl").open(newline="", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            answer = json.loads(line)
            qid = answer["question_id"]
            if qid in answers:
                raise ValueError(f"Duplicate answer: {qid}")
            answers[qid] = answer
    if not candidates or not questions:
        raise ValueError("Episode must contain candidates and questions")
    pids = sorted({r["player_id"] for r in candidates})
    positions = {p: i for i, p in enumerate(pids)}
    owners = np.array([positions[r["player_id"]] for r in candidates])
    qowners, truth, ns, ctypes, qgames = [], [], [], [], []
    seen = set()
    for qi, row in enumerate(questions):
        qid = row["question_id"]
        if qid in seen:
            raise ValueError(f"Duplicate question: {qid}")
        seen.add(qid)
        n = int(row["num_games"])
        if not 1 <= n <= 20:
            raise ValueError(f"Invalid num_games for {qid}: {n}")
        colors = [color(row[f"color_{i}"]) for i in range(1, n + 1)]
        a = answers[qid]
        if int(a["num_games"]) != n or a["colors"] != colors:
            raise ValueError(f"Answer metadata mismatch for {qid}")
        truth.append(positions[a["answer"]])
        ns.append(n)
        ctypes.append("mixed" if len(set(colors)) > 1 else "all " + colors[0])
        for i, c in enumerate(colors, 1):
            qgames.append((row[f"sgf_{i}"], c))
            qowners.append(qi)
    cgames = [(r["sgf_content"], color(r["color"])) for r in candidates]
    return pids, cgames, owners, qgames, np.array(qowners), np.array(truth), np.array(ns), np.array(ctypes)


def normalise(matrix):
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    valid = norms > 0
    inverse = np.zeros_like(norms)
    inverse[valid] = 1 / norms[valid]
    return (sparse.diags(inverse) @ matrix).tocsr(), valid


def game_vectors(candidate_sets, query_sets):
    df = Counter(t for game in candidate_sets for t in game)
    vocab = {t: i for i, t in enumerate(df)}
    idf = np.array([np.log(len(candidate_sets) / df[t]) for t in vocab], dtype=np.float32)

    def build(sets):
        indices, indptr = [], [0]
        for game in sets:
            indices.extend(vocab[t] for t in game if t in vocab)
            indptr.append(len(indices))
        indices = np.asarray(indices, dtype=np.int32)
        matrix = sparse.csr_matrix((idf[indices], indices, np.asarray(indptr)),
                                   shape=(len(sets), len(vocab)), dtype=np.float32)
        return normalise(matrix)

    return build(candidate_sets), build(query_sets)


def prototypes(games, owners, count):
    # A scalar mean divisor cancels under L2 normalisation, including zero games.
    grouping = sparse.csr_matrix((np.ones(len(owners), dtype=np.float32),
                                  (owners, np.arange(len(owners)))), shape=(count, len(owners)))
    return normalise(grouping @ games)


def fill_invalid(scores, valid):
    """Invalid candidate scores get the row minimum; wholly invalid rows get 0."""
    scores = np.asarray(scores, dtype=np.float32)
    minimum = np.min(np.where(valid, scores, np.inf), axis=1)
    minimum[~np.isfinite(minimum)] = 0
    return np.where(valid, scores, minimum[:, None])


def ranks(scores, truth):
    true = scores[np.arange(len(truth)), truth]
    before = np.arange(scores.shape[1])[None, :] < truth[:, None]
    return 1 + ((scores > true[:, None]) | ((scores == true[:, None]) & before)).sum(axis=1)


def z(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-9)


def evaluate_episode(directory):
    pids, cg, co, qg, qo, truth, ns, ctypes = load_episode(directory)
    nq, nc = len(truth), len(pids)
    scores, invalid = {}, {}
    best_values = best_owners = None
    for side in ("target", "opponent"):
        def tok(game):
            sgf, c = game
            return tokens(sgf, c if side == "target" else ("W" if c == "B" else "B"))
        (C, cv), (Q, qv) = game_vectors([tok(g) for g in cg], [tok(g) for g in qg])
        CP, cpv = prototypes(C, co, nc)
        QP, qpv = prototypes(Q, qo, nq)
        name = "target_proto" if side == "target" else "opp_proto"
        scores[name] = fill_invalid((QP @ CP.T).toarray(), qpv[:, None] & cpv[None, :])
        invalid[side] = {"candidate_games": int((~cv).sum()), "query_games": int((~qv).sum()),
                         "candidate_prototypes": int((~cpv).sum()), "query_prototypes": int((~qpv).sum())}
        if side == "target":
            continue
        # Only one dense query-game x candidate-game float32 block is retained.
        block = (Q @ C.T).toarray().astype(np.float32, copy=False)
        block[:, ~cv] = -np.inf
        block[~qv, :] = -np.inf
        best_index = block.argmax(axis=1)  # candidate CSV order breaks game ties
        best_values = block[np.arange(len(qg)), best_index]
        best_owners = co[best_index]
        valid_query_counts = np.bincount(qo, weights=qv, minlength=nq)
        maxima = np.zeros((nq, nc), dtype=np.float32)
        top2 = np.zeros_like(maxima)
        for ci in range(nc):
            indices = np.flatnonzero((co == ci) & cv)
            if not len(indices):
                continue
            values = block[:, indices]
            if len(indices) > 1:
                pair = np.partition(values, -2, axis=1)[:, -2:]
                mx, two = pair.max(axis=1), pair.mean(axis=1)
            else:
                mx = two = values[:, 0]
            maxima[:, ci] = np.bincount(qo, weights=np.where(qv, mx, 0), minlength=nq)
            top2[:, ci] = np.bincount(qo, weights=np.where(qv, two, 0), minlength=nq)
        # Invalid query games have no usable match and are excluded from the mean.
        divisor = np.maximum(valid_query_counts, 1)[:, None]
        valid = (valid_query_counts > 0)[:, None] & cpv[None, :]
        scores["opp_max"] = fill_invalid(maxima / divisor, valid)
        scores["opp_top2"] = fill_invalid(top2 / divisor, valid)
    true_score = scores["opp_max"][np.arange(nq), truth]
    wrong = scores["opp_max"].copy()
    wrong[np.arange(nq), truth] = -np.inf
    wrong_best = wrong.max(axis=1)
    return {"pids": pids, "qids": [r["question_id"] for r in read_csv(Path(directory) / "questions.csv")],
            "truth": truth, "N": ns, "color": ctypes, "scores": scores, "invalid": invalid,
            "true_scores": true_score, "wrong_scores": wrong_best,
            "game_best": best_values, "game_correct": best_owners == truth[qo]}


def metric(rank):
    return {"count": int(len(rank)), "weighted_top5": float(np.where(rank <= 5, np.exp(1.0 - rank), 0).mean()) if len(rank) else None,
            "top1": float((rank == 1).mean()) if len(rank) else None}


def quantiles(values):
    values = values[np.isfinite(values)]
    return {str(p): float(np.quantile(values, p / 100)) if len(values) else None for p in (50, 75, 90, 95, 99)}


def summarise(episodes):
    ns = np.concatenate([e["N"] for e in episodes])
    colors = np.concatenate([e["color"] for e in episodes])
    result = {"scores": {}}
    for name in SCORES:
        rank = np.concatenate([ranks(e["scores"][name], e["truth"]) for e in episodes])
        result["scores"][name] = {"all": metric(rank),
            "by_N": {str(n): metric(rank[ns == n]) for n in sorted(set(ns))},
            "by_color": {c: metric(rank[colors == c]) for c in ("all B", "all W", "mixed")}}
    true = np.concatenate([e["true_scores"] for e in episodes])
    wrong = np.concatenate([e["wrong_scores"] for e in episodes])
    comparable = np.isfinite(wrong)
    best = np.concatenate([e["game_best"] for e in episodes])
    correct = np.concatenate([e["game_correct"] for e in episodes])
    valid = np.isfinite(best)

    def precision(mask):
        return {"count": int(mask.sum()), "correct": int(correct[mask].sum()),
                "precision": float(correct[mask].mean()) if mask.any() else None}

    result["opp_max_diagnostics"] = {"true_quantiles": quantiles(true), "best_wrong_quantiles": quantiles(wrong),
        "true_gt_best_wrong_count": int(comparable.sum()),
        "true_gt_best_wrong_fraction": float((true[comparable] > wrong[comparable]).mean()) if comparable.any() else None,
        "reencounter": {"total_games": int(len(best)), "invalid_games": int((~valid).sum()),
                        "all_games": {"count": int(len(best)), "correct": int((correct & valid).sum()),
                                      "precision": float((correct & valid).mean())},
                        "valid_games": precision(valid),
                        "thresholds": {str(t): precision(valid & (best >= t)) for t in THRESHOLDS}}}
    result["fusion_diagnostic"] = {}
    for w in WEIGHTS:
        rank = np.concatenate([ranks(z(e["scores"]["target_proto"]) + w * z(e["scores"]["opp_max"]), e["truth"]) for e in episodes])
        result["fusion_diagnostic"][str(w)] = metric(rank)
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", default=[f"v2_e{i}" for i in range(5)])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    if len(set(args.episodes)) != len(args.episodes) or any(e not in {f"v2_e{i}" for i in range(5)} for e in args.episodes):
        parser.error("episodes must be unique names v2_e0 through v2_e4")
    data, hashes, per_episode = {}, {}, {}
    for ep in args.episodes:
        directory = args.sims / ep
        hashes[ep] = {name: sha256(directory / name) for name in ("candidates.csv", "questions.csv", "answer_key.jsonl")}
        data[ep] = evaluate_episode(directory)
        per_episode[ep] = summarise([data[ep]])
        per_episode[ep]["invalid"] = data[ep]["invalid"]
        print(ep, " ".join(f"{s}={per_episode[ep]['scores'][s]['all']['weighted_top5']:.4f}" for s in SCORES), flush=True)
    pooled = {}
    for label, names in (("e0_e2", [f"v2_e{i}" for i in range(3)]), ("e3_e4", ["v2_e3", "v2_e4"])):
        selected = [data[e] for e in names if e in data]
        if selected:
            pooled[label] = {"episodes": [e for e in names if e in data], **summarise(selected)}
            print(label, "fusion", pooled[label]["fusion_diagnostic"], flush=True)
    output = {"settings": {"fingerprint": "fp2 V2: K=8, tag=False, resp=True, joseki=(60,6)",
        "idf": "log(n_games / df), candidate pool only, independently per side",
        "reference_difference": "fp_matrix uses log((1+n)/(1+df))+1 and averages before game normalisation",
        "candidate_order": "sorted player_id", "game_ties": "candidate CSV order",
        "invalid": "zero-norm games excluded from match averages; invalid candidate entries use valid row minimum; all-invalid rows zero",
        "top2": "mean of up to two valid candidate-game cosines per valid query game",
        "pooling": "query-weighted, diagnostic weights fixed without selection"},
        "input_sha256": hashes, "episodes": per_episode, "pooled": pooled}
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return output


if __name__ == "__main__":
    main()
