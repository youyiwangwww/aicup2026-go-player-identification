"""Reproduce the uploaded R1 stack2 CSV from the packaged score matrices."""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from make_fp2mix import POOLS, check_terms


EXPECTED_SHA256 = "665c93285636cb7f9d3322bc3b9e23fb46b28652c99d4364a8906137f69b2502"
TERMS = (
    ("cat6", "lr20", 1.0),
    ("joint", "joint_w1.0", 0.5),
    ("arcg_fp2mix", "arc_W", 0.75),
)


def logsumexp(x, axis):
    """NumPy equivalent of SciPy's unweighted real logsumexp for score arrays."""
    if x.size == 0:
        shape = x.shape[:axis] + x.shape[axis + 1:]
        return np.full(shape, -np.inf, dtype=x.dtype)

    maximum = x.max(axis=axis, keepdims=True)
    maxima = x == maximum
    count = maxima.sum(axis=axis, dtype=x.dtype, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shifted = np.where(maxima, -np.inf, x) - maximum
        remainder = np.exp(shifted).sum(axis=axis, keepdims=True)
        remainder = np.where(remainder == 0, remainder, remainder / count)
        result = np.log1p(remainder) + np.log(count) + maximum
        fallback = np.log(np.exp(x).sum(axis=axis, keepdims=True))
    return np.squeeze(np.where(np.isfinite(result), result, fallback), axis=axis)


# exp/t1/r1_methods_20261124/lane1/study.py:93-95
def standardize(scores, axis=1):
    scale = scores.std(axis=axis, keepdims=True)
    return (scores - scores.mean(axis=axis, keepdims=True)) / np.where(scale > 0, scale, 1)


# exp/t1/r1_methods_20261124/lane1/round2.py:21-23
def transform(z, t, w):
    penalty = t * logsumexp(z / t, axis=0) if t else z.max(axis=0)
    return z - w * penalty


# exp/t1/r1_methods_20261124/lane1/round2.py:123-124
def top5(scores, pids):
    return [tuple(row) for row in pids[np.argsort(-scores, axis=1, kind='stable')[:, :5]]]


# src/t1_player_id/r1_research/contracts.py:41-45
def finite_scores(scores):
    scores = np.asarray(scores)
    if scores.ndim != 2 or min(scores.shape) == 0 or not np.isfinite(scores).all():
        raise ValueError("nonempty finite 2D scores required")
    return scores


# src/t1_player_id/r1_research/contracts.py:47-48
def stable_order(scores):
    return np.argsort(-finite_scores(scores), axis=1, kind="stable")


# src/t1_player_id/r1_research/contracts.py:50-56
def ranks(scores, answers):
    order, answers = stable_order(scores), np.asarray(answers)
    if answers.shape != (len(order),) or not np.issubdtype(answers.dtype, np.integer):
        raise ValueError("one integer answer per row required")
    if (answers < 0).any() or (answers >= order.shape[1]).any():
        raise ValueError("answer outside pool")
    return np.argmax(order == answers[:, None], axis=1)+1


contracts = SimpleNamespace(finite_scores=finite_scores, ranks=ranks)


# src/t1_player_id/r1_research/pool_assign.py:50-64
def load(path, official=False):
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k].copy() for k in archive.files}
    s = contracts.finite_scores(d["S" if official else "scores"])
    if d['qids'].shape != (s.shape[0],) or d['pids'].shape != (s.shape[1],):
        raise ValueError("score/ID shape mismatch")
    for key in ('qids', 'pids'):
        if len(set(map(str, d[key]))) != len(d[key]):
            raise ValueError("duplicate IDs")
    if not official:
        contracts.ranks(s, d['answers'])
        for key in ('N', 'color', 'group'):
            if d[key].shape != (s.shape[0],):
                raise ValueError("metadata shape mismatch")
    return d


def pool_top5(artifacts, pool):
    data = load(artifacts / "e2" / f"scores_{pool}.npz", official=True)
    scores = standardize(data["S"])
    for term, key, weight in TERMS:
        with np.load(artifacts / "terms" / f"{term}_{pool}.npz", allow_pickle=False) as archive:
            qindex = {value: i for i, value in enumerate(archive["qids"])}
            pindex = {value: i for i, value in enumerate(archive["pids"])}
            rows = [qindex[q] for q in data["qids"]]
            columns = [pindex[p] for p in data["pids"]]
            aligned = archive[key][np.ix_(rows, columns)].astype(float)
        scores = scores + weight * standardize(aligned)
    ranking = top5(transform(standardize(scores), .25, .5), data["pids"])
    return dict(zip(data["qids"].tolist(), ranking))


def replace_rows(template, replacements):
    lines = template.read_bytes().splitlines(keepends=True)
    out = [lines[0]]
    replaced = 0
    for line in lines[1:]:
        qid = line.decode("utf-8").split(",", 1)[0]
        if qid in replacements:
            end = line[len(line.rstrip(b"\r\n")):]
            line = ",".join([qid, *replacements[qid]]).encode("utf-8") + end
            replaced += 1
        out.append(line)
    if len(out) != 1601 or replaced != 800 or replaced != len(replacements):
        raise ValueError(f"Unexpected template or V2 coverage: {len(out) - 1} rows, {replaced} replaced")
    print(f"Template: {template.as_posix()}; rows={len(out) - 1}; V2 replaced={replaced}")
    return b"".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New output CSV path")
    parser.add_argument("--check-terms", action="store_true", help="Also check both fp2mix score matrices")
    args = parser.parse_args()

    terms_ok = not args.check_terms or check_terms(args.artifacts / "terms")
    replacements = {}
    for pool in POOLS:
        replacements.update(pool_top5(args.artifacts, pool))
    csv_bytes = replace_rows(args.artifacts / "e2" / "submission_player.csv", replacements)
    with args.out.open("xb") as output:
        output.write(csv_bytes)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"SHA-256: {digest}")
    print(f"Expected: {EXPECTED_SHA256}")
    print(f"CSV SHA-256: {'MATCH' if digest == EXPECTED_SHA256 else 'MISMATCH'}")
    return 0 if terms_ok and digest == EXPECTED_SHA256 else 1


if __name__ == "__main__":
    raise SystemExit(main())
