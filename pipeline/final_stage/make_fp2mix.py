"""Recompute the two-official-pool fp2 ArcFace mix and compare saved scores."""

import argparse
from pathlib import Path

import numpy as np


POOLS = ("pub2", "priv2")
TOLERANCE = 1e-5


def read_scores(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ("qids", "pids", "arc_W")}


def align_scores(data, target):
    axes = []
    for key in ("qids", "pids"):
        ids = data[key].tolist()
        index = {value: i for i, value in enumerate(ids)}
        target_ids = target[key].tolist()
        if len(index) != len(ids) or len(target_ids) != len(ids) or set(target_ids) != index.keys():
            raise ValueError(f"Mismatched or duplicate {key}")
        axes.append([index[value] for value in target_ids])
    return data["arc_W"][np.ix_(*axes)]


def z(scores):
    scores = scores.astype(np.float64)
    scale = scores.std(axis=1, keepdims=True)
    return (scores - scores.mean(axis=1, keepdims=True)) / np.where(scale > 0, scale, 1)


def make_mix(terms, pool):
    first = read_scores(terms / f"arcg_fp2_{pool}.npz")
    second = read_scores(terms / f"arcg_fp2big_{pool}.npz")
    return {
        "qids": first["qids"],
        "pids": first["pids"],
        "arc_W": (z(first["arc_W"]) + z(align_scores(second, first))).astype(np.float32),
    }


def check_terms(terms, out=None, reference=None):
    if reference is None:
        reference = terms
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    passes = []
    for pool in POOLS:
        name = f"arcg_fp2mix_{pool}.npz"
        mixed = make_mix(terms, pool)
        expected = read_scores(reference / name)
        error = np.max(np.abs(align_scores(mixed, expected) - expected["arc_W"]))
        passed = error < TOLERANCE
        passes.append(passed)
        print(f"{name}: max_abs_error={error:.9g}; limit={TOLERANCE:g}; {'PASS' if passed else 'FAIL'}")
        if out is not None:
            with (out / name).open("xb") as output:
                np.savez(output, **mixed)
    return all(passes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terms", required=True, type=Path, help="Directory with the two ArcFace inputs")
    parser.add_argument("--out", required=True, type=Path, help="Directory for the new archives")
    parser.add_argument("--reference", type=Path, help="Directory with the saved mixes (defaults to --terms)")
    args = parser.parse_args()
    return 0 if check_terms(args.terms, args.out, args.reference) else 1


if __name__ == "__main__":
    raise SystemExit(main())
