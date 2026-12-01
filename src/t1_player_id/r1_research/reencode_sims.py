"""Reencode existing development episodes without generating any games."""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

from . import contracts, prep_seq


def encode_episodes(sup, length):
    if length <= 0:
        raise ValueError("length must be positive")
    directory = Path(sup) / "sims"
    actual = {p.name for p in directory.iterdir() if p.is_dir()}
    expected = set(contracts.EPISODES)
    if actual != expected:
        raise ValueError(f"episode mismatch: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    for ep in contracts.EPISODES:
        for name in ("candidates.csv", "questions.csv", "manifest.json"):
            if not (directory / ep / name).is_file():
                raise FileNotFoundError(directory / ep / name)
    sims = {}
    for ep in contracts.EPISODES:
        d = directory / ep
        cand, qs = {}, []
        with (d / "candidates.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t, c = prep_seq.encode(r["sgf_content"], length)
                cand.setdefault(r["player_id"], []).append((t, c, int(r["color"] == "W"), min(prep_seq.hd_of(r["sgf_content"]), 1)))
        with (d / "questions.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                games = []
                for i in range(1, int(r["num_games"]) + 1):
                    t, c = prep_seq.encode(r[f"sgf_{i}"], length)
                    games.append((t, c, int(r[f"color_{i}"] == "W"), min(prep_seq.hd_of(r[f"sgf_{i}"]), 1)))
                qs.append((r["question_id"], games))
        sims[ep] = {"cand": cand, "questions": qs}
    return sims


def compare_identical(actual, existing, path="sims"):
    """Raise at the first structural or element difference, including key order."""
    if isinstance(actual, np.ndarray):
        if not isinstance(existing, np.ndarray) or not np.array_equal(actual, existing):
            detail = "shape/type mismatch"
            if isinstance(existing, np.ndarray) and actual.shape == existing.shape:
                detail = f"array index {tuple(np.argwhere(actual != existing)[0])}"
            raise ValueError(f"{path}: {detail}")
    elif type(actual) is not type(existing):
        raise ValueError(f"{path}: type mismatch")
    elif isinstance(actual, dict):
        if list(actual) != list(existing):
            raise ValueError(f"{path}: dict keys/order differ: {list(actual)!r} != {list(existing)!r}")
        for key in actual:
            compare_identical(actual[key], existing[key], f"{path}[{key!r}]")
    elif isinstance(actual, (tuple, list)):
        if len(actual) != len(existing):
            raise ValueError(f"{path}: length differs: {len(actual)} != {len(existing)}")
        for i, (a, b) in enumerate(zip(actual, existing)):
            compare_identical(a, b, f"{path}[{i}]")
    elif actual != existing:
        raise ValueError(f"{path}: value differs: {actual!r} != {existing!r}")


def reencode(sup, length, verify_against_existing_length=None):
    sup = Path(sup)
    path = sup / "seq" / f"sims_L{length}.pkl"
    sidecar = Path(str(path) + ".json")
    for output in (path, sidecar):
        if output.exists():
            raise FileExistsError(output)
    sims = encode_episodes(sup, length)
    metadata = {
        "length": length,
        "source": "reencoded from existing sims/<ep> (no regeneration)",
        "partitions": ["pilot", "validation"],
        "source_sha256": {
            ep: {name: contracts.sha256(sup / "sims" / ep / name)
                 for name in ("candidates.csv", "questions.csv", "manifest.json")}
            for ep in contracts.EPISODES
        },
    }
    if verify_against_existing_length is not None:
        n = verify_against_existing_length
        reference = encode_episodes(sup, n)
        with (sup / "seq" / f"sims_L{n}.pkl").open("rb") as f:
            existing = pickle.load(f)
        compare_identical(reference, existing)
        metadata["verified_against"] = {"length": n, "identical": True}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        pickle.dump(sims, f)
    metadata["sha256"] = contracts.sha256(path)
    contracts.write_json(sidecar, metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sup", required=True, type=Path)
    parser.add_argument("--length", required=True, type=int)
    parser.add_argument("--verify-against-existing-length", type=int)
    args = parser.parse_args()
    print(json.dumps(reencode(args.sup, args.length, args.verify_against_existing_length)))


if __name__ == "__main__":
    main()
