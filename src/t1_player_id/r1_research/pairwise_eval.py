"""CPU-only preregistered candidate versus control paired evaluation."""
import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np

from src.t1_player_id.r1_research import matched_eval
from src.t1_player_id.r1_research.contracts import sha256, verify_hash, write_json


def named_scores(value):
    name, sep, directory = value.partition("=")
    if not sep or not directory or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError("expected NAME=SCORES_DIR with name [A-Za-z0-9_.-]+")
    return name, directory


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("threshold must be finite")
    return number


def check_alignment(datasets):
    """Require identical episode metadata and fingerprints for every pair."""
    for (left, a), (right, b) in combinations(datasets.items(), 2):
        if a.keys() != b.keys():
            raise ValueError(f"unaligned episodes: {left} vs {right}")
        for ep in a:
            for field in ("pids", "qids", "a", "N", "color", "group", "FP"):
                if not np.array_equal(a[ep][field], b[ep][field]):
                    raise ValueError(f"unaligned {ep}.{field}: {left} vs {right}")


def decide(reports, control, candidates, v2_min, v1_min, require_ci):
    """Apply gates only to candidate versus control reports, without mutation."""
    decisions = {}
    for candidate in candidates:
        selection = reports[f"{candidate}_vs_{control}"]["selection"]
        v2, v1 = selection["v2"], selection["v1"]
        flags, subgroup_deltas = {}, {}
        for group, key in (("by_N", "1"), ("by_N", "2"), ("by_color", "W")):
            label = f"{group}_{key}"
            delta = v2[group][key]["delta"]
            subgroup_deltas[label] = delta
            flags[label] = bool(delta < 0)
        decisions[candidate] = {
            "pass": bool(v2["delta"] >= v2_min and v1["delta"] >= v1_min
                         and (not require_ci or v2["ci95"][0] > 0)),
            "numbers": {"v2_delta": v2["delta"], "v1_delta": v1["delta"],
                        "v2_ci95": list(v2["ci95"]), "v2_subgroup_deltas": subgroup_deltas},
            "flags": flags,
        }
    return {"control": control, "candidates": decisions,
            "thresholds": {"v2_min_delta": v2_min, "v1_min_delta": v1_min,
                           "require_ci_lower_positive": require_ci, "ci_lower_exclusive": 0},
            "caution": "development episodes reused; not independent confirmation"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sup", "real", "preregistration", "preregistration-sha256", "out"):
        parser.add_argument("--"+arg, required=True)
    parser.add_argument("--control", type=named_scores, required=True)
    parser.add_argument("--candidate", type=named_scores, action="append", required=True)
    parser.add_argument("--reference", type=named_scores, action="append", default=[])
    parser.add_argument("--v2-min-delta", type=finite_float, default=0.005)
    parser.add_argument("--v1-min-delta", type=finite_float, default=-0.005)
    parser.add_argument("--require-ci-lower-positive", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    models = [args.control, *args.candidate, *args.reference]
    names = [name for name, _ in models]
    if len(set(names)) != len(names):
        parser.error("model names must be unique across all roles")
    control = args.control[0]
    candidates = [name for name, _ in args.candidate]
    comparisons = [(c, control) for c in candidates]
    comparisons += [(c, r) for r, _ in args.reference for c in [control, *candidates]]
    # Names may contain '_vs_'; reject ambiguous output filenames before any writes.
    stems = [f"{c}_vs_{b}" for c, b in comparisons]
    outputs = [f"{name}_fusion.json" for name in names] + [f"{s}.json" for s in stems]
    if len(set(outputs)) != len(outputs):
        parser.error("model names produce colliding output filenames")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    verify_hash(args.preregistration, args.preregistration_sha256)
    preregistration = Path(args.preregistration).read_bytes()
    json.loads(preregistration)
    if hashlib.sha256(preregistration).hexdigest() != args.preregistration_sha256:
        raise ValueError("preregistration changed during verification")
    datasets, inputs = {}, {}
    for name, directory in models:
        manifest_path = Path(directory)/"scores_manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        datasets[name] = matched_eval.read_data(args.sup, args.real, directory)
        if manifest_path.read_bytes() != manifest_bytes:
            raise ValueError(f"scores manifest changed during verification: {name}")
        inputs[name] = {"scores_dir": directory,
                        **{key: manifest[key] for key in
                           ("checkpoint", "checkpoint_sha256", "epoch", "step")}}
    check_alignment(datasets)
    recipes, predictions = {}, {}
    for name, data in datasets.items():
        recipes[name], predictions[name] = matched_eval.original_recipe(data)
    out.mkdir(parents=True, exist_ok=False)
    (out/"preregistration.json").write_bytes(preregistration)
    (out/"preregistration.sha256").write_text(args.preregistration_sha256, encoding="utf-8")
    write_json(out/"inputs.json", {"sup": args.sup, "real": args.real, "control": control,
                                  "candidates": candidates,
                                  "references": [n for n, _ in args.reference], "models": inputs})
    for name, recipe in recipes.items():
        write_json(out/f"{name}_fusion.json", recipe)
    reports = {}
    for candidate, base in comparisons:
        name = f"{candidate}_vs_{base}"
        reports[name] = matched_eval.paired_report(
            datasets[candidate], predictions[candidate], datasets[base], predictions[base], out/f"{name}.json")
    result = decide(reports, control, candidates, args.v2_min_delta, args.v1_min_delta,
                    args.require_ci_lower_positive)
    write_json(out/"decision.json", result)
    write_json(out/"artifacts.json", {
        "files": {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*"))
                  if p.is_file() and p != out/"artifacts.json"},
        "program_sha256": sha256(__file__),
        "self_exclusion": "artifacts.json excluded to avoid circular self-hashing",
    })
    return result


if __name__ == "__main__":
    main()
