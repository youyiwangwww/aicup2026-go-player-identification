"""Preregistered CPU evaluation; ensemble means are computed and kept in float64."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from src.t1_player_id.r1_research import backend, matched_eval
from src.t1_player_id.r1_research.contracts import sha256, verify_hash, write_json


COMPARISONS = (
    ("S5a", "S2d_42"), ("S5a", "S2d_123"),
    ("S2d_42_F", "S2d_42"), ("S2d_123_F", "S2d_123"),
    ("S5a_F", "S5a"),
)


def check_alignment(baseline, *datasets):
    for data in datasets:
        if set(data) != set(baseline):
            raise ValueError("episode alignment mismatch")
        for ep, base in baseline.items():
            for key in ("pids", "qids", "a", "N", "color", "group", "FP"):
                if not np.array_equal(base[key], data[ep][key]):
                    raise ValueError(f"alignment mismatch: {ep} {key}")


def build_variants(baseline, a, b):
    """Shallow episode copies; only sim changes. Averages retain float64."""
    check_alignment(baseline, a, b)
    result = {name: {} for name in (
        "S2d_42", "S2d_123", "S5a", "S2d_42_F", "S2d_123_F", "S5a_F")}
    def mean(x, y):
        if np.shape(x) != np.shape(y):
            raise ValueError("sim shape mismatch")
        return (np.asarray(x, dtype=np.float64) + np.asarray(y, dtype=np.float64)) / 2
    for ep in baseline:
        ea, eb = a[ep], b[ep]
        fa = backend.embedding_scores(ea, {"color_prototypes": True, "density": 0})
        fb = backend.embedding_scores(eb, {"color_prototypes": True, "density": 0})
        for name, source, score in (
            ("S2d_42", ea, ea["sim"]), ("S2d_123", eb, eb["sim"]),
            ("S5a", ea, mean(ea["sim"], eb["sim"])),
            ("S2d_42_F", ea, fa), ("S2d_123_F", eb, fb),
            ("S5a_F", ea, mean(fa, fb)),
        ):
            result[name][ep] = source | {"sim": score}
    return result


def decide(reports):
    """Apply only the registered thresholds; confidence intervals are descriptive."""
    numbers = {}
    passes = {}
    for candidate, base in COMPARISONS:
        name = f"{candidate}_vs_{base}"
        selection = reports[name]["selection"]
        numbers[name] = {
            kind: {"delta": selection[kind]["delta"], "ci95": list(selection[kind]["ci95"])}
            for kind in ("v1", "v2")
        }
        passed = selection["v2"]["delta"] >= 0.005 and selection["v1"]["delta"] >= -0.005
        if candidate.endswith("_F"):
            white = selection["v2"]["by_color"]["W"]["delta"]
            numbers[name]["v2"]["white_delta"] = white
            passed = passed and white > 0
        passes[name] = bool(passed)
    gate_s5a = all(passes[f"S5a_vs_{seed}"] for seed in ("S2d_42", "S2d_123"))
    gate_f = all(passes[f"{seed}_F_vs_{seed}"] for seed in ("S2d_42", "S2d_123"))
    gate_s5a_f = passes["S5a_F_vs_S5a"]
    base = "S5a" if gate_s5a else "S2d_42"
    use_f = gate_s5a_f if gate_s5a else gate_f
    return {"gate_S5a": gate_s5a, "gate_F": gate_f, "gate_S5a_F": gate_s5a_f,
            "numbers": numbers, "recipe_choice": base + ("_F" if use_f else ""),
            "caution": "development episodes reused; not independent confirmation"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sup", "real", "baseline-scores", "s2d-a-scores", "s2d-b-scores",
                "preregistration", "preregistration-sha256", "out"):
        parser.add_argument("--" + arg, required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    verify_hash(args.preregistration, args.preregistration_sha256)
    preregistration = Path(args.preregistration).read_bytes()
    json.loads(preregistration)
    if hashlib.sha256(preregistration).hexdigest() != args.preregistration_sha256:
        raise ValueError("preregistration changed during verification")
    baseline = matched_eval.read_data(args.sup, args.real, args.baseline_scores, epoch=12)
    a = matched_eval.read_data(args.sup, args.real, args.s2d_a_scores, step=2000)
    b = matched_eval.read_data(args.sup, args.real, args.s2d_b_scores, step=2000)
    datasets = build_variants(baseline, a, b)
    recipes, predictions = {}, {}
    for name, data in (datasets | {"baseline": baseline}).items():
        recipes[name], predictions[name] = matched_eval.original_recipe(data)
    out.mkdir(parents=True, exist_ok=False)
    (out / "preregistration.json").write_bytes(preregistration)
    (out / "preregistration.sha256").write_text(args.preregistration_sha256, encoding="utf-8")
    for name, recipe in recipes.items():
        write_json(out / f"{name}_fusion.json", recipe)
    pairs = COMPARISONS + tuple((name, "baseline") for name in datasets)
    datasets["baseline"] = baseline
    reports = {}
    for candidate, base in pairs:
        name = f"{candidate}_vs_{base}"
        reports[name] = matched_eval.paired_report(
            datasets[candidate], predictions[candidate], datasets[base], predictions[base], out / f"{name}.json")
    result = decide(reports)
    write_json(out / "decision.json", result)
    write_json(out / "artifacts.json", {
        "files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        "program_sha256": sha256(__file__),
        "ensemble_arithmetic": "convert each input to float64; elementwise mean retained as float64",
        "self_exclusion": "artifacts.json excluded to avoid circular self-hashing",
    })
    return result


if __name__ == "__main__":
    main()
