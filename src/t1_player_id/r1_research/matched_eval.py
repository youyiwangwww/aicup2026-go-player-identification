"""CPU-only matched evaluation of final 2,000-step exported scores."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import numpy as np
from src.t1_player_id.r1_research import fusion
from src.t1_player_id.r1_research.contracts import EPISODES, sha256, verify_hash, write_json


def cached_fingerprint(real, directory, kind, conservative=False):
    if conservative:
        raise ValueError("this experiment uses the original fp2 representation")
    ep = Path(directory).name
    root = Path(real)/"fingerprint_scores"
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))[ep]
    path = root/f"scores_{ep}.npz"
    verify_hash(path, manifest["sha256"])
    verify_hash(Path(directory)/"questions.csv", manifest["questions_sha256"])
    verify_hash(Path(directory)/"candidates.csv", manifest["candidates_sha256"])
    with np.load(path, allow_pickle=False) as z:
        return z["pids"].tolist(), z["qids"].tolist(), z["scores"]


@contextmanager
def fingerprint_cache(real):
    original = fusion.matrix
    def matrix(directory, kind, conservative=False):
        return cached_fingerprint(real, directory, kind, conservative)
    fusion.matrix = matrix
    try:
        yield
    finally:
        fusion.matrix = original


def read_data(sup, real, scores, *, step=None, epoch=None):
    scores = Path(scores)
    manifest = json.loads((scores/"scores_manifest.json").read_text(encoding="utf-8"))
    verify_hash(manifest["checkpoint"], manifest["checkpoint_sha256"])
    if step is not None and manifest.get("step") != step:
        raise ValueError("require final step 2000 scores")
    if epoch is not None and manifest.get("epoch") != epoch:
        raise ValueError("require baseline epoch 12 scores")
    for ep in EPISODES:
        verify_hash(scores/f"scores_{ep}.npz", manifest["scores"][ep])
    with fingerprint_cache(real):
        return {ep: fusion.load_episode(Path(sup), scores, ep, False) for ep in EPISODES}


def original_recipe(data):
    import numpy as np
    from src.t1_player_id.r1_research.backend import density, fit_weights, fuse
    from src.t1_player_id.r1_research.contracts import SELECTION, ranks, weighted5
    recipe = {"fp": "fp2", "scope": "newly refitted reproduction baseline, not original official run03"}
    predictions = {}
    for kind, eps in SELECTION.items():
        variants = {}
        for name, lam in (("plain", 0), ("csls", 1)):
            es = [data[ep] | {"FP": density(data[ep]["FP"], lam), "NN": density(data[ep]["sim"], lam)} for ep in eps]
            rule = fit_weights(es, "N")
            values = np.concatenate([weighted5(ranks(fuse(e["FP"], e["NN"], e["N"], e["color"], rule), e["a"])) for e in es])
            variants[name] = {"alpha_by_N": rule["by_N"], "fused": {"sel_mean": float(values.mean())}}
        recipe[kind] = variants
        selected = max(variants, key=lambda v: variants[v]["fused"]["sel_mean"])
        rule = {"global": 0.0, "by_N": variants[selected]["alpha_by_N"]}
        for ep, e in data.items():
            if ep[:2] == kind:
                lam = int(selected == "csls")
                predictions[ep] = fuse(density(e["FP"], lam), density(e["sim"], lam), e["N"], e["color"], rule)
    return recipe, predictions

def paired_report(data, predictions, base_data, base_predictions, path):
    import numpy as np
    from src.t1_player_id.r1_research.contracts import SELECTION, ranks, weighted5
    from src.t1_player_id.r1_research.backend import paired_bootstrap
    from src.t1_player_id.r1_research.fusion import summary
    report = {"episodes": {ep: summary(data[ep], p) for ep, p in predictions.items()}, "selection": {}}
    with Path(str(path)+".paired.jsonl").open("x") as f:
        for ep, e in data.items():
            if list(e["qids"]) != list(base_data[ep]["qids"]) or list(e["pids"]) != list(base_data[ep]["pids"]):
                raise ValueError("unpaired comparison")
            b, c = weighted5(ranks(base_predictions[ep], e["a"])), weighted5(ranks(predictions[ep], e["a"]))
            for i, q in enumerate(e["qids"]):
                f.write(json.dumps({"episode": ep, "question_id": str(q), "original_player": str(e["group"][i]), "base": float(b[i]), "candidate": float(c[i]), "delta": float(c[i]-b[i])})+"\n")
    for kind, eps in SELECTION.items():
        b = np.concatenate([weighted5(ranks(base_predictions[e], data[e]["a"])) for e in eps])
        r = np.concatenate([ranks(predictions[e], data[e]["a"]) for e in eps]); c = weighted5(r)
        groups = np.concatenate([data[e]["group"] for e in eps])
        ns = np.concatenate([data[e]["N"] for e in eps]); colors = np.concatenate([data[e]["color"] for e in eps])
        report["selection"][kind] = paired_bootstrap(b, c, groups) | {"wtop5": float(c.mean()), "top1": float((r == 1).mean()),
            "by_N": {str(n): paired_bootstrap(b[ns == n], c[ns == n], groups[ns == n]) | {"wtop5": float(c[ns == n].mean())} for n in np.unique(ns)},
            "by_color": {str(col): paired_bootstrap(b[colors == col], c[colors == col], groups[colors == col]) | {"wtop5": float(c[colors == col].mean())} for col in np.unique(colors)}}
    write_json(path, report)
    return report

def decision(reports):
    """Pure application of the preregistered rules to the three paired reports."""
    direct = reports["s2d_vs_arcface"]["selection"]["v2"]
    baseline = reports["s2d_vs_baseline"]["selection"]
    primary = direct["delta"] >= 0.005 and direct["ci95"][0] > 0
    secondary = baseline["v2"]["delta"] >= 0.005 and baseline["v1"]["delta"] >= -0.005
    numbers = {
        "s2d_vs_arcface_v2_delta": direct["delta"],
        "s2d_vs_arcface_v2_ci95": direct["ci95"],
        "s2d_vs_baseline_v2_delta": baseline["v2"]["delta"],
        "s2d_vs_baseline_v1_delta": baseline["v1"]["delta"],
    }
    flags = {}
    for name in ("s2d_vs_baseline", "s2d_vs_arcface"):
        v2 = reports[name]["selection"]["v2"]
        flags[name] = {}
        for group, key in (("by_N", "1"), ("by_N", "2"), ("by_color", "W")):
            delta = v2[group][key]["delta"]
            label = f"{group}_{key}"
            flags[name][label] = delta < 0
            numbers[f"{name}_v2_{label}_delta"] = delta
    return {
        "status": "PASS_SEED42_RUN_SEED123" if primary and secondary else "STOP_S2D_LINE",
        "primary_pass": bool(primary), "secondary_pass": bool(secondary),
        "numbers": numbers, "flags": flags,
        "official_0.6747_comparison": "NOT_IDENTIFIABLE: original run03 checkpoint absent",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sup", "real", "baseline-scores", "arcface-scores", "s2d-scores",
                "preregistration", "preregistration-sha256", "out"):
        parser.add_argument("--"+arg, required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    verify_hash(args.preregistration, args.preregistration_sha256)
    preregistration = Path(args.preregistration).read_bytes()
    json.loads(preregistration)
    if hashlib.sha256(preregistration).hexdigest() != args.preregistration_sha256:
        raise ValueError("preregistration changed during verification")
    datasets, predictions, recipes = {}, {}, {}
    for name in ("baseline", "arcface", "s2d"):
        data = read_data(args.sup, args.real, getattr(args, name+"_scores"),
                         epoch=12 if name == "baseline" else None,
                         step=2000 if name != "baseline" else None)
        datasets[name] = data
        recipes[name], predictions[name] = original_recipe(data)
    out.mkdir(parents=True, exist_ok=False)
    (out/"preregistration.json").write_bytes(preregistration)
    (out/"preregistration.sha256").write_text(args.preregistration_sha256, encoding="utf-8")
    for name, recipe in recipes.items():
        write_json(out/f"{name}_fusion.json", recipe)
    reports = {}
    for candidate, base in (("arcface", "baseline"), ("s2d", "baseline"), ("s2d", "arcface")):
        name = f"{candidate}_vs_{base}"
        reports[name] = paired_report(datasets[candidate], predictions[candidate],
                                      datasets[base], predictions[base], out/f"{name}.json")
    result = decision(reports)
    write_json(out/"decision.json", result)
    write_json(out/"artifacts.json", {
        "files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        "program_sha256": sha256(__file__),
        "self_exclusion": "artifacts.json excluded to avoid circular self-hashing",
    })
    return result


if __name__ == "__main__":
    main()