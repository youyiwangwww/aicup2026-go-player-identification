"""Coarse S4 fusion experiments, with paired original-player bootstrap."""
import argparse
import json
from pathlib import Path
import numpy as np
from .contracts import SELECTION, EPISODES, sha256, verify_hash, write_json, ranks, weighted5
from .backend import density, embedding_scores, fit_weights, fuse, paired_bootstrap
from .fingerprint import matrix

def load_episode(sup, scores, ep, conservative):
    directory = Path(sup)/"sims"/ep
    cache = dict(np.load(Path(scores)/f"scores_{ep}.npz", allow_pickle=False))
    pids, qids, fp = matrix(directory, ep[:2], conservative)
    if list(cache["pids"]) != pids or list(cache["qids"]) != qids:
        raise ValueError("question/candidate alignment mismatch")
    source = {}
    with (directory/"candidate_sources.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["partition"] not in ("pilot", "validation"):
                raise ValueError("development source outside pilot/validation")
            source[r["player_id"]] = r["orig_player"]
    with (directory/"answer_key.jsonl").open() as f:
        answers = {r["question_id"]: r for r in map(json.loads, f)}
    pos = {p: i for i, p in enumerate(pids)}
    return cache | {"FP": fp, "a": np.array([pos[answers[q]["answer"]] for q in qids]),
                    "N": np.array([answers[q]["num_games"] for q in qids]),
                    "color": np.array(["mix" if len(set(answers[q]["colors"])) > 1 else answers[q]["colors"][0] for q in qids]),
                    "group": np.array([source[answers[q]["answer"]] for q in qids])}

def summary(e, score):
    r = ranks(score, e["a"]); w = weighted5(r)
    return {"wtop5": float(w.mean()), "top1": float((r == 1).mean()),
            "by_N": {str(n): float(w[e["N"] == n].mean()) for n in np.unique(e["N"])},
            "by_color": {str(c): {"n": int((e["color"] == c).sum()), "wtop5": float(w[e["color"] == c].mean())} for c in np.unique(e["color"])}}

def run(sup, scores, out, incumbent, train_stats=None, conservative=False, selection=None, baseline_scores=None):
    scores, out = Path(scores), Path(out)
    manifest = json.loads((scores/"scores_manifest.json").read_text())
    verify_hash(manifest["checkpoint"], manifest["checkpoint_sha256"])
    if set(manifest["scores"]) != set(EPISODES):
        raise ValueError("require eight development score files")
    for ep, expected in manifest["scores"].items():
        verify_hash(scores/f"scores_{ep}.npz", expected)
    selection = selection or SELECTION
    for kind in SELECTION:
        if not selection[kind] or not set(selection[kind]) <= set(SELECTION[kind]):
            raise ValueError("selection outside approved rounds")
    inc = json.loads(Path(incumbent).read_text())
    stats, stats_meta = None, None
    if train_stats:
        stats = dict(np.load(train_stats, allow_pickle=False))
        stats_meta = json.loads(Path(str(train_stats)+".json").read_text())
        verify_hash(train_stats, stats_meta["sha256"])
        if stats_meta["partition"] != "train" or stats_meta["checkpoint_sha256"] != manifest["checkpoint_sha256"]:
            raise ValueError("cohort provenance/checkpoint mismatch")
    original = {ep: load_episode(sup, scores, ep, False) for ep in EPISODES}
    base_manifest = manifest
    baseline = original
    if baseline_scores:
        base_dir = Path(baseline_scores)
        base_manifest = json.loads((base_dir/"scores_manifest.json").read_text())
        verify_hash(base_manifest["checkpoint"], base_manifest["checkpoint_sha256"])
        if base_manifest["sims_cache_sha256"] != manifest["sims_cache_sha256"]:
            raise ValueError("baseline and candidate simulations differ")
        for ep in EPISODES:
            verify_hash(base_dir/f"scores_{ep}.npz", base_manifest["scores"][ep])
        baseline = {ep: load_episode(sup, base_dir, ep, False) for ep in EPISODES}
        for ep in EPISODES:
            if not np.array_equal(baseline[ep]["qids"], original[ep]["qids"]) or not np.array_equal(baseline[ep]["pids"], original[ep]["pids"]):
                raise ValueError("baseline question/candidate alignment mismatch")
    data = {ep: load_episode(sup, scores, ep, conservative) for ep in EPISODES} if conservative else original
    base = {}
    for ep, e in baseline.items():
        kind = ep[:2]
        variant = max(("plain", "csls"), key=lambda v: inc[kind][v]["fused"]["sel_mean"])
        rule = {"global": 0.0, "by_N": inc[kind][variant]["alpha_by_N"]}
        lam = int(variant == "csls")
        base[ep] = fuse(density(e["FP"], lam), density(e["sim"], lam), e["N"], e["color"], rule)
    options = [{"name": f"density_{lam}", "density": lam} for lam in ((0,) if conservative else (0, 0.5, 1))]
    options += [{"name": "color_prototypes", "color_prototypes": True, "density": 0}]
    if stats is not None:
        options += [{"name": "train_center", "center": True, "density": 0}, {"name": "as_norm", "as_norm": True, "std_floor": 0.05, "density": 0}]
    out.mkdir(parents=True, exist_ok=False)
    report = {"checkpoint_sha256": manifest["checkpoint_sha256"], "epoch": manifest["epoch"],
              "pooling": manifest.get("pooling", "all"),
              "baseline_checkpoint_sha256": base_manifest["checkpoint_sha256"],
              "baseline_scope": "explicit incumbent checkpoint" if baseline_scores else "same checkpoint backend control; not proof against run03",
              "scores_manifest_sha256": sha256(scores/"scores_manifest.json"), "scores_sha256": manifest["scores"],
              "incumbent_fusion_sha256": sha256(incumbent), "selection": selection, "conservative": conservative,
              "cohort": stats_meta, "variants": {}, "unavailable": [] if stats else ["train_center", "as_norm"],
              "rule_questions": ["incumbent candidate-pool IDF", "all-query density correction"],
              "caution": "all rounds are previously used development data, never independent confirmation"}
    for opt in options:
        transformed = {ep: e | {"FP": density(e["FP"], opt.get("density", 0)), "NN": embedding_scores(e, opt, stats)} for ep, e in data.items()}
        for weight_mode in ("global", "N", "color"):
            name = opt["name"]+"_"+weight_mode
            rules = {k: fit_weights([transformed[ep] for ep in selection[k]], weight_mode) for k in selection}
            predictions = {ep: fuse(e["FP"], e["NN"], e["N"], e["color"], rules[ep[:2]]) for ep, e in transformed.items()}
            result = {"options": opt, "weight_mode": weight_mode, "rules": rules,
                      "episodes": {ep: summary(data[ep], s) for ep, s in predictions.items()}, "selection": {}}
            for kind in selection:
                eps = list(selection[kind])
                b = np.concatenate([weighted5(ranks(base[ep], data[ep]["a"])) for ep in eps])
                c = np.concatenate([weighted5(ranks(predictions[ep], data[ep]["a"])) for ep in eps])
                groups = np.concatenate([data[ep]["group"] for ep in eps])
                result["selection"][kind] = paired_bootstrap(b, c, groups)
                result["selection"][kind]["wtop5"] = float(c.mean())
                rr = np.concatenate([ranks(predictions[ep], data[ep]["a"]) for ep in eps])
                ns = np.concatenate([data[ep]["N"] for ep in eps])
                colors = np.concatenate([data[ep]["color"] for ep in eps])
                result["selection"][kind]["top1"] = float((rr == 1).mean())
                result["selection"][kind]["by_N"] = {str(n): paired_bootstrap(b[ns == n], c[ns == n], groups[ns == n]) | {"wtop5": float(c[ns == n].mean())} for n in np.unique(ns)}
                result["selection"][kind]["by_color"] = {str(col): paired_bootstrap(b[colors == col], c[colors == col], groups[colors == col]) | {"n": int((colors == col).sum()), "wtop5": float(c[colors == col].mean())} for col in np.unique(colors)}
            with (out/f"paired_{name}.jsonl").open("x") as f:
                for ep in EPISODES:
                    b, c = weighted5(ranks(base[ep], data[ep]["a"])), weighted5(ranks(predictions[ep], data[ep]["a"]))
                    for i, qid in enumerate(data[ep]["qids"]):
                        f.write(json.dumps({"episode": ep, "question_id": str(qid), "original_player": str(data[ep]["group"][i]),
                                 "N": int(data[ep]["N"][i]), "color": str(data[ep]["color"][i]),
                                 "base": float(b[i]), "candidate": float(c[i]), "delta": float(c[i]-b[i])})+"\n")
            result["adoption"] = "NOT_PASSED_DELTA_GATE" if result["selection"]["v2"]["delta"] < 0.005 else "REQUIRES_ARCFACE_CONTROL_AND_STABILITY_REVIEW"
            report["variants"][name] = result
    winner = max(report["variants"], key=lambda n: report["variants"][n]["selection"]["v2"]["wtop5"])
    report["research_candidate"] = winner
    write_json(out/"report.json", report)
    write_json(out/"fusion.json", {"recipe": report["variants"][winner], "conservative": conservative,
               "pooling": manifest.get("pooling", "all"),
               "checkpoint": manifest["checkpoint"], "checkpoint_sha256": manifest["checkpoint_sha256"],
               "epoch": manifest["epoch"], "scores_sha256": manifest["scores"],
               "scores_manifest_sha256": sha256(scores/"scores_manifest.json"),
               "train_stats": str(Path(train_stats).resolve()) if train_stats else None,
               "train_stats_sha256": sha256(train_stats) if train_stats else None})
    return report

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("sup", "scores", "out", "incumbent"):
        p.add_argument("--"+arg, required=True)
    p.add_argument("--train-stats"); p.add_argument("--conservative", action="store_true")
    p.add_argument("--baseline-scores")
    p.add_argument("--select-v2", default=",".join(SELECTION["v2"]))
    p.add_argument("--select-v1", default=",".join(SELECTION["v1"]))
    a = p.parse_args()
    r = run(a.sup, a.scores, a.out, a.incumbent, a.train_stats, a.conservative,
            {"v2": a.select_v2.split(","), "v1": a.select_v1.split(",")}, a.baseline_scores)
    print(json.dumps({"candidate": r["research_candidate"], "unavailable": r["unavailable"]}))
