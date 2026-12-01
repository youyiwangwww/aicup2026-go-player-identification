"""Read-only, frozen-alpha 2x2 interaction analysis on approved development sims."""
import argparse
import csv
import json
import platform
import resource
import subprocess
import time
from pathlib import Path

import numpy as np

from .backend import density, fuse
from .contracts import EPISODES, SELECTION, code_identity, git_command, ranks, sha256, verify_hash, weighted5, write_json

CELLS = ("A", "B", "C", "D")
CONTRASTS = {
    "density_on_arc": (-1, 1, 0, 0),
    "density_on_s2d": (0, 0, -1, 1),
    "s2d_at_l05": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
    "s2d_at_l1": (-1, 0, 1, 0),
    "D_minus_A": (-1, 0, 0, 1),
}
TRANSITIONS = (("A", "B"), ("C", "D"), ("B", "D"), ("A", "C"), ("A", "D"))


def aligned(arc, s2d, fp):
    for key in ("pids", "qids"):
        if not np.array_equal(arc[key], s2d[key]) or not np.array_equal(arc[key], fp[key]):
            raise ValueError(f"BLOCKED: {key} alignment mismatch")
    if arc["sim"].shape != s2d["sim"].shape or arc["sim"].shape != fp["scores"].shape:
        raise ValueError("BLOCKED: matrix shapes differ")
    if len(np.unique(arc["pids"])) != len(arc["pids"]) or len(np.unique(arc["qids"])) != len(arc["qids"]):
        raise ValueError("BLOCKED: duplicate candidate/question IDs")


def fixed_cells(fp, arc, s2d, ns, colors, rule):
    # Density is always computed over the entire episode, before any subgroup mask.
    out = {}
    for cell, nn, lam in (("A", arc, 1), ("B", arc, .5), ("C", s2d, 1), ("D", s2d, .5)):
        out[cell] = fuse(density(fp, lam, 10), density(nn, lam, 10), ns, colors, rule)
    return out


def cluster_summary(r, groups, repeats=10000, seed=20261114):
    """Joint cluster resamples for all cells and direct per-question contrasts."""
    r, groups = np.asarray(r), np.asarray(groups)
    if r.ndim != 2 or r.shape[1] != 4 or len(groups) != len(r):
        raise ValueError("paired N x 4 ranks and original-player groups required")
    if len(r) == 0:
        return {"questions": 0, "players": 0, "status": "N/A"}
    if repeats < 2 or not np.isfinite(r).all() or (r < 1).any():
        raise ValueError("invalid ranks or bootstrap count")
    w = weighted5(r)
    t = (r == 1).astype(float)
    coeff = np.array(list(CONTRASTS.values()), dtype=float).T
    values = np.concatenate([w, w @ coeff, t, t @ coeff], axis=1)
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.stack([np.bincount(inverse, weights=values[:, i]) for i in range(values.shape[1])], axis=1)
    rng = np.random.default_rng(seed)
    boot = np.empty((repeats, values.shape[1]))
    for start in range(0, repeats, 64):
        draw = rng.integers(len(unique), size=(min(64, repeats-start), len(unique)))
        boot[start:start+len(draw)] = sums[draw].sum(1)/counts[draw].sum(1)[:, None]
    low, high = np.quantile(boot, [.025, .975], axis=0)
    point = values.mean(0)
    names = list(CELLS)+list(CONTRASTS)
    result = {"questions": len(r), "players": len(unique), "status": "OK"}
    for metric, offset in (("wtop5", 0), ("top1", len(names))):
        result[metric] = {name: {"point": float(point[offset+i]), "ci95": [float(low[offset+i]), float(high[offset+i])]} for i, name in enumerate(names)}
    return result


def error_analysis(r, standalone):
    r = np.asarray(r)
    result = {"questions": len(r), "intersections": {}, "both_wrong": {}, "rank_transitions": {}}
    for name, limit in (("top1", 1), ("top5", 5)):
        hit = r <= limit
        codes = hit @ np.array([8, 4, 2, 1])
        result["intersections"][name] = {format(i, "04b"): int((codes == i).sum()) for i in range(16)}
        result["both_wrong"][name] = {}
        for variant, (nn, fp) in standalone.items():
            mask = (np.asarray(nn) > limit) & (np.asarray(fp) > limit)
            d = hit[:, 3]
            result["both_wrong"][name][variant] = {
                "both_wrong": int(mask.sum()),
                "correct_by_cell": {c: int((mask & hit[:, i]).sum()) for i, c in enumerate(CELLS)},
                "D_correct_A_wrong": int((mask & d & ~hit[:, 0]).sum()),
                "D_correct_B_wrong": int((mask & d & ~hit[:, 1]).sum()),
                "D_only_correct": int((mask & d & ~hit[:, :3].any(1)).sum()),
            }
    for before, after in TRANSITIONS:
        a, b = r[:, CELLS.index(before)], r[:, CELLS.index(after)]
        matrix = np.zeros((6, 6), dtype=int)
        np.add.at(matrix, (np.minimum(a, 6)-1, np.minimum(b, 6)-1), 1)
        shift = a-b
        result["rank_transitions"][before+"->"+after] = {
            "rank_bins": ["1", "2", "3", "4", "5", ">5"], "matrix": matrix.tolist(),
            "improved": int((shift > 0).sum()), "worsened": int((shift < 0).sum()), "unchanged": int((shift == 0).sum()),
            "mean_rank_improvement": float(shift.mean()) if len(r) else None,
            "median_rank_improvement": float(np.median(shift)) if len(r) else None,
            "top1_gained": int(((a > 1) & (b == 1)).sum()), "top1_lost": int(((a == 1) & (b > 1)).sum()),
            "top5_gained": int(((a > 5) & (b <= 5)).sum()), "top5_lost": int(((a <= 5) & (b > 5)).sum()),
        }
    return result


def validate_assets(root, out):
    real = root/"exp/t1/r1_real_20261114"
    sup = root/"exp/t1/r1_research"
    evidence_path = root/"docs/r1_research_20261114/real_evidence.json"
    evidence = json.loads(evidence_path.read_text())
    assets = {}
    def pin(path, expected=None):
        path = Path(path)
        actual = verify_hash(path, expected) if expected else sha256(path)
        assets[str(path.resolve())] = actual
        return actual
    pin(evidence_path)
    policy = root/"docs/r1_research_20261114/S2D_DENSITY_INTERACTION_POLICY.json"
    pin(policy)
    for name in ("backend.py", "contracts.py", "fingerprint.py", "fusion.py", "train_seq.py", "dump_scores.py", "prep_seq.py"):
        pin(root/"src/t1_player_id/r1_research"/name, evidence["code"]["python_sources_sha256"][name])
    protected = subprocess.check_output(git_command("diff", "--name-only", "326340b631ec4a7a0d569e09ee5d71b24d778a2f", "--", "src/common", "src/t2_strength", "src/t1_player_id/r2_support"), text=True)
    if protected.strip(): raise ValueError("BLOCKED: protected source differs from PR basis")
    fusion_path = real/"reproduction_fusion_fp2.json"
    pin(fusion_path, evidence["fusion_sha256"][str(fusion_path.relative_to(root))])
    fusion = json.loads(fusion_path.read_text())
    rules = {kind: {"global": 0., "by_N": fusion[kind][variant]["alpha_by_N"].copy(), "color_delta": {}} for kind, variant in (("v1", "plain"), ("v2", "csls"))}
    cfgs, manifests = {}, {}
    for mode in ("arcface", "s2d"):
        config = real/(mode+"_control_run")/"config.json"
        pin(config); cfgs[mode] = json.loads(config.read_text())
        mf = real/(mode+"_step200_scores")/"scores_manifest.json"
        pin(mf, evidence["score_manifests"][str(mf.relative_to(root))]["sha256"])
        manifests[mode] = json.loads(mf.read_text())
        if manifests[mode]["step"] != 200 or set(manifests[mode]["scores"]) != set(EPISODES):
            raise ValueError("BLOCKED: require both complete step200 score exports")
        pin(manifests[mode]["checkpoint"], manifests[mode]["checkpoint_sha256"])
        original_fusion = real/(mode+"_step200_fusion.json")
        pin(original_fusion, evidence["fusion_sha256"][str(original_fusion.relative_to(root))])
        for ep, expected in manifests[mode]["scores"].items(): pin(mf.parent/f"scores_{ep}.npz", expected)
    for key in ("init_sha256", "train_cache_sha256", "split_hash", "data_hash", "steps", "players", "seed", "accum", "microbatch", "lr", "freeze_steps", "hard_probability"):
        if cfgs["arcface"][key] != cfgs["s2d"][key]: raise ValueError(f"BLOCKED: training provenance mismatch: {key}")
    for key in ("L", "d", "layers", "canon"):
        if cfgs["arcface"]["encoder_cfg"][key] != cfgs["s2d"]["encoder_cfg"][key]: raise ValueError("BLOCKED: encoder architecture mismatch")
    pin(cfgs["arcface"]["init"], cfgs["arcface"]["init_sha256"])
    split = root/"data/splits/r1/split_manifest.json"
    pin(split)
    split_meta = json.loads(split.read_text())
    if split_meta["split_hash"] != cfgs["arcface"]["split_hash"] or split_meta["data_hash"] != cfgs["arcface"]["data_hash"]:
        raise ValueError("BLOCKED: official split/data identity mismatch")
    pin(evidence["initial"]["encoder_checkpoint"], evidence["initial"]["encoder_checkpoint_sha256"])
    if cfgs["arcface"]["init_sha256"] != evidence["initial"]["sha256"]: raise ValueError("BLOCKED: encoder origin differs from verified reproduction")
    sims_path = sup/"seq/sims_L96.pkl"
    if manifests["arcface"]["sims_cache_sha256"] != manifests["s2d"]["sims_cache_sha256"]: raise ValueError("BLOCKED: simulations differ")
    pin(sims_path, manifests["arcface"]["sims_cache_sha256"])
    fp_manifest_path = real/"fingerprint_scores/manifest.json"
    pin(fp_manifest_path); fp_manifest = json.loads(fp_manifest_path.read_text())
    prior_assets = json.loads((real/"asset_inventory.json").read_text())["assets"]
    for ep in EPISODES:
        d = sup/"sims"/ep
        expected = json.loads((root/"docs/r1_handover_20261114/sims_manifests"/f"{ep}.json").read_text())
        meta = json.loads((d/"manifest.json").read_text())
        if set(meta["partitions"]) != {"pilot", "validation"} or meta["split_hash"] != cfgs["arcface"]["split_hash"]: raise ValueError("BLOCKED: non-development source")
        for fn, digest in expected["files"].items(): pin(d/fn, digest)
        pin(d/"candidate_sources.jsonl", prior_assets[str((d/"candidate_sources.jsonl").resolve())]["sha256"])
        pin(real/"fingerprint_scores"/f"scores_{ep}.npz", fp_manifest[ep]["sha256"])
        pin(d/"questions.csv", fp_manifest[ep]["questions_sha256"])
        pin(d/"candidates.csv", fp_manifest[ep]["candidates_sha256"])
    frozen = {"rules": rules, "source_fusion_sha256": sha256(fusion_path), "k": 10, "search_alpha": False,
              "same_alpha_all_four_cells": True, "policy_sha256": sha256(policy)}
    write_json(out/"frozen_fusion.json", frozen)
    info = {"assets": assets, "checkpoint_manifests": manifests, "training_configs": cfgs,
            "code": code_identity(), "frozen_fusion": frozen, "split_hash": cfgs["arcface"]["split_hash"], "data_hash": cfgs["arcface"]["data_hash"]}
    write_json(out/"asset_lock.json", info)
    return info


def read_episode(root, ep):
    if ep not in EPISODES: raise ValueError("forbidden episode")
    real, d = root/"exp/t1/r1_real_20261114", root/"exp/t1/r1_research/sims"/ep
    def nn(mode):
        with np.load(real/(mode+"_step200_scores")/f"scores_{ep}.npz", allow_pickle=False) as z:
            return {k: z[k] for k in ("sim", "pids", "qids")}
    a, s = nn("arcface"), nn("s2d")
    with np.load(real/"fingerprint_scores"/f"scores_{ep}.npz", allow_pickle=False) as z: fp = {k: z[k] for k in ("scores", "pids", "qids")}
    aligned(a, s, fp)
    with (d/"questions.csv").open(newline="", encoding="utf-8") as f: qs = list(csv.DictReader(f))
    if [r["question_id"] for r in qs] != list(a["qids"]): raise ValueError("BLOCKED: question metadata order differs")
    with (d/"candidates.csv").open(newline="", encoding="utf-8") as f: pool = sorted({r["player_id"] for r in csv.DictReader(f)})
    if pool != list(a["pids"]): raise ValueError("BLOCKED: candidate pool differs")
    with (d/"answer_key.jsonl").open() as f: answer_rows = list(map(json.loads, f))
    with (d/"candidate_sources.jsonl").open() as f: source_rows = list(map(json.loads, f))
    answers = {r["question_id"]: r for r in answer_rows}
    sources = {r["player_id"]: r for r in source_rows}
    if len(answers) != len(answer_rows) or len(sources) != len(source_rows) or set(sources) != set(pool):
        raise ValueError("BLOCKED: duplicated or unmatched answer/source IDs")
    if any(r["partition"] not in ("pilot", "validation") for r in sources.values()): raise ValueError("BLOCKED: source partition outside development")
    if set(answers) != set(a["qids"]): raise ValueError("BLOCKED: answer universe differs")
    pos = {p: i for i, p in enumerate(a["pids"])}
    ns, colors, target, groups = [], [], [], []
    for q in qs:
        answer = answers[q["question_id"]]
        n = int(q["num_games"]); cs = [q[f"color_{i}"] for i in range(1, n+1)]
        if n != answer["num_games"] or cs != answer["colors"]: raise ValueError("BLOCKED: N/color metadata differs")
        ns.append(n); colors.append("mix" if len(set(cs)) > 1 else cs[0]); target.append(pos[answer["answer"]]); groups.append(sources[answer["answer"]]["orig_player"])
    return {"arc": a["sim"], "s2d": s["sim"], "fp": fp["scores"], "qids": a["qids"], "pids": a["pids"],
            "N": np.array(ns), "color": np.array(colors), "answer": np.array(target), "group": np.array(groups)}


def run(root, out, repeats=10000, seed=20261114):
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    wall, cpu = time.perf_counter(), time.process_time()
    locked = validate_assets(root, out)
    records, r_all, standalone_all = [], [], {v: ([], []) for v in ("raw", "density_l1", "density_l05")}
    per_ep = {}
    for ep in EPISODES:
        e = read_episode(root, ep)
        scores = fixed_cells(e["fp"], e["arc"], e["s2d"], e["N"], e["color"], locked["frozen_fusion"]["rules"][ep[:2]])
        r = np.stack([ranks(scores[c], e["answer"]) for c in CELLS], axis=1)
        standalone = {}
        for v, lam in (("raw", 0), ("density_l1", 1), ("density_l05", .5)):
            standalone[v] = (ranks(density(e["arc"], lam, 10), e["answer"]), ranks(density(e["fp"], lam, 10), e["answer"]))
            standalone_all[v][0].extend(standalone[v][0]); standalone_all[v][1].extend(standalone[v][1])
        output = out/f"scores_{ep}.npz"
        np.savez(output, **{c: scores[c] for c in CELLS}, ranks=r, answer=e["answer"], qids=e["qids"], pids=e["pids"])
        for i, q in enumerate(e["qids"]):
            records.append({"episode": ep, "question_id": str(q), "original_player": str(e["group"][i]),
                            "N": int(e["N"][i]), "color": str(e["color"][i]), "role": "selection" if ep in SELECTION[ep[:2]] else "reused_development_diagnostic"})
        r_all.append(r)
        per_ep[ep] = cluster_summary(r, e["group"], repeats, seed)
        print(json.dumps({"episode": ep, "wtop5": {c: per_ep[ep]["wtop5"][c]["point"] for c in CELLS}}), flush=True)
    r = np.concatenate(r_all)
    groups = np.array([x["original_player"] for x in records]); eps = np.array([x["episode"] for x in records])
    ns = np.array([x["N"] for x in records]); colors = np.array([x["color"] for x in records])
    scopes = {}
    for kind in ("v1", "v2"):
        scopes[kind+"_selection"] = np.isin(eps, SELECTION[kind])
        scopes[kind+"_all_reused_development"] = np.array([e.startswith(kind) for e in eps])
        scopes[kind+"_diagnostics"] = scopes[kind+"_all_reused_development"] & ~scopes[kind+"_selection"]
        for n in ((5, 10, 15, 20) if kind == "v1" else (1, 2, 3, 5)):
            scopes[kind+f"_selection_N{n}"] = scopes[kind+"_selection"] & (ns == n)
        for color in ("B", "W", "mix"):
            scopes[kind+"_selection_"+color] = scopes[kind+"_selection"] & (colors == color)
    scopes["v2_selection_N1_W"] = scopes["v2_selection"] & (ns == 1) & (colors == "W")
    summaries, errors = {}, {}
    for name, mask in scopes.items():
        summaries[name] = cluster_summary(r[mask], groups[mask], repeats, seed)
        stand = {v: (np.array(x)[mask], np.array(y)[mask]) for v, (x, y) in standalone_all.items()}
        errors[name] = error_analysis(r[mask], stand)
    with (out/"paired_questions.csv").open("x", newline="", encoding="utf-8") as f:
        fields = ["episode", "question_id", "original_player", "N", "color", "role"]+[f"{c}_{k}" for c in CELLS for k in ("rank", "wtop5", "top1")]+list(CONTRASTS)+[f"{v}_{model}_rank" for v in standalone_all for model in ("arc", "fp")]
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        w = weighted5(r)
        for i, row in enumerate(records):
            for j, c in enumerate(CELLS): row.update({f"{c}_rank": int(r[i, j]), f"{c}_wtop5": float(w[i, j]), f"{c}_top1": int(r[i, j] == 1)})
            row.update({name: float(w[i] @ np.array(coeff)) for name, coeff in CONTRASTS.items()})
            for v, (x, y) in standalone_all.items(): row.update({f"{v}_arc_rank": int(x[i]), f"{v}_fp_rank": int(y[i])})
            writer.writerow(row)
    # No writes to any checkpoint, input scores, questions or frozen alpha source.
    for path, expected in locked["assets"].items(): verify_hash(path, expected)
    main = summaries["v2_selection"]["wtop5"]; v1 = summaries["v1_selection"]["wtop5"]
    primary = ("s2d_at_l05", "density_on_s2d")
    candidate = all(main[k]["point"] >= .005 for k in primary) and all(v1[k]["point"] >= -.005 for k in primary)
    recommend = candidate and all(main[k]["ci95"][0] > 0 for k in primary) and all(v1[k]["ci95"][0] >= -.005 for k in primary)
    result = {"status": "COMPLETE", "frozen_fusion": locked["frozen_fusion"], "episodes": per_ep, "summaries": summaries,
              "errors": errors, "bootstrap": {"repeats": repeats, "seed": seed, "unit": "original player across episodes", "ci": "percentile 95%", "density_recomputed": False},
              "decision": {"research_candidate_point_gate": candidate, "recommend_long_training": recommend,
                           "interaction_positive_beyond_uncertainty": main["interaction"]["point"] > 0 and main["interaction"]["ci95"][0] > 0,
                           "official_upgrade": False, "official_rules": "query-wide density remains unresolved"},
              "cost": {"wall_seconds": time.perf_counter()-wall, "cpu_seconds": time.process_time()-cpu, "max_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, "platform": platform.platform(), "gpu_used": False, "training_steps": 0},
              "inputs_unchanged": True, "output_scores_sha256": {p.name: sha256(p) for p in out.glob("scores_*.npz")},
              "paired_csv_sha256": sha256(out/"paired_questions.csv")}
    write_json(out/"results.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--root", default="."); p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=10000); p.add_argument("--seed", type=int, default=20261114)
    a = p.parse_args(); result = run(a.root, a.out, a.repeats, a.seed)
    print(json.dumps({"status": result["status"], "decision": result["decision"], "v2": result["summaries"]["v2_selection"]["wtop5"]}, indent=2))
