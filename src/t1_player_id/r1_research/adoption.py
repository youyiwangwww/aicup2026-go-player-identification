"""Adoption gate from fused paired rows, never encoder-only scores or Public tuning."""
import argparse
import json
from pathlib import Path
import numpy as np
from .backend import paired_bootstrap
from .contracts import write_json, SELECTION

def compare(candidate, control, out):
    paths = [Path(candidate), Path(control)]
    reports = [json.loads(p.read_text()) for p in paths]
    if reports[0]["baseline_checkpoint_sha256"] != reports[1]["baseline_checkpoint_sha256"]:
        raise ValueError("candidate/control do not share incumbent checkpoint")
    if any(r["baseline_scope"] != "explicit incumbent checkpoint" for r in reports):
        raise ValueError("explicit incumbent evaluation required")
    rows = []
    for p, r in zip(paths, reports):
        with (p.parent/f"paired_{r['research_candidate']}.jsonl").open() as f:
            rows.append({(x["episode"], x["question_id"]): x for x in map(json.loads, f)})
    if rows[0].keys() != rows[1].keys():
        raise ValueError("question sets differ")
    for k in rows[0]:
        a, b = rows[0][k], rows[1][k]
        if a["original_player"] != b["original_player"] or abs(a["base"]-b["base"]) > 1e-9:
            raise ValueError("unpaired original player/incumbent score")
    result = {"status": "REVIEW_REQUIRED", "comparisons": {}}
    for kind, eps in SELECTION.items():
        keys = [k for k in rows[0] if k[0] in eps]
        a, b = [np.array([r[k]["candidate"] for k in keys]) for r in rows]
        base = np.array([rows[0][k]["base"] for k in keys])
        group = np.array([rows[0][k]["original_player"] for k in keys])
        result["comparisons"][kind] = {"vs_incumbent": paired_bootstrap(base, a, group), "vs_arcface": paired_bootstrap(b, a, group)}
    v2 = result["comparisons"]["v2"]
    if v2["vs_incumbent"]["delta"] < 0.005:
        result["status"] = "NOT_PASSED_MAINLINE_DELTA_0.005"
    elif v2["vs_arcface"]["delta"] <= 0:
        result["status"] = "NOT_PASSED_ARCFACE_CONTROL"
    result["remaining_review"] = ["verify same encoder start and exposure/steps from training config/logs", "N=1/2, pure-white, V1 degradation", "across-episode stability", "single seed remains exploratory; no automatic promotion"]
    write_json(out, result)
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("candidate", "control", "out"): p.add_argument("--"+name, required=True)
    a = p.parse_args(); print(json.dumps(compare(a.candidate, a.control, a.out), indent=2))
