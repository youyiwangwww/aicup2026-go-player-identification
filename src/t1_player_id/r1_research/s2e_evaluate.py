"""Frozen-alpha paired S2e evaluation; never fits weights or produces submissions."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from .s2e_h200 import assets, inspect_inputs, gpu_check
from .contracts import EPISODES, SELECTION, sha256, verify_hash, write_json, ranks, weighted5
from .backend import density, fuse, paired_bootstrap
from .dump_scores import export
from .train_seq import resolve_pointer, validate_resume_config


def compare(base, target, groups, repeats=10000):
    def metric(a, b):
        return paired_bootstrap(a.astype(float), b.astype(float), groups, repeats=repeats) | {"all":float(a.mean()), "target":float(b.mean())}
    return {"questions":len(base), "players":len(np.unique(groups)),
            "wtop5":metric(weighted5(base), weighted5(target)), "top1":metric(base == 1, target == 1)}


def evaluate(a):
    repo, sup, real, splits = assets(a.repo, a.sup, a.real, a.split_dir)
    inputs = inspect_inputs(repo, sup, real, splits)
    run = Path(a.run).resolve()
    target = Path(resolve_pointer(str(run), "best"))
    tc = torch.load(target, map_location="cpu", weights_only=False)
    if tc["cfg"].get("pooling") != "target": raise ValueError("target pooling checkpoint required")
    trained = json.loads((run/"inputs.json").read_text())
    verify_hash(run/"inputs.json", tc["cfg"]["input_manifest_sha256"])
    if trained["inputs"] != inputs["inputs"]: raise ValueError("training/eval input provenance differs")
    validate_resume_config(tc["cfg"], tc["cfg"] | inputs["recipe"])
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    lock = sup/"gpu.lock"
    with lock.open("x") as f: f.write("S2e evaluation")
    try:
        gpu = gpu_check()
        for name, cp in (("all",inputs["baseline_checkpoint"]), ("target",target)):
            export(sup, cp, out/name, "cuda", a.batch)
    finally:
        lock.unlink()
    frozen_path = real/"reproduction_fusion_fp2.json"
    frozen = json.loads(frozen_path.read_text())
    per_question = []
    report = {"status":"COMPLETE_LOCAL_DEVELOPMENT_EVALUATION", "inputs":inputs,
              "target_checkpoint_sha256":sha256(target), "baseline_checkpoint_sha256":inputs["baseline_checkpoint_sha256"],
              "fusion_sha256":sha256(frozen_path), "frozen_alpha":"V1 plain / V2 csls, no refit",
              "bootstrap":{"repeats":10000,"seed":20261114,"unit":"original player","ci":"percentile paired cluster 95%"},
              "caution":"Previously used development episodes, not independent confirmation. No official gain claim.",
              "rule_questions":["candidate-pool IDF remains in fp2", "original V2 uses all-query density"],
              "modes":{}, "gpu":gpu, "target_epoch":tc.get("epoch")}
    rows = {}
    for ep in EPISODES:
        b, t = [dict(np.load(out/n/f"scores_{ep}.npz")) for n in ("all","target")]
        fp = dict(np.load(real/"fingerprint_scores"/f"scores_{ep}.npz"))
        for k in ("qids", "pids"):
            if not np.array_equal(b[k],t[k]) or not np.array_equal(b[k],fp[k]): raise ValueError("unaligned question/candidate IDs")
        directory = sup/"sims"/ep
        sources = {r["player_id"]:r["orig_player"] for r in map(json.loads,(directory/"candidate_sources.jsonl").read_text().splitlines())}
        answers = {r["question_id"]:r for r in map(json.loads,(directory/"answer_key.jsonl").read_text().splitlines())}
        ns = np.array([answers[q]["num_games"] for q in b["qids"]])
        colors = np.array(["mix" if len(set(answers[q]["colors"]))>1 else answers[q]["colors"][0] for q in b["qids"]])
        groups = np.array([sources[answers[q]["answer"]] for q in b["qids"]])
        pos = {p:i for i,p in enumerate(b["pids"])}
        truth = np.array([pos[answers[q]["answer"]] for q in b["qids"]])
        variant = "plain" if ep.startswith("v1") else "csls"
        rule = {"global":0., "by_N":frozen[ep[:2]][variant]["alpha_by_N"]}
        for mode in ("original_density", "no_query_density"):
            lam = float(mode == "original_density" and ep.startswith("v2"))
            rr = [ranks(fuse(density(fp["scores"],lam,10), density(x["sim"],lam,10),ns,colors,rule), truth) for x in (b,t)]
            rows[mode,ep] = (rr,ns,colors,groups)
            for i,q in enumerate(b["qids"]):
                per_question.append(dict(mode=mode,episode=ep,question_id=str(q),original_player=str(groups[i]),N=int(ns[i]),color=str(colors[i]),
                                         all_rank=int(rr[0][i]),target_rank=int(rr[1][i]),delta=float(weighted5(rr[1][i])-weighted5(rr[0][i]))))
    for mode in ("original_density","no_query_density"):
        result = {"episodes":{ep:compare(rows[mode,ep][0][0], rows[mode,ep][0][1],rows[mode,ep][3]) for ep in EPISODES}}
        for kind, eps in SELECTION.items():
            br = np.concatenate([rows[mode,ep][0][0] for ep in eps]); tr = np.concatenate([rows[mode,ep][0][1] for ep in eps])
            ns,cs,gs = [np.concatenate([rows[mode,ep][j] for ep in eps]) for j in (1,2,3)]
            result[kind] = compare(br,tr,gs)
            result[kind]["by_N"] = {str(n):compare(br[ns==n],tr[ns==n],gs[ns==n]) for n in np.unique(ns)}
            result[kind]["by_color"] = {str(c):compare(br[cs==c],tr[cs==c],gs[cs==c]) for c in np.unique(cs)}
        result["adoption"] = "RESEARCH_CANDIDATE_REQUIRES_CONFIRMATION" if result["v2"]["wtop5"]["delta"] >= .005 and result["v1"]["wtop5"]["delta"] >= -.005 else "NOT_PASSED"
        result["N1_regression"] = result["v2"]["by_N"]["1"]["wtop5"]["delta"] < 0
        result["white_regression"] = result["v2"]["by_color"]["W"]["wtop5"]["delta"] < 0
        report["modes"][mode] = result
    logs = [json.loads(s) for s in (run/"log.jsonl").read_text().splitlines()]
    report["training"] = [r for r in logs if "epoch" in r]
    report["training_resources"] = {"synchronized_training_wall_seconds":sum(r["train_seconds"] for r in report["training"]),
                                    "peak_allocated_bytes":max(r["peak_memory_bytes"] for r in report["training"]),
                                    "selected_epoch_loss":next(r["loss"] for r in reversed(report["training"]) if r["epoch"] == tc["epoch"])}
    report["evaluation_seconds"] = time.perf_counter()-start
    report["score_manifests"] = {n:json.loads((out/n/"scores_manifest.json").read_text()) for n in ("all","target")}
    write_json(out/"report.json",report)
    with (out/"paired_questions.jsonl").open("x") as f:
        for r in per_question: f.write(json.dumps(r)+"\n")
    write_json(out/"artifacts.json", {str(p.relative_to(out)):sha256(p) for p in out.rglob("*") if p.is_file()})
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",default=str(Path(__file__).resolve().parents[3]))
    for k in ("sup","real","split-dir"): p.add_argument("--"+k)
    p.add_argument("--run",required=True); p.add_argument("--out",required=True); p.add_argument("--batch",type=int,default=128)
    evaluate(p.parse_args())
