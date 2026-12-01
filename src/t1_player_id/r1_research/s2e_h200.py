"""Fail-closed S2e launcher. No trained weights are ever used to initialize S2e."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch
from . import train_seq as TS
from .contracts import EPISODES, SELECTION, code_identity, sha256, verify_hash, write_json

RECIPE = dict(L=96, layers=6, d=256, epochs=12, batch=512, lr=.001,
              margin=.2, balance=.5, seed=42, canon=True, eval_every=2)
TRAIN_SHA = "a2e98a5184a323bb5fbee641452f1d0909efebfc1b2c87f1e760141269506cdf"
SIM_SHA = "53345661f71192e1df9f1127594bd1d7f05358312881bacd2ed76ca52c86c042"
BASE_SHA = "d687f5a13269d029564c1a363cb5f311ccdcf7b9c49bc393d23dc98815322598"
FUSION_SHA = "590856095a919f72b8b9edc59f4c8a70372546bc5c5f292d4f8e92e26a5a8f70"
SPLIT = "53f432cf4083259451251e1c477fc5ec1a9c60be32d34629485c914d820ea4ce"
DATA = "70327fa1a4ba07bcf3534ce8bbc0b18a5e8271a376b88058cdd3899a895221bf"
MOD = "src.t1_player_id.r1_research"


def tensor_hash(*modules):
    h = hashlib.sha256()
    for i, module in enumerate(modules):
        for key, tensor in sorted(module.state_dict().items()):
            t = tensor.detach().cpu().contiguous()
            h.update(f"{i}:{key}:{t.dtype}:{tuple(t.shape)}\n".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def initialization(pooling):
    # Exact original construction order: CPU Encoder, CPU Arc; .to(cuda) draws no RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        enc = TS.Enc(96, 256, 6, pooling=pooling)
        head = TS.Arc(6461, 256)
        return tensor_hash(enc, head)


def assets(repo, sup=None, real=None, split_dir=None):
    repo = Path(repo).resolve()
    sup = Path(sup).resolve() if sup else repo/"exp/t1/r1_research"
    real = Path(real).resolve() if real else repo/"exp/t1/r1_real_20261114"
    candidates = [Path(split_dir)] if split_dir else [repo/"data/splits/r1", repo.parent/"data/splits/r1"]
    splits = [p.resolve() for p in candidates if (p/"assignments.csv").is_file() and (p/"split_manifest.json").is_file()]
    if len(splits) != 1:
        raise ValueError("BLOCKED: supply --split-dir containing assignments.csv and split_manifest.json")
    return repo, sup, real, splits[0]


def inspect_inputs(repo, sup, real, split_dir):
    ledger = {}
    def record(path, expected=None):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"BLOCKED: required input missing: {path}")
        digest = sha256(path)
        if expected and digest != expected:
            raise ValueError(f"BLOCKED: input SHA mismatch: {path}")
        ledger[str(path.resolve())] = digest
        return path
    train = record(sup/"seq/train_L96.npz", TRAIN_SHA)
    record(sup/"seq/sims_L96.pkl", SIM_SHA)
    meta = json.loads(record(str(train)+".json").read_text())
    record(sup/"seq/sims_L96.pkl.json")
    if meta["split_hash"] != SPLIT or meta["data_hash"] != DATA or meta["partition"] != "train":
        raise ValueError("BLOCKED: train provenance changed")
    sm = json.loads(record(split_dir/"split_manifest.json").read_text())
    if sm["split_hash"] != SPLIT or sm["data_hash"] != DATA:
        raise ValueError("BLOCKED: split/data changed")
    ap = record(split_dir/"assignments.csv", meta["assignments_sha256"])
    parts, assigned = {}, {}
    h = hashlib.sha256(f"{sm['split_version']}\n".encode())
    with ap.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in sorted(rows, key=lambda r: (r["source"], int(r["row"]))):
        pid, part, key = r["player_id"], r["partition"], f"{r['source']}:{r['row']}"
        if key in assigned or pid in parts and parts[pid] != part:
            raise ValueError("BLOCKED: source/player split overlap")
        parts[pid] = part; assigned[key] = (pid, part)
        h.update(f"{r['source']}\t{r['row']}\t{r['game_id']}\t{pid}\t{part}\n".encode())
    del rows
    if h.hexdigest() != SPLIT:
        raise ValueError("BLOCKED: recomputed split hash differs")
    with np.load(train, allow_pickle=False) as z:
        if z["tok"].shape != (530230, 96) or len(z["players"]) != 6461 or not np.all(z["partition"] == "train"):
            raise ValueError("BLOCKED: wrong train shape/partition")
        players, ys, ids = z["players"], z["y"], z["game_id"]
        if len(np.unique(ids)) != len(ids) or len(np.unique(z["moves_hash"])) != len(ids):
            raise ValueError("BLOCKED: duplicate training source/moves")
        for key, y in zip(ids, ys):
            if assigned[str(key)] != (str(players[y]), "train"):
                raise ValueError("BLOCKED: train assignment mismatch")
    baseline = record(sup/"runs/run03_reproduction_20261114/ckpt_best.pt", BASE_SHA)
    ck = torch.load(baseline, map_location="cpu", weights_only=False)
    if ck["epoch"] != 12 or ck["cfg"].get("pooling", "all") != "all":
        raise ValueError("BLOCKED: wrong reproduction checkpoint")
    for k, v in RECIPE.items():
        if ck["cfg"][k] != v:
            raise ValueError(f"BLOCKED: baseline recipe differs: {k}")
    record(baseline.parent/"log.jsonl")
    record(repo/"docs/r1_research_20261114/real_evidence.json")
    record(real/"reproduction_fusion_fp2.json", FUSION_SHA)
    fp_meta = json.loads(record(real/"fingerprint_scores/manifest.json").read_text())
    reference = json.loads(record(repo/"docs/r1_research_20261114/s2e_reference_manifest.json").read_text())
    if sha256(real/"fingerprint_scores/manifest.json") != reference["fp2_manifest_sha256"]:
        raise ValueError("BLOCKED: fp2 manifest changed")
    audit = json.loads(record(real/"real_split_audit.json", reference["split_audit_sha256"]).read_text())
    if audit["train_cache_sha256"] != TRAIN_SHA:
        raise ValueError("BLOCKED: source/move audit cache differs")
    for ep in EPISODES:
        for name, digest in reference["sim_inputs"][ep].items():
            record(sup/"sims"/ep/name, digest)
        manifest = json.loads((sup/"sims"/ep/"manifest.json").read_text())
        if manifest["split_hash"] != SPLIT or set(manifest["partitions"]) != {"pilot", "validation"}:
            raise ValueError("BLOCKED: non-development simulation")
        refs = set()
        with (sup/"sims"/ep/"candidate_sources.jsonl").open() as f:
            for r in map(json.loads, f):
                if parts[r["orig_player"]] not in ("pilot", "validation"):
                    raise ValueError("BLOCKED: train/dev player overlap")
                for g in r["games"]:
                    key = f"{g['source']}:{g['row']}"
                    if key in refs or assigned[key] != (r["orig_player"], r["partition"]):
                        raise ValueError("BLOCKED: duplicate/invalid reference source")
                    refs.add(key)
        with (sup/"sims"/ep/"answer_key.jsonl").open() as f:
            queries = {f"{g['source']}:{g['row']}" for r in map(json.loads,f) for g in r["games"]}
        if refs & queries or any(assigned[q][1] not in ("pilot","validation") for q in queries):
            raise ValueError("BLOCKED: reference/query overlap or query source leakage")
        if audit["episodes"][ep]["source_overlap"] or audit["episodes"][ep]["full_moves_overlap"] or audit["episodes"][ep]["train_player_overlap"]:
            raise ValueError("BLOCKED: historical content/source isolation audit failed")
        for name in ("candidates.csv", "questions.csv"):
            if sha256(sup/"sims"/ep/name) != fp_meta[ep][name.split('.')[0]+"_sha256"]:
                raise ValueError("BLOCKED: fp2 question/candidate pool differs")
        record(real/"fingerprint_scores"/f"scores_{ep}.npz", fp_meta[ep]["sha256"])
    initial = initialization("target")
    if initial != reference["initial_encoder_arcface_sha256"] or initial != initialization("all"):
        raise ValueError("BLOCKED: container initialization differs from baseline seed/source reconstruction")
    return dict(inputs=ledger, split_hash=SPLIT, data_hash=DATA, initialization_sha256=initial,
                recipe=RECIPE | {"pooling": "target"}, code=code_identity(), selection=SELECTION,
                torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
                baseline_checkpoint=str(baseline), baseline_checkpoint_sha256=BASE_SHA,
                sup=str(sup), real=str(real), holdout_answers="NOT_READ")


def gpu_check():
    # Query before this fresh launcher creates a CUDA context. nvidia-smi can
    # report host PIDs while os.getpid() reports container PIDs; do not compare them.
    running = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], text=True).strip()
    if running:
        raise RuntimeError(f"BLOCKED: GPU compute processes already active: {running}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BLOCKED: CUDA/BF16 required")
    name = torch.cuda.get_device_name()
    free, total = torch.cuda.mem_get_info()
    if "H200" not in name or free < 8*2**30:
        raise RuntimeError(f"BLOCKED: H200 with >=8 GiB free required; found {name}, free={free}")
    quotas = {}
    for fn in ("cpu.max", "memory.max"):
        p = Path("/sys/fs/cgroup")/fn
        quotas[fn] = p.read_text().strip() if p.is_file() else "UNKNOWN"
    return dict(name=name, free_bytes=free, total_bytes=total, bf16=True, cgroup=quotas,
                cpu_count=os.cpu_count(), ram_bytes=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES"))


def training_command(sup, name, manifest, resume=False, bench=0):
    cmd = [sys.executable, "-m", MOD+".train_seq", str(sup), "--name", name,
           "--pooling", "target", "--immutable-checkpoints", "--input-manifest", str(manifest)]
    for k, v in RECIPE.items():
        cmd += ["--"+k.replace("_", "-")] + ([] if v is True else [str(v)])
    if resume: cmd += ["--resume"]
    if bench: cmd += ["--bench", str(bench)]
    return cmd


def launch(a):
    repo, sup, real, splits = assets(a.repo, a.sup, a.real, a.split_dir)
    if not sup.is_dir():
        raise FileNotFoundError(f"BLOCKED: real support directory missing: {sup}")
    if not a.name or Path(a.name).name != a.name or a.name.startswith("."):
        raise ValueError("plain new run name required")
    # Shared exclusive lock also respected by existing R1 train_sets launcher.
    lock = sup/"gpu.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        info = inspect_inputs(repo, sup, real, splits)
        info["gpu"] = gpu_check()
        run = sup/"runs"/a.name
        if a.resume:
            old = json.loads((run/"inputs.json").read_text())
            for k in ("inputs", "recipe", "code", "initialization_sha256"):
                if old[k] != info[k]: raise ValueError(f"BLOCKED: resume input/config changed: {k}")
            TS.resolve_pointer(str(run), "resume")
            manifest = run/"inputs.json"
        else:
            if run.exists(): raise FileExistsError(f"BLOCKED: run already exists: {run}")
            receipt = sup/"runs"/(a.name+"_preflight")
            receipt.mkdir(parents=True, exist_ok=False)
            manifest = receipt/"inputs.json"
            write_json(manifest, info)
            with (receipt/"benchmark.log").open("x") as f:
                subprocess.run(training_command(sup, a.name+"_benchmark", manifest, bench=20), cwd=repo, stdout=f, stderr=subprocess.STDOUT, check=True)
            write_json(receipt/"benchmark_artifacts.json", {str(p):sha256(p) for directory in (receipt,sup/"runs"/(a.name+"_benchmark")) for p in directory.iterdir() if p.is_file()})
            # Trainer exclusively creates the new directory. No benchmark weights reused.
        started = time.time()
        log_dir = run if a.resume else manifest.parent
        with (log_dir/f"launch_{time.time_ns()}.log").open("x") as f:
            subprocess.run(training_command(sup, a.name, manifest, a.resume), cwd=repo, stdout=f, stderr=subprocess.STDOUT, check=True)
        write_json(run/f"artifacts_{time.time_ns()}.json", {"wall_seconds":time.time()-started,
                   "files":{p.name:sha256(p) for p in sorted(run.iterdir()) if p.is_file()}})
    finally:
        lock.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("inspect", "train"))
    p.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    p.add_argument("--sup"); p.add_argument("--real"); p.add_argument("--split-dir")
    p.add_argument("--name"); p.add_argument("--resume", action="store_true"); p.add_argument("--out")
    a = p.parse_args()
    if a.action == "train": launch(a)
    else:
        result = inspect_inputs(*assets(a.repo, a.sup, a.real, a.split_dir))
        if a.out: write_json(a.out, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
