import csv
import hashlib
import json
from pathlib import Path
import subprocess
import os
import re
import numpy as np

SELECTION = {"v2": ("v2_e0", "v2_e1", "v2_e2"), "v1": ("v1_e0", "v1_e1")}
EPISODES = tuple(f"v{v}_e{i}" for v, count in ((1, 3), (2, 5)) for i in range(count))
HEADER = ["question_id"] + [f"top_{i}" for i in range(1, 6)]

def code_identity():
    commit = subprocess.check_output(git_command("rev-parse", "HEAD"), text=True).strip()
    return {"git_commit": commit, "python_sources_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}

def git_command(*args):
    # Windows-created worktrees have a Windows absolute gitdir, invalid to WSL Git.
    # Translate only the explicit metadata path; no repository configuration writes.
    root = Path(__file__).resolve().parents[3]
    pointer = root/".git"
    if os.name != "nt" and pointer.is_file():
        directory = pointer.read_text().strip().removeprefix("gitdir: ")
        if re.match(r"^[A-Za-z]:[/\\]", directory):
            directory = "/mnt/"+directory[0].lower()+directory[2:].replace("\\", "/")
            return ["git", "--git-dir="+directory, "--work-tree="+str(root), *args]
    return ["git", "-C", str(root), *args]

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def write_json(path, obj):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)

def finite_scores(scores):
    scores = np.asarray(scores)
    if scores.ndim != 2 or min(scores.shape) == 0 or not np.isfinite(scores).all():
        raise ValueError("nonempty finite 2D scores required")
    return scores

def stable_order(scores):
    return np.argsort(-finite_scores(scores), axis=1, kind="stable")

def ranks(scores, answers):
    order, answers = stable_order(scores), np.asarray(answers)
    if answers.shape != (len(order),) or not np.issubdtype(answers.dtype, np.integer):
        raise ValueError("one integer answer per row required")
    if (answers < 0).any() or (answers >= order.shape[1]).any():
        raise ValueError("answer outside pool")
    return np.argmax(order == answers[:, None], axis=1)+1

def weighted5(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, np.exp(-(r-1)), 0.0)

def best_selection(metrics):
    return float(np.mean([metrics[e]["wtop5"] for e in SELECTION["v2"]]))

def verify_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"artifact hash mismatch: {path}")
    return expected

def validate_submission(path, question_pools, expected_count=1600):
    if len(question_pools) != expected_count:
        raise ValueError("official universe has wrong size")
    seen = set()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("invalid header")
        for row in reader:
            if len(row) != 6 or any(not x.strip() or x.lower() in {"nan", "inf", "+inf", "-inf", "none", "null"} for x in row):
                raise ValueError("missing/nonfinite cell or wrong width")
            q, *ids = row
            if q in seen or q not in question_pools:
                raise ValueError("duplicate/unknown question")
            if len(set(ids)) != 5 or not set(ids) <= set(question_pools[q]):
                raise ValueError("duplicate candidate or outside actual pool")
            seen.add(q)
    if seen != set(question_pools):
        raise ValueError("question universe mismatch")
    return {"rows": len(seen), "sha256": sha256(path), "readback": "PASS"}
