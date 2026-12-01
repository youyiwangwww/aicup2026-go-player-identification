"""Rebuild the eight handover development episodes, explicitly excluding holdout."""
import argparse
import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path
from .prep_seq import encode, hd_of, MOVE
from .contracts import EPISODES, sha256, write_json

def prepare(root, training, sup, length=96):
    root, training, sup = Path(root).resolve(), Path(training).resolve(), Path(sup).resolve()
    if (sup/"sims").exists() or (sup/"seq"/f"sims_L{length}.pkl").exists():
        raise FileExistsError("development simulation output already exists")
    selected = {}
    with (root/"data/splits/r1/assignments.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if r["partition"] in ("pilot", "validation"):
                selected[r["source"], int(r["row"])] = r
    csv.field_size_limit(10**9)
    table = []
    for fn in sorted({k[0] for k in selected}):
        with (training/fn).open(newline="", encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                a = selected.get((fn, i))
                if a is None: continue
                table.append((fn, i, a["player_id"], a["rank"], a["partition"], r["color"], hd_of(r["sgf_content"]), len(MOVE.findall(r["sgf_content"]))))
    analysis = sup/"results"; analysis.mkdir(parents=True, exist_ok=True)
    with (analysis/"game_table_dev.pkl").open("xb") as f: pickle.dump(table, f)
    # gen_sim's input contract is game_table.pkl; isolated results/dev_generation directory.
    gen_input = analysis/"dev_generation"; gen_input.mkdir(exist_ok=False)
    with (gen_input/"game_table.pkl").open("xb") as f: pickle.dump(table, f)
    subprocess.run([sys.executable, "-m", "src.t1_player_id.r1_research.gen_sim", str(root), str(gen_input), str(sup/"sims"), "--training-dir", str(training)], check=True)
    sims = {}; comparisons = {}
    expected_dir = Path(__file__).resolve().parents[3]/"docs/r1_handover_20261114/sims_manifests"
    for ep in EPISODES:
        d = sup/"sims"/ep; cand, qs = {}, []
        with (d/"candidates.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t, c = encode(r["sgf_content"], length)
                cand.setdefault(r["player_id"], []).append((t, c, int(r["color"] == "W"), min(hd_of(r["sgf_content"]), 1)))
        with (d/"questions.csv").open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                games = []
                for i in range(1, int(r["num_games"])+1):
                    t, c = encode(r[f"sgf_{i}"], length)
                    games.append((t, c, int(r[f"color_{i}"] == "W"), min(hd_of(r[f"sgf_{i}"]), 1)))
                qs.append((r["question_id"], games))
        sims[ep] = {"cand": cand, "questions": qs}
        actual = json.loads((d/"manifest.json").read_text())
        expected = json.loads((expected_dir/f"{ep}.json").read_text())
        comparisons[ep] = {fn: {"actual": actual["files"][fn], "expected": h, "match": actual["files"][fn] == h} for fn, h in expected["files"].items()}
    seq = sup/"seq"; seq.mkdir(exist_ok=True)
    path = seq/f"sims_L{length}.pkl"
    with path.open("xb") as f: pickle.dump(sims, f)
    write_json(str(path)+".json", {"sha256": sha256(path), "partitions": ["pilot", "validation"], "handover_comparison": comparisons})
    print(json.dumps({"episodes": len(sims), "sha256": sha256(path), "all_handover_sha_match": all(r["match"] for e in comparisons.values() for r in e.values())}))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("root", "training", "sup"): p.add_argument("--"+arg, required=True)
    a = p.parse_args(); prepare(a.root, a.training, a.sup)
