"""Hash official training files and verify player/source-row split exclusivity."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from .contracts import sha256, write_json

def audit(root, out):
    root = Path(root); split_dir = root/"data/splits/r1"
    manifest = json.loads((split_dir/"split_manifest.json").read_text())
    players, keys, counts, split_rows = defaultdict(set), set(), Counter(), []
    with (split_dir/"assignments.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["source"], int(row["row"])
            if key in keys:
                raise ValueError("duplicate assignment source row")
            keys.add(key); players[row["player_id"]].add(row["partition"])
            counts[row["partition"]] += 1; split_rows.append(row)
    if any(len(p) > 1 for p in players.values()):
        raise ValueError("player split overlap")
    h = hashlib.sha256()
    h.update(f"{manifest['split_version']}\n".encode())
    # Matches src/common/split.py canonical digest; assignments are already canonically sorted.
    for a in sorted(split_rows, key=lambda a: (a["source"], int(a["row"]))):
        h.update(f"{a['source']}\t{a['row']}\t{a['game_id']}\t{a['player_id']}\t{a['partition']}\n".encode())
    files = {}
    for record in manifest["inputs"]:
        p = root/"training"/record["file"]
        actual = sha256(p) if p.exists() else None
        files[record["file"]] = {"expected": record["sha256"], "actual": actual,
                                   "status": "PASS" if actual == record["sha256"] else "FAIL"}
    result = {"split_hash": manifest["split_hash"], "recomputed_split_hash": h.hexdigest(),
              "split_hash_status": "PASS" if h.hexdigest() == manifest["split_hash"] else "FAIL",
              "data_hash": manifest["data_hash"], "assignments_sha256": sha256(split_dir/"assignments.csv"),
              "source_row_exclusivity": "PASS", "player_exclusivity": "PASS", "counts": dict(counts),
              "players": len(players), "training_files": files,
              "holdout_answers": "NOT_READ", "game_content_split_exclusivity": "manifest assertion only; no fresh full SGF scan"}
    Path(out).parent.mkdir(parents=True, exist_ok=True); write_json(out, result)
    print(json.dumps(result, indent=2))
    return result

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--root", required=True); p.add_argument("--out", required=True)
    a = p.parse_args(); audit(a.root, a.out)
