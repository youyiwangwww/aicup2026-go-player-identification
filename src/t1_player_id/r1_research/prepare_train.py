"""Build auditable train-only token cache directly from official split assignments."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .prep_seq import encode, hd_of
from .contracts import sha256, write_json


def prepare(root, training, out, length=96):
    root, training, out = Path(root), Path(training), Path(out)
    if out.exists():
        raise FileExistsError(out)
    assignments = root / "data/splits/r1/assignments.csv"
    split_path = root / "data/splits/r1/split_manifest.json"
    split = json.loads(split_path.read_text())
    selected = {}
    player_parts = {}
    with assignments.open(newline="") as f:
        for r in csv.DictReader(f):
            pid, part = r["player_id"], r["partition"]
            if pid in player_parts and player_parts[pid] != part:
                raise ValueError("player split overlap")
            player_parts[pid] = part
            if part == "train":
                key = r["source"], int(r["row"])
                if key in selected:
                    raise ValueError("duplicate assigned game")
                selected[key] = r
    rows, hashes = [], {}
    csv.field_size_limit(10**9)
    for fn in sorted({k[0] for k in selected}):
        path = training / fn
        hashes[fn] = sha256(path)
        with path.open(newline="", encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                a = selected.get((fn, i))
                if a is None:
                    continue
                sgf = r["sgf_content"]
                if hd_of(sgf) > 1:
                    continue
                if "player_id" in r and r["player_id"] != a["player_id"]:
                    raise ValueError("raw player differs from split assignment")
                color = r["color"]
                if color not in ("B", "W"):
                    raise ValueError("invalid target color")
                tok, col = encode(sgf, length)
                import hashlib
                from .prep_seq import MOVE
                moves = hashlib.sha256(repr(MOVE.findall(sgf)).encode()).hexdigest()
                rows.append((tok, col, int(color == "W"), hd_of(sgf), a["player_id"], a["rank"], f"{fn}:{i}", moves))
    if not rows:
        raise ValueError("empty train cache")
    players = sorted({r[4] for r in rows}); pos = {p: i for i, p in enumerate(players)}
    if len({r[7] for r in rows}) != len(rows):
        raise ValueError("duplicate move sequence in training cache")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, tok=np.stack([r[0] for r in rows]), col=np.stack([r[1] for r in rows]),
             tcol=np.array([r[2] for r in rows], np.int8), hd=np.array([r[3] for r in rows], np.int8),
             y=np.array([pos[r[4]] for r in rows], np.int32), players=np.array(players),
             rank=np.array([r[5] for r in rows]), game_id=np.array([r[6] for r in rows]),
             moves_hash=np.array([r[7] for r in rows]), partition=np.full(len(rows), "train"))
    write_json(str(out)+".json", {"partition": "train", "split_hash": split["split_hash"],
               "data_hash": split["data_hash"], "raw_sha256": hashes,
               "assignments_sha256": sha256(assignments), "split_manifest_sha256": sha256(split_path),
               "cache_sha256": sha256(out), "games": len(rows), "players": len(players), "L": length})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--training", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--L", type=int, default=96)
    a = ap.parse_args(); prepare(a.root, a.training, a.out, a.L)
