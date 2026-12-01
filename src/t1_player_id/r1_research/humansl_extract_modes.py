"""Extended preregistered HumanSL extraction; no labels or registry writes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import tempfile

import numpy as np

from . import humansl_features as h
from .contracts import EPISODES, sha256, verify_hash
from .prep_seq import MOVE, encode, hd_of

POOLS = {
    p: (f"player_identification_test{v}_{s}.csv",
        f"player_identification_candidates{v}_{s}.csv")
    for p, v, s in (("pub", "", "public"), ("priv", "", "private"),
                    ("pub2", "2", "public"), ("priv2", "2", "private"))}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)


def atomic_npz(path, arrays):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def ensure_selection(path, selection):
    # Publish a complete file without ever replacing another process's selection.
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory)/"selection.json"
        tmp.write_text(json.dumps(selection, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
    if json.loads(path.read_text(encoding="utf-8")) != selection:
        raise ValueError("selection.json differs; refusing resume")


def train_merge(out, checkpoint_sha256):
    out = Path(out)
    selection = json.loads((out/"selection.json").read_text(encoding="utf-8"))
    if selection["checkpoint_sha256"] != checkpoint_sha256:
        raise ValueError("checkpoint_sha256 differs")
    counts = selection["shard_games"]
    if not counts or any(type(n) is not int or not 0 < n <= selection["shard_size"]
                         for n in counts) or any(n != selection["shard_size"] for n in counts[:-1]):
        raise ValueError("invalid shard game counts")
    names = [f"train_shard_{i:05d}" for i in range(len(counts))]
    missing = [name+suffix for name in names for suffix in (".npz", ".json")
               if not (out/(name+suffix)).is_file()]
    if missing:
        raise ValueError("missing shards: " + ", ".join(missing))
    manifest = dict(selection["manifest_metadata"], units={})
    for name, games in zip(names, counts):
        path = out/(name+".npz")
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        verify_hash(path, meta["sha256"])
        if meta.get("selection_sha256") != selection["selection_sha256"]:
            raise ValueError(f"{name}: selection_sha256 differs")
        if meta.get("games") != games:
            raise ValueError(f"{name}: games differs")
        manifest["units"][name] = meta
    manifest["rejected_games"] = sum(m["rejected_games"] for m in manifest["units"].values())
    if manifest["rejected_games"]/sum(counts) > .005:
        raise ValueError("rejected training games exceed 0.5%")
    manifest["status"] = "complete"
    manifest["seconds"] = sum(m["seconds"] for m in manifest["units"].values())
    manifest["positions_per_second"] = sum(m["decision_points"] for m in manifest["units"].values())/max(manifest["seconds"], 1e-9)
    atomic_json(out/"manifest.json", manifest)
    return manifest


def read_csv(path):
    csv.field_size_limit(10**9)
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def enumerate_games(candidates, questions):
    pids = sorted({r["player_id"] for r in candidates})
    groups = {p: [] for p in pids}
    for r in candidates:
        groups[r["player_id"]].append(r)
    cand, query, co, cc, qo, qc = [], [], [], [], [], []
    def add(games, owners, colors, sgf, color, owner):
        if color not in ("B", "W"):
            raise ValueError("invalid target color")
        games.append((sgf, color)); owners.append(owner); colors.append(int(color == "W"))
    for i, p in enumerate(pids):
        for r in groups[p]:
            add(cand, co, cc, r["sgf_content"], r["color"], i)
    for i, r in enumerate(questions):
        n = int(r["num_games"])
        if n < 1:
            raise ValueError("num_games must be positive")
        for k in range(1, n + 1):
            add(query, qo, qc, r[f"sgf_{k}"], r[f"color_{k}"], i)
    return dict(pids=np.array(pids), qids=np.array([r["question_id"] for r in questions]),
                candidate_owner=np.array(co, dtype=int), candidate_color=np.array(cc, dtype=int),
                query_owner=np.array(qo, dtype=int), query_color=np.array(qc, dtype=int)), cand, query


def validate_official(pool, arrays, questions=400, players=None, games=None):
    players = players if players is not None else (600 if pool.endswith("2") else 400)
    games = games if games is not None else (10 if pool.endswith("2") else 100)
    if (len(arrays["qids"]) != questions or len(set(arrays["qids"])) != questions
            or len(arrays["pids"]) != players
            or not np.array_equal(np.bincount(arrays["candidate_owner"], minlength=players),
                                  np.full(players, games))):
        raise ValueError(f"{pool}: invalid official counts")
    for key, marker in (("pids", "_p_"), ("qids", "_q_")):
        if any(not x.startswith(pool + marker) for x in arrays[key]):
            raise ValueError(f"{pool}: invalid ID prefix")


def select_train(root, training, expect_games, expect_players):
    root, training = Path(root), Path(training)
    ap = root/"data/splits/r1/assignments.csv"
    sp = root/"data/splits/r1/split_manifest.json"
    split = json.loads(sp.read_text(encoding="utf-8"))
    selected, parts = {}, {}
    for a in read_csv(ap):
        pid, part = a["player_id"], a["partition"]
        if pid in parts and parts[pid] != part:
            raise ValueError("player split overlap")
        parts[pid] = part
        if part == "train":
            key = a["source"], int(a["row"])
            if key in selected:
                raise ValueError("duplicate assigned game")
            selected[key] = a
    rows, hashes, moves_seen = [], {}, set()
    for source in sorted({k[0] for k in selected}):
        if Path(source).name != source or source in (".", "..") or "\\" in source:
            raise ValueError("source must be a CSV basename")
        path = training/source
        hashes[source] = sha256(path)
        # Stream raw rows; inspect SGFs only after train assignment lookup.
        with path.open(newline="", encoding="utf-8-sig") as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                a = selected.get((source, i))
                if a is None:
                    continue
                sgf = r["sgf_content"]
                if hd_of(sgf) > 1:
                    continue
                if "player_id" in r and r["player_id"] != a["player_id"]:
                    raise ValueError("raw player differs from split assignment")
                if r["color"] not in ("B", "W"):
                    raise ValueError("invalid target color")
                encode(sgf, 96)  # Same validation/row selection as prepare_train.
                moves = hashlib.sha256(repr(MOVE.findall(sgf)).encode()).hexdigest()
                if moves in moves_seen:
                    raise ValueError("duplicate move sequence in training cache")
                moves_seen.add(moves)
                if a["partition"] != "train" or parts[a["player_id"]] != "train":
                    raise ValueError("non-train game selected")
                rows.append(dict(source=source, row=i, game_id=f"{source}:{i}",
                                 player_id=a["player_id"], color=r["color"],
                                 partition="train", sgf=sgf))
    rows.sort(key=lambda r: (r["source"], r["row"]))
    if not rows or len(rows) != expect_games or len({r["player_id"] for r in rows}) != expect_players:
        raise ValueError(f"train counts mismatch: games={len(rows)}, players={len({r['player_id'] for r in rows})}")
    return rows, dict(assignments_sha256=sha256(ap), split_manifest_sha256=sha256(sp),
                      raw_sha256=hashes, split_hash=split["split_hash"], data_hash=split["data_hash"])


def load_predictor(katago_python, checkpoint, device):
    h.init_worker(katago_python)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from katago.train.load_model import load_model
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model, swa, _ = load_model(checkpoint, use_swa=False, pos_len=19, device=device)
    return model.config, h.Predictor(swa if swa is not None else model, device)


def features(values, channels):
    scalar = np.array([r[1] for r in values], np.float32).reshape(-1, 6)
    return dict(residual=np.array([r[0] for r in values], np.float32).reshape(-1, channels),
                scalar=scalar, valid=np.array([r[2] for r in values], bool),
                scalar_valid=np.isfinite(scalar))


def move_features(points, channels):
    """Pack one unit's ordered game points as CSR, including empty games."""
    offsets = np.zeros(len(points)+1, np.int64)
    np.cumsum([len(game) for game in points], out=offsets[1:])
    count = int(offsets[-1])
    residual = np.empty((count, channels), np.float16)
    scalar = np.empty((count, 3), np.float32)
    ply = np.empty(count, np.int16)
    for g, game in enumerate(points):
        for i, (p, r, s) in enumerate(game, start=int(offsets[g])):
            ply[i], residual[i], scalar[i] = p, r, s
    return dict(move_offsets=offsets, move_residual=residual,
                move_scalar=scalar, move_ply=ply)


def input_features(games):
    """Pack ordered games and deduplicate metadata across the entire unit."""
    offsets = np.zeros(len(games)+1, np.int64)
    np.cumsum([len(game) for game in games], out=offsets[1:])
    count = int(offsets[-1])
    spatial = np.empty((count, 993), np.uint8)
    glob = np.empty((count, 19), np.float32)
    pla = np.empty(count, np.int8)
    actual = np.empty(count, np.int16)
    ply = np.empty(count, np.int16)
    rows = []
    for g, game in enumerate(games):
        for i, (p, a, s, v, meta) in enumerate(game, start=int(offsets[g])):
            match = next((j for j, row in enumerate(rows) if np.array_equal(meta, row)), None)
            if match is None:
                if len(rows) == 2 or (rows and meta.shape != rows[0].shape):
                    raise ValueError("input meta must match at most two distinct rows")
                match = len(rows)
                rows.append(meta.copy())
            ply[i], actual[i], spatial[i], glob[i], pla[i] = p, a, s, v, match
    return dict(input_offsets=offsets, input_spatial=spatial, input_global=glob,
                input_pla=pla, input_actual=actual, input_ply=ply,
                input_meta_rows=np.asarray(rows, dtype=np.float32).reshape(len(rows), -1)
                if rows else np.empty((0, 0), np.float32),
                input_spatial_shape=np.array([22, 19, 19], np.int64))


def run(mode, katago_python, checkpoint, checkpoint_sha256, out, workers=14,
        batch=256, device="cuda", episodes=EPISODES, sup=None, align_scores=None,
        test_dir=None, pools=tuple(POOLS), root=None, training=None, shard_size=20000,
        expect_games=530230, expect_players=6461, points=16, max_ply=96,
        shard_index=0, shard_count=1, store_moves=False, store_inputs=False, side="target"):
    out, katago_python = Path(out), Path(katago_python).resolve()
    if mode not in ("dev", "official", "train"):
        raise ValueError("unknown mode")
    if side not in ("target", "opponent"):
        raise ValueError("unknown side")
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise ValueError("invalid shard-index/shard-count")
    if points < 0:
        raise ValueError("points must be >= 0")
    if max_ply < 1:
        raise ValueError("max_ply must be >= 1")
    if mode != "train" and out.exists():
        raise FileExistsError(out)
    if workers < 0 or batch < 1 or shard_size < 1:
        raise ValueError("invalid workers/batch/shard_size")
    if mode == "dev" and (not episodes or len(set(episodes)) != len(episodes) or not set(episodes) <= set(EPISODES)):
        raise ValueError("only approved development episodes permitted")
    if mode == "official" and (not pools or len(set(pools)) != len(pools) or not set(pools) <= set(POOLS)):
        raise ValueError("unknown/duplicate pool")
    verify_hash(checkpoint, checkpoint_sha256)
    rows, provenance = select_train(root, training, expect_games, expect_players) if mode == "train" else (None, {})
    config, predictor = load_predictor(katago_python, checkpoint, device)
    started = time.perf_counter()
    manifest = dict(mode=mode, checkpoint_sha256=checkpoint_sha256,
                    katago_python=str(katago_python), profile=h.fixed_profile().to_dict(),
                    source_archives={str(p): sha256(p) for p in sorted(katago_python.parent.parent.glob("*.tar.gz"))},
                    rank_encoding="1d = inverseRank 9",
                    decision_points_per_game="all" if points == 0 else points,
                    max_ply=max_ply,
                    decision_rule=h.decision_rule(points, max_ply),
                    channels=predictor.channels, rules="GameState.RULES_JAPANESE",
                    scalar_order=[f"{phase}_{s}" for phase in ("opening", "middle")
                                  for s in ("mean_logp", "mean_log_rank", "mean_entropy")],
                    units={}, inputs=provenance)
    ready = False
    if side == "opponent":
        manifest["side"] = side
    if store_moves:
        manifest["store_moves"] = True
    if store_inputs:
        manifest["store_inputs"] = True
    try:
        if mode == "train":
            selection = dict(selection_sha256=digest(rows), checkpoint_sha256=checkpoint_sha256,
                             profile=manifest["profile"], decision_rule=manifest["decision_rule"],
                             decision_points_per_game=manifest["decision_points_per_game"],
                             max_ply=max_ply,
                             shard_size=shard_size, inputs=provenance,
                             shard_games=[min(shard_size, len(rows)-i)
                                          for i in range(0, len(rows), shard_size)],
                             manifest_metadata={k: v for k, v in manifest.items() if k != "units"})
            if side == "opponent":
                selection["side"] = side
            if store_moves:
                selection["store_moves"] = True
            if store_inputs:
                selection["store_inputs"] = True
            out.mkdir(parents=True, exist_ok=True)
            ensure_selection(out/"selection.json", selection)
            ready = True
            units = [(f"train_shard_{i//shard_size:05d}", rows[i:i+shard_size])
                     for i in range(0, len(rows), shard_size)]
        else:
            out.mkdir(parents=True, exist_ok=False)
            ready = True
            units = [(x, None) for x in (episodes if mode == "dev" else pools)]
        for name, shard in units:
            if mode == "train" and int(name.rsplit("_", 1)[1]) % shard_count != shard_index:
                continue
            path = out/(f"{name}.npz" if mode == "train" else f"hsl_{name}.npz")
            meta_path = path.with_suffix(".json")
            if mode == "train" and path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if sha256(path) == meta.get("sha256") and meta.get("selection_sha256") == selection["selection_sha256"] and meta.get("games") == len(shard):
                    manifest["units"][name] = meta
                    continue
            tick = time.perf_counter()
            if mode == "train":
                if any(r["partition"] != "train" for r in shard):
                    raise ValueError("non-train shard")
                arrays = {k: np.array([r[k] for r in shard]) for k in ("source", "row", "game_id", "player_id")}
                arrays["color"] = np.array([int(r["color"] == "W") for r in shard], np.int8)
                games = [(r["sgf"], r["color"]) for r in shard]
            else:
                if mode == "dev":
                    directory = Path(sup)/"sims"/name
                    arrays, cand, query = h.episode_games(directory)
                    score = Path(align_scores)/f"scores_{name}.npz"
                    score_hash = sha256(score)
                    with np.load(score, allow_pickle=False) as expected:
                        h.align(arrays, expected)
                    if name.startswith("v1") and (np.any(arrays["candidate_color"] != 0) or
                            np.any(np.bincount(arrays["candidate_owner"]) != 100)):
                        raise ValueError("V1 candidates require 100 black games per player")
                    manifest["inputs"][name] = {"align_scores": score_hash}
                else:
                    qf, cf = [Path(test_dir)/f for f in POOLS[name]]
                    manifest["inputs"][name] = {str(p): sha256(p) for p in (qf, cf)}
                    arrays, cand, query = enumerate_games(read_csv(cf), read_csv(qf))
                    validate_official(name, arrays)
                games = cand + query
            extracted = h.extract(h.prepared_games(
                ((s, ('W' if c == 'B' else 'B') if side == "opponent" else c,
                  config, points, max_ply) for s, c in games), katago_python, workers),
                predictor, batch, **({"return_points": True} if store_moves else {}),
                **({"return_inputs": True} if store_inputs else {}))
            values, errors, count = extracted[:3]
            if store_moves:
                game_points = extracted[3]
            elapsed = time.perf_counter()-tick
            meta = dict(games=len(games), decision_points=count, rejected_games=len(errors),
                        rejections=errors, seconds=elapsed, positions_per_second=count/max(elapsed, 1e-9))
            manifest["units"][name] = meta
            if mode != "train":
                meta.update(candidate_games=len(cand), query_games=len(query))
                if errors:
                    raise ValueError(f"{name}: rejected games: {errors}")
                for prefix, subset in (("candidate", values[:len(cand)]), ("query", values[len(cand):])):
                    arrays.update({prefix+"_"+k: v for k, v in features(subset, predictor.channels).items()})
                if store_moves:
                    for prefix, subset in (("candidate", game_points[:len(cand)]),
                                           ("query", game_points[len(cand):])):
                        arrays.update({prefix+"_"+k: v for k, v in move_features(subset, predictor.channels).items()})
                if mode == "dev":
                    with np.load(score, allow_pickle=False) as expected:
                        h.align(arrays, expected)
                    verify_hash(score, score_hash)
                else:
                    for p, checksum in manifest["inputs"][name].items():
                        verify_hash(p, checksum)
            else:
                arrays.update(features(values, predictor.channels))
                if store_moves:
                    arrays.update(move_features(game_points, predictor.channels))
                meta["selection_sha256"] = selection["selection_sha256"]
            if store_inputs:
                cached = input_features(extracted[4 if store_moves else 3])
                for key in ("input_meta_rows", "input_spatial_shape"):
                    arrays[key] = cached.pop(key)
                subsets = [("", 0, len(games))] if mode == "train" else [
                    ("candidate_", 0, len(cand)), ("query_", len(cand), len(games))]
                for prefix, start, end in subsets:
                    offsets = cached["input_offsets"]
                    lo, hi = int(offsets[start]), int(offsets[end])
                    for key, value in cached.items():
                        arrays[prefix+key] = (value[start:end+1]-lo if key == "input_offsets"
                                              else value[lo:hi])
                    if store_moves:
                        assert np.array_equal(arrays[prefix+"input_offsets"], arrays[prefix+"move_offsets"])
                        assert np.array_equal(arrays[prefix+"input_ply"], arrays[prefix+"move_ply"])
            atomic_npz(path, arrays)
            meta["sha256"] = sha256(path)
            if mode == "train":
                atomic_json(meta_path, meta)
            if store_moves:
                del game_points
            if store_moves or store_inputs:
                del extracted, values, arrays
            if store_inputs:
                del cached
        manifest["rejected_games"] = sum(x["rejected_games"] for x in manifest["units"].values())
        if mode == "train" and manifest["rejected_games"]/max(sum(x["games"] for x in manifest["units"].values()), 1) > .005:
            raise ValueError("rejected training games exceed 0.5%")
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        try:
            verify_hash(checkpoint, checkpoint_sha256)
        except Exception as exc:
            manifest.update(status="failed", error=str(exc))
            raise
        finally:
            predictor.close()
            if ready:
                manifest["seconds"] = time.perf_counter()-started
                manifest["rejected_games"] = sum(x["rejected_games"] for x in manifest["units"].values())
                manifest["positions_per_second"] = sum(x["decision_points"] for x in manifest["units"].values())/max(manifest["seconds"], 1e-9)
                filename = f"manifest_part_{shard_index}of{shard_count}.json" if mode == "train" and shard_count > 1 else "manifest.json"
                atomic_json(out/filename, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode in ("dev", "official", "train"):
        p = subs.add_parser(mode)
        for flag in ("katago-python", "checkpoint", "checkpoint-sha256", "out"):
            p.add_argument("--"+flag, required=True)
        p.add_argument("--workers", type=int, default=14)
        p.add_argument("--batch", type=int, default=256)
        p.add_argument("--points", type=int, default=16)
        p.add_argument("--max-ply", type=int, default=96)
        p.add_argument("--device", default="cuda")
        p.add_argument("--side", choices=("target", "opponent"), default="target")
        p.add_argument("--store-moves", action="store_true")
        p.add_argument("--store-inputs", action="store_true")
        if mode == "dev":
            p.add_argument("--sup", required=True)
            p.add_argument("--align-scores", required=True)
            p.add_argument("--episodes", nargs="+", default=list(EPISODES))
        elif mode == "official":
            p.add_argument("--test-dir", required=True)
            p.add_argument("--pools", nargs="+", default=list(POOLS))
        else:
            p.add_argument("--root", required=True)
            p.add_argument("--training", required=True)
            p.add_argument("--shard-size", type=int, default=20000)
            p.add_argument("--shard-index", type=int, default=0)
            p.add_argument("--shard-count", type=int, default=1)
            p.add_argument("--expect-games", type=int, default=530230)
            p.add_argument("--expect-players", type=int, default=6461)
    p = subs.add_parser("train-merge")
    p.add_argument("--out", required=True)
    p.add_argument("--checkpoint-sha256", required=True)
    args = vars(parser.parse_args(argv))
    if args["mode"] == "train-merge":
        args.pop("mode")
        return train_merge(**args)
    return run(**args)


if __name__ == "__main__":
    main()
