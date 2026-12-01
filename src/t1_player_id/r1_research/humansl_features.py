"""Preregistered S8 HumanSL features; KataGo sources and weights remain external.

Run with python -m src.t1_player_id.r1_research.humansl_features.
Workers only replay SGFs and build CPU inputs. The parent alone owns the model.
"""
import argparse
import csv
import datetime
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np

from .contracts import sha256, verify_hash, write_json

ALIGN_KEYS = ("pids", "qids", "candidate_owner", "query_owner",
              "candidate_color", "query_color")
EPISODES = tuple(f"v2_e{i}" for i in range(5))
DECISION_RULE = "target non-pass plies 0..95; unique rint(linspace(0,n-1,min(16,n)))"


def align(actual, expected):
    for key in ALIGN_KEYS:
        if key not in actual or key not in expected or not np.array_equal(actual[key], expected[key]):
            raise ValueError(f"alignment mismatch: {key}")


def decision_rule(points, max_ply):
    selection = "all eligible" if points == 0 else f"unique rint(linspace(0,n-1,min({points},n)))"
    return f"target non-pass plies 0..{max_ply-1}; {selection}"


def decision_points(moves, color, limit=16, max_ply=96):
    eligible = [i for i, (c, loc) in enumerate(moves[:max_ply]) if c == color and loc is not None]
    if not eligible or limit == 0:
        return eligible
    return [eligible[i] for i in np.unique(np.rint(np.linspace(0, len(eligible)-1,
                                               min(limit, len(eligible)))).astype(int))]


def point_features(policy, trunk, actual):
    p = np.asarray(policy, dtype=np.float64)
    t = np.asarray(trunk, dtype=np.float64).reshape(len(trunk), -1)
    if (p.shape != (t.shape[1]+1,) or not np.isfinite(p).all()
            or not np.isfinite(t).all() or (p < 0).any()
            or not np.isclose(p.sum(), 1) or p[:-1].sum() <= 0
            or not 0 <= actual < t.shape[1] or p[actual] <= 0):
        raise ValueError("invalid policy/trunk/actual")
    residual = t[:, actual] - t @ (p[:-1]/p[:-1].sum())
    positive = p > 0
    stats = np.array([np.log(p[actual]), np.log(1 + (p > p[actual]).sum()),
                      -(p[positive]*np.log(p[positive])).sum()])
    return residual, stats


def summarize(points, channels):
    residual = np.zeros(channels, np.float32)
    scalar = np.full(6, np.nan, np.float32)
    if points:
        residual = np.mean([p[1] for p in points], axis=0).astype(np.float32)
    for k in range(2):
        subset = [p[2] for p in points if (p[0] >= 30) == bool(k)]
        if subset:
            scalar[k*3:k*3+3] = np.mean(subset, axis=0)
    return residual, scalar, bool(points)


def fixed_profile():
    from katago.game.sgfmetadata import SGFMetadata
    # SGFMetadata's thermometer encoding: KG=0, 9d=1, ..., 1d=9
    # (also explicitly enumerated by humanslnet_gui.py's rank slider).
    return SGFMetadata(source=SGFMetadata.SOURCE_FOX, inverseBRank=9, inverseWRank=9,
                       bIsHuman=True, wIsHuman=True, gameDate=datetime.date(2020, 6, 1))


def init_worker(katago_python):
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(katago_python))


def prepare_game(task):
    """Fully validate a main sequence before returning any decision inputs."""
    sgf, color, config, limit = task[:4]
    max_ply = task[4] if len(task) == 5 else 96
    try:
        from sgfmill import sgf as sgflib
        from katago.game.gamestate import GameState
        from katago.game.features import Features
        from katago.game.board import Board
        game = sgflib.Sgf_game.from_bytes(sgf.encode("utf-8"))
        if game.get_size() != 19 or (game.get_handicap() or 0) > 1:
            raise ValueError("require size 19 and handicap <= 1")
        nodes = list(game.get_main_sequence())
        if nodes and nodes[0].has_property("HD") and int(nodes[0].get("HD")) > 1:
            raise ValueError("HD > 1 forbidden")
        if any(n.has_property(p) for n in nodes for p in ("AB", "AW", "AE")):
            raise ValueError("setup stones forbidden")
        moves = []
        for node in nodes:
            c, pos = node.get_move()
            if c is not None:
                # sgfmill rows start at bottom, as do KataGo board/tensor y.
                moves.append((c.upper(), pos))
        selected = set(decision_points(moves, color, limit, max_ply))
        state = GameState(19, GameState.RULES_JAPANESE)
        features, profile = Features(config, 19), fixed_profile()
        inputs = []
        for ply, (c, pos) in enumerate(moves):
            pla = Board.BLACK if c == "B" else Board.WHITE
            if state.board.pla != pla:
                raise ValueError(f"wrong player to move at ply {ply}")
            loc = Board.PASS_LOC if pos is None else state.board.loc(pos[1], pos[0])
            if not state.board.would_be_legal(pla, loc):
                raise ValueError(f"illegal move at ply {ply}")
            if ply in selected:
                binary, glob = state.get_input_features(features)
                meta = profile.get_metadata_row(pla, 361)[None, :]
                inputs.append((ply, features.loc_to_tensor_pos(loc, state.board), binary, glob, meta))
            state.play(pla, loc)
        return {"inputs": inputs, "error": None}
    except Exception as exc:
        return {"inputs": [], "error": f"{type(exc).__name__}: {exc}"}


def prepared_games(tasks, katago_python, workers):
    init_worker(katago_python)
    if workers == 0:
        yield from map(prepare_game, tasks)
    else:
        with mp.get_context("spawn").Pool(workers, initializer=init_worker,
                                          initargs=(str(katago_python),)) as pool:
            yield from pool.imap(prepare_game, tasks, chunksize=1)


class Predictor:
    def __init__(self, model, device):
        self.model, self.device = model.eval(), device
        self.channels = model.c_trunk
        self.trunk = None
        self.hook = model.act_trunkfinal.register_forward_hook(self.capture)

    def capture(self, module, args, output):
        self.trunk = output.detach()

    def __call__(self, rows):
        import torch
        from contextlib import nullcontext
        tensors = [torch.as_tensor(np.concatenate([r[k] for r in rows]), device=self.device)
                   for k in (2, 3, 4)]
        context = torch.autocast("cuda", dtype=torch.bfloat16) if str(self.device).startswith("cuda") else nullcontext()
        with torch.inference_mode(), context:
            self.trunk = None
            output = self.model(tensors[0], tensors[1], input_meta=tensors[2])
            logits = self.model.postprocess_output(output)[0][0][:, 0, :].float()
            # float64 softmax avoids underflow in log p(actual).
            policies = torch.softmax(logits.double(), dim=-1).cpu().numpy()
            if self.trunk is None or self.trunk.shape[2:] != (19, 19):
                raise ValueError("missing final spatial trunk")
            trunks = self.trunk.float().cpu().numpy()
        return policies, trunks

    def close(self):
        self.hook.remove()


def extract(prepared, predictor, batch, return_points=False, return_inputs=False):
    """Bound batches and preserve reduction; optionally append ordered game points.

    The default returns (summaries, errors, count). With return_points=True,
    a fourth item contains each game's (ply, float32 residual, stats) list.
    return_inputs appends ordered (ply, actual, packed spatial, global, meta)
    game lists after any requested points. Spatial inputs are packed immediately.
    """
    points, errors, pending = [], [], []
    inputs = [] if return_inputs else None
    def flush():
        if not pending:
            return
        policies, trunks = predictor([r for _, r in pending])
        for (idx, row), p, t in zip(pending, policies, trunks):
            residual, stats = point_features(p, t, row[1])
            points[idx].append((row[0], residual, stats))
        pending.clear()
    for idx, game in enumerate(prepared):
        points.append([])
        if return_inputs:
            inputs.append([])
        if game["error"]:
            errors.append({"game_index": idx, "error": game["error"]})
            if return_inputs:
                continue
        for row in game["inputs"]:
            if return_inputs:
                binary = np.asarray(row[2])
                if binary.shape != (1, 22, 19, 19) or not np.all((binary == 0) | (binary == 1)):
                    raise ValueError("spatial input must have shape [1,22,19,19] and be binary 0/1")
                inputs[idx].append((row[0], row[1],
                                    np.packbits(binary.reshape(-1).astype(np.uint8)),
                                    np.asarray(row[3], dtype=np.float32).reshape(19).copy(),
                                    np.asarray(row[4], dtype=np.float32).reshape(-1).copy()))
            pending.append((idx, row))
            if len(pending) == batch:
                flush()
    flush()
    result = [summarize(p, predictor.channels) for p in points]
    output = result, errors, sum(map(len, points))
    if return_points:
        output = (*output, [[(ply, residual.astype(np.float32), stats)
                           for ply, residual, stats in sorted(game, key=lambda p: p[0])]
                          for game in points])
    if return_inputs:
        output = (*output, [sorted(game, key=lambda p: p[0]) for game in inputs])
    return output


def episode_games(directory):
    csv.field_size_limit(2**31-1)
    def read(name):
        with (directory/name).open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    candidates, questions = read("candidates.csv"), read("questions.csv")
    pids = sorted({r["player_id"] for r in candidates})
    cand, query, co, qo, cc, qc = [], [], [], [], [], []
    def add(target, owners, colors, sgf, color, owner):
        if color not in ("B", "W"):
            raise ValueError("invalid target color")
        target.append((sgf, color)); owners.append(owner); colors.append(int(color == "W"))
    for i, pid in enumerate(pids):
        for r in candidates:
            if r["player_id"] == pid:
                add(cand, co, cc, r["sgf_content"], r["color"], i)
    for i, r in enumerate(questions):
        for k in range(1, int(r["num_games"])+1):
            add(query, qo, qc, r[f"sgf_{k}"], r[f"color_{k}"], i)
    arrays = dict(pids=np.array(pids), qids=np.array([r["question_id"] for r in questions]),
                  candidate_owner=np.array(co, dtype=int), query_owner=np.array(qo, dtype=int),
                  candidate_color=np.array(cc, dtype=int), query_color=np.array(qc, dtype=int))
    return arrays, cand, query


def run(katago_python, checkpoint, checkpoint_sha256, sup, align_scores, episodes,
        out, workers=14, batch=256, device="cuda"):
    out, katago_python = Path(out), Path(katago_python).resolve()
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if not episodes or len(set(episodes)) != len(episodes) or not set(episodes) <= set(EPISODES):
        raise ValueError("only approved V2 development episodes permitted")
    if workers < 0 or batch < 1:
        raise ValueError("workers >= 0 and batch >= 1 required")
    verify_hash(checkpoint, checkpoint_sha256)
    init_worker(katago_python)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from katago.train.load_model import load_model
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    model, swa, _ = load_model(checkpoint, use_swa=False, pos_len=19, device=device)
    predictor = Predictor(swa if swa is not None else model, device)
    archives = sorted(katago_python.parent.parent.glob("*.tar.gz"))
    manifest = {"checkpoint_sha256": checkpoint_sha256, "katago_python": str(katago_python),
                "source_archives": {str(p): sha256(p) for p in archives},
                "profile": fixed_profile().to_dict(), "rank_encoding": "1d = inverseRank 9",
                "decision_rule": DECISION_RULE, "channels": predictor.channels,
                "scalar_order": [f"{phase}_{s}" for phase in ("opening", "middle")
                                 for s in ("mean_logp", "mean_log_rank", "mean_entropy")],
                "rules": "GameState.RULES_JAPANESE", "episodes": {}, "align_scores": {}}
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    try:
        for ep in episodes:
            tick = time.perf_counter()
            arrays, cand, query = episode_games(Path(sup)/"sims"/ep)
            path = Path(align_scores)/f"scores_{ep}.npz"
            manifest["align_scores"][ep] = sha256(path)
            with np.load(path, allow_pickle=False) as expected:
                align(arrays, expected)
            tasks = [(s, c, model.config, 16) for s, c in cand+query]
            result, errors, count = extract(prepared_games(tasks, katago_python, workers), predictor, batch)
            elapsed = time.perf_counter()-tick
            manifest["episodes"][ep] = {"candidate_games": len(cand), "query_games": len(query),
                                       "decision_points": count, "rejected_games": len(errors),
                                       "rejections": errors, "seconds": elapsed,
                                       "positions_per_second": count/max(elapsed, 1e-9)}
            if errors:
                raise ValueError(f"{ep}: rejected {len(errors)} aligned games; see manifest.json")
            for prefix, values in (("candidate", result[:len(cand)]), ("query", result[len(cand):])):
                arrays[prefix+"_residual"] = np.array([r[0] for r in values], np.float32).reshape(-1, predictor.channels)
                arrays[prefix+"_scalar"] = np.array([r[1] for r in values], np.float32).reshape(-1, 6)
                arrays[prefix+"_valid"] = np.array([r[2] for r in values], bool)
                arrays[prefix+"_scalar_valid"] = np.isfinite(arrays[prefix+"_scalar"])
            with np.load(path, allow_pickle=False) as expected:
                align(arrays, expected)
            verify_hash(path, manifest["align_scores"][ep])
            np.savez(out/f"hsl_{ep}.npz", **arrays)
        verify_hash(checkpoint, checkpoint_sha256)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"], manifest["error"] = "failed", str(exc)
        raise
    finally:
        predictor.close()
        manifest["seconds"] = time.perf_counter()-started
        count = sum(e["decision_points"] for e in manifest["episodes"].values())
        manifest["positions_per_second"] = count/max(manifest["seconds"], 1e-9)
        write_json(out/"manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("katago-python", "checkpoint", "checkpoint-sha256", "sup", "align-scores", "out"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--episodes", nargs="+", default=list(EPISODES))
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
