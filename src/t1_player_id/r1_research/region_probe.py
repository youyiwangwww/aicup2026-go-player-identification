"""CPU-only coarse-region identity probe on dev V2 episodes.

Coordinates and zones are zero based; zones are encoded as zx,zy. Passes
advance global plies but do not count as own moves. Histogram tokens include
zero bins. Exact symmetry ties retain fp_eval.TR order.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.t1_player_id.r1_research.opp_probe import (
    color, fill_invalid, game_vectors, load_episode, metric, prototypes,
    ranks, sha256, tokens as fp2_tokens, z,
)
from src.t1_player_id.r2_support.fp_eval import MOVE, TR

WEIGHTS = (0, 0.25, 0.5, 1)


def bucket(value):
    if not 0 <= value <= 18:
        raise ValueError(f"Off-board coordinate: {value}")
    return sum(value >= boundary for boundary in (4, 8, 11, 15))


def zone(point):
    return f"{bucket(point[0])},{bucket(point[1])}"


def canonical_moves(sgf, target):
    """Return (global ply, canonical point) for own non-pass moves."""
    color(target)
    moves = [(ply, (ord(p[0]) - 97, ord(p[1]) - 97))
             for ply, (c, p) in enumerate(MOVE.findall(sgf))
             if c == target and len(p) == 2]
    if not moves:
        return []

    def key(index):
        first = TR[index](*moves[0][1])
        second = TR[index](*moves[1][1]) if len(moves) > 1 else (0, 0)
        return (bucket(first[0]), bucket(first[1]), first, second)

    transform = TR[min(range(len(TR)), key=key)]
    return [(ply, transform(*point)) for ply, point in moves]


def tokens(sgf, target):
    moves = canonical_moves(sgf, target)
    if not moves:
        return set()
    zones = [zone(point) for _, point in moves]
    result = {f"z{i + 1}:{v}" for i, v in enumerate(zones[:3])}
    x, y = moves[0][1]
    result.add(f"p1:{x},{y}")
    counts = Counter((0 if ply < 30 else 1 if ply < 100 else 2, zone(point))
                     for ply, point in moves)
    result.update(f"h{phase}:{zx},{zy}:{min(counts[phase, f'{zx},{zy}'], 4)}"
                  for phase in range(3) for zx in range(5) for zy in range(5))
    result.update(f"t:{a}>{b}" for a, b in zip(zones[:20], zones[1:20]))
    return result


def fusion_scores(target, region, weight):
    return z(target) + weight * z(region)


def evaluate_episode(directory):
    pids, cg, co, qg, qo, truth, ns, ctypes = load_episode(directory)
    scores, invalid = {}, {}
    for name, tokenize in (("fp2", fp2_tokens), ("region", tokens)):
        (C, cv), (Q, qv) = game_vectors(
            [tokenize(*game) for game in cg], [tokenize(*game) for game in qg])
        CP, cpv = prototypes(C, co, len(pids))
        QP, qpv = prototypes(Q, qo, len(truth))
        scores[name] = fill_invalid((QP @ CP.T).toarray(), qpv[:, None] & cpv[None, :])
        invalid[name] = {"candidate_games": int((~cv).sum()),
                         "query_games": int((~qv).sum()),
                         "candidate_prototypes": int((~cpv).sum()),
                         "query_prototypes": int((~qpv).sum())}
    # Retain only per-question ranks for pooling, rather than dense score blocks.
    ranked = {name: ranks(score, truth) for name, score in scores.items()}
    ranked.update({f"fusion_{w}": ranks(fusion_scores(scores["fp2"], scores["region"], w), truth)
                   for w in WEIGHTS})
    return {"ranks": ranked, "N": ns, "color": ctypes, "invalid": invalid}


def summarise(episodes):
    ns = np.concatenate([e["N"] for e in episodes])
    colors = np.concatenate([e["color"] for e in episodes])
    result = {}
    for name in episodes[0]["ranks"]:
        rank = np.concatenate([e["ranks"][name] for e in episodes])
        result[name] = {"all": metric(rank),
                        "by_N": {str(n): metric(rank[ns == n]) for n in sorted(set(ns))},
                        "by_color": {c: metric(rank[colors == c]) for c in ("all B", "all W", "mixed")}}
    return {"scores": result}


def print_summary(label, summary):
    print(label, " ".join(f"{name}={row['all']['weighted_top5']:.4f}/{row['all']['top1']:.4f}"
                          for name, row in summary["scores"].items()), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sims", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", default=[f"v2_e{i}" for i in range(5)])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite {args.out}")
    if len(set(args.episodes)) != len(args.episodes) or any(
            e not in {f"v2_e{i}" for i in range(5)} for e in args.episodes):
        parser.error("episodes must be unique names v2_e0 through v2_e4")
    data, hashes, per_episode = {}, {}, {}
    for ep in args.episodes:
        directory = args.sims / ep
        hashes[ep] = {name: sha256(directory / name)
                      for name in ("candidates.csv", "questions.csv", "answer_key.jsonl")}
        data[ep] = evaluate_episode(directory)
        per_episode[ep] = {**summarise([data[ep]]), "invalid": data[ep]["invalid"]}
        print_summary(ep, per_episode[ep])
    pooled = {}
    for label, names in (("e0_e2", [f"v2_e{i}" for i in range(3)]),
                         ("e3_e4", ["v2_e3", "v2_e4"])):
        names = [name for name in names if name in data]
        if names:
            pooled[label] = {"episodes": names, **summarise([data[name] for name in names])}
            print_summary(label, pooled[label])
    output = {"settings": {
        "zones": "0-3,4-7,8-10,11-14,15-18; zone=zx,zy",
        "canonicalisation": "min(first zone zx,zy, first point, second point); ties use fp_eval.TR order",
        "phases": "global plies 0-29,30-99,100+; passes advance ply; zero histogram bins included; no own moves gives empty tokens",
        "idf": "log(n_games/df), candidate games only; binary bag; L2 per game then L2 mean prototype",
        "fp2": "opp_probe target_proto (not exact fusion.fp_matrix)",
        "region_proto": "region score is cosine of region prototypes",
        "fusion": "z(fp2) + w*z(region), per question across candidates",
        "weights": list(WEIGHTS), "pooling": "query-weighted; weights fixed without selection",
        "ties": "sorted player_id", "printed_metrics": "weighted_top5/top1",
        "invalid": "invalid prototype entries use valid row minimum; all-invalid rows zero"},
        "input_sha256": hashes, "episodes": per_episode, "pooled": pooled}
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return output


if __name__ == "__main__":
    main()
