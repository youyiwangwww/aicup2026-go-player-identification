"""Evaluate V2 retrieval with oracle and simulated playing-level windows."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import backend, contracts, pool_assign
from .rank_signal import LEVELS, source_rank


DEFAULT_PRESETS = {
    name: (p, p) for name, p in {
        "oracle": (1, 0, 0, 0),
        "good": (.70, .27, .03, 0),
        "r2like": (.55, .35, .08, .02),
        "weak": (.40, .40, .15, .05),
    }.items()
}
NONE = ("none", 0, 0)
HARD2 = ("hard", 2, 0)
WINDOWS = range(4)
# Grid order also breaks selection ties. Hard windows have no penalty parameter.
CONFIGS = [NONE] + [
    (method, k, lam)
    for method, lam in [("hard", 0), *(("soft", x) for x in (.5, 1, 2, 4))]
    for k in reversed(WINDOWS)
]
SPLITS = {"selection_e0e2": slice(3), "diagnostic_e3e4": slice(3, None)}


def candidate_level(games):
    counts = Counter(source_rank(game["source"]) for game in games)
    if not counts:
        raise ValueError("candidate has no games")
    largest = max(counts.values())
    modes = [level for level, count in counts.items() if count == largest]
    return min(modes), len(counts) > 1, len(modes) > 1


def aligned_rows(path, key, ids):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    by_id = {str(row.get(key)): row for row in rows}
    if (any(key not in row for row in rows) or len(by_id) != len(rows)
            or set(by_id) != set(map(str, ids))):
        raise ValueError(f"{path}: {key} mismatch or duplicate")
    return [by_id[str(value)] for value in ids]


def load_levels(data, questions_path, candidates_path):
    questions = aligned_rows(questions_path, "question_id", data["qids"])
    candidates = aligned_rows(candidates_path, "player_id", data["pids"])
    if any("answer" not in row or str(row["answer"]) != str(pid)
           for row, pid in zip(questions, data["pids"][data["answers"]])):
        raise ValueError(f"{questions_path}: answer mismatch")
    query = np.array([LEVELS.index(row.get("rank")) for row in questions])
    levels, mixed, tied = zip(*(candidate_level(row["games"]) for row in candidates))
    return query, np.array(levels), dict(candidates=len(levels), multi_level=sum(mixed),
                                       ties=sum(tied))


def transform(z, distance, config):
    method, k, lam = config
    if method == "none":
        return z
    if method == "soft":
        return z - lam * np.maximum(0, distance - k)
    # Encode the two-tier order as distinct finite scores, including stable z ties.
    order = np.lexsort((-z, distance > k), axis=1)
    scores = np.empty_like(order)
    np.put_along_axis(scores, order, np.arange(z.shape[1], 0, -1)[None, :], axis=1)
    return scores


def parse_preset(value):
    name, sep, text = value.partition("=")
    if not sep or not name or text.count(":") != 1:
        raise ValueError(f"invalid preset: {value}")
    probabilities = tuple(tuple(map(float, side.split(","))) for side in text.split(":"))
    for side in probabilities:
        if (len(side) != 4 or any(p < 0 for p in side)
                or not abs(sum(side) - 1) <= 1e-9):
            raise ValueError(f"invalid probabilities for preset {name}")
    return name, probabilities


def noisy_levels(levels, probabilities, rng):
    p = np.asarray(probabilities, dtype=float)
    errors = rng.choice(4, size=len(levels), p=p / p.sum())
    signs = rng.choice((-1, 1), size=len(levels))
    return np.clip(levels + signs * errors, 0, len(LEVELS) - 1)


def baseline_ranks(scores, z, answers):
    # pool_assign breaks equal z scores by raw score, then by candidate index.
    order = contracts.stable_order(scores.astype(np.float64, copy=False))
    columns = np.argmax(order == answers[:, None], axis=1)
    return contracts.ranks(np.take_along_axis(z, order, axis=1), columns), order[:, 0]


def pooled(rows, split):
    return np.concatenate(rows[split])


def selection_score(rows):
    ranks = pooled(rows, SPLITS["selection_e0e2"])
    # Sum by rank so equal rank counts tie even when question order differs.
    counts = np.bincount(np.minimum(ranks, 6), minlength=7)[1:]
    return counts @ contracts.weighted5(np.arange(1, 7))


def compare(baseline, chosen, fixed):
    return {
        label: {
            name: pool_assign.metric(contracts.weighted5(ranks), ranks == 1)
            for name, rows in (("before", baseline), ("chosen", chosen), ("hard2", fixed))
            for ranks in (pooled(rows, split),)
        }
        for label, split in SPLITS.items()
    }


def oracle_diagnostics(episodes, baseline, chosen, fixed):
    diagnostic = SPLITS["diagnostic_e3e4"]
    before, after, hard2 = [
        contracts.weighted5(pooled(rows, diagnostic)) for rows in (baseline, chosen, fixed)
    ]
    groups = np.concatenate([ep["group"] for ep in episodes[diagnostic]])
    distances = [abs(ep["query"][:, None] - ep["candidate"]) for ep in episodes]
    truth = [d[np.arange(len(d)), ep["answers"]] for ep, d in zip(episodes, distances)]
    truth = np.concatenate(truth)
    wrong_distances = np.concatenate([
        d[np.arange(len(d)), ep["top1"]]
        for ep, d in zip(episodes[diagnostic], distances[diagnostic])
    ])
    ranks = pooled(baseline, diagnostic)
    errors = {
        name: dict(zip(("0", "1", "2", "3", "4+"),
                       np.bincount(np.minimum(wrong_distances[mask], 4), minlength=5).tolist()))
        for name, mask in (("all_wrong", ranks > 1), ("answer_rank_2_to_5", (ranks > 1) & (ranks <= 5)),
                           ("answer_rank_above_5", ranks > 5))
    }
    ns = np.concatenate([ep["N"] for ep in episodes[diagnostic]])
    return {
        "bootstrap_e3e4": {
            "chosen": backend.paired_bootstrap(before, after, groups),
            "hard2": backend.paired_bootstrap(before, hard2, groups),
        },
        "hard2_by_N_e3e4": {
            n: {"questions": int(mask.sum()),
                "before": float(before[mask].mean()) if mask.any() else None,
                "after": float(hard2[mask].mean()) if mask.any() else None}
            for n in (1, 2, 3, 5) for mask in (ns == n,)
        },
        "recall": {k: float(np.mean(truth <= k)) for k in WINDOWS},
        "answer_distance_counts": np.bincount(truth, minlength=len(LEVELS)).tolist(),
        "wrong_top1_distance_e3e4": errors,
        "mean_candidates_in_window": {
            k: float(np.concatenate([(d <= k).sum(axis=1) for d in distances]).mean())
            for k in WINDOWS
        },
    }


def config_name(config):
    method, k, lam = config
    if method == "none":
        return method
    return f"hard({k})" if method == "hard" else f"soft({k},{lam})"


def summarize(runs):
    result = {}
    for split in SPLITS:
        metrics = {name: {} for name in ("before", "chosen", "hard2")}
        for name in metrics:
            for metric in ("wtop5", "top1"):
                values = np.array([run["metrics"][split][name][metric] for run in runs])
                metrics[name][metric] = {"mean": float(values.mean()), "sd": float(values.std())}
                if name != "before":
                    delta = values - [run["metrics"][split]["before"][metric] for run in runs]
                    metrics[name][f"{metric}_delta"] = {
                        "mean": float(delta.mean()), "sd": float(delta.std())
                    }
        result[split] = metrics
    return result


def evaluate_preset(episodes, probabilities, preset_index, seeds):
    oracle = probabilities == DEFAULT_PRESETS["oracle"]
    baseline = [ep["baseline"] for ep in episodes]
    runs, frequency = [], Counter()
    report = {"probabilities": dict(zip(("query", "candidate"), probabilities))}
    for seed in range(1 if oracle else seeds):
        rng = np.random.default_rng([20261123, seed, preset_index])
        grid = {config: [] for config in CONFIGS}
        grid[NONE] = baseline
        for ep in episodes:
            q = noisy_levels(ep["query"], probabilities[0], rng)
            c = noisy_levels(ep["candidate"], probabilities[1], rng)
            distance = abs(q[:, None] - c)
            for config in CONFIGS[1:]:
                scores = transform(ep["z"], distance, config)
                grid[config].append(contracts.ranks(scores, ep["answers"]))
        chosen = max(CONFIGS, key=lambda config: selection_score(grid[config]))
        label = config_name(chosen)
        frequency[label] += 1
        runs.append(dict(seed=seed, chosen=label, metrics=compare(baseline, grid[chosen], grid[HARD2])))
        if oracle:
            report["oracle_diagnostics"] = oracle_diagnostics(
                episodes, baseline, grid[chosen], grid[HARD2])
    return dict(report, runs=runs, chosen_config_frequency=dict(frequency), summary=summarize(runs))


def evaluate(predictions, sims, out, seeds, presets):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if seeds < 1:
        raise ValueError("seeds must be positive")
    sims = Path(sims)
    hashes, level_stats, results = {}, {}, {}
    for name, directory in predictions.items():
        episodes = []
        level_stats[name] = {}
        for episode in pool_assign.V2:
            pred_path = Path(directory) / f"pred_{episode}.npz"
            questions_path = sims / episode / "answer_key.jsonl"
            candidates_path = sims / episode / "candidate_sources.jsonl"
            data = pool_assign.load(pred_path)
            query, candidate, level_stats[name][episode] = load_levels(
                data, questions_path, candidates_path)
            for path in (pred_path, questions_path, candidates_path):
                if str(path) not in hashes:
                    hashes[str(path)] = contracts.sha256(path)
            z = pool_assign.transform(data["scores"], method="none")
            baseline, top1 = baseline_ranks(data["scores"], z, data["answers"])
            episodes.append(dict(data, z=z, query=query, candidate=candidate,
                                 baseline=baseline, top1=top1))
        results[name] = {
            preset: evaluate_preset(episodes, probabilities, index, seeds)
            for index, (preset, probabilities) in enumerate(presets.items())
        }
    report = dict(inputs=dict(predictions=predictions, sims=str(sims), sha256=hashes),
                  level_stats=level_stats, results=results, code_identity=contracts.code_identity())
    contracts.write_json(out, report)
    for name, rows in results.items():
        for preset, result in rows.items():
            diag = result["summary"]["diagnostic_e3e4"]
            frequency = result["chosen_config_frequency"]
            chosen = ", ".join(f"{label} x{count}" for label, count in frequency.items())
            chosen_delta = diag["chosen"]["wtop5_delta"]["mean"]
            fixed_delta = diag["hard2"]["wtop5_delta"]["mean"]
            print(f"{name} {preset} {chosen} | e3+e4 delta {chosen_delta:+.5f} | hard(2) {fixed_delta:+.5f}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--sims", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--preset", action="append", metavar="NAME=Q0,Q1,Q2,Q3:C0,C1,C2,C3")
    args = parser.parse_args(argv)
    predictions = {}
    for value in args.pred:
        name, _, directory = value.partition("=")
        if not name or not directory or name in predictions:
            raise ValueError(f"expected unique NAME=DIR prediction: {value}")
        predictions[name] = directory
    presets = dict(map(parse_preset, args.preset)) if args.preset else DEFAULT_PRESETS
    if args.preset and len(presets) != len(args.preset):
        raise ValueError("duplicate preset name")
    return evaluate(predictions, args.sims, args.out, args.seeds, presets)


if __name__ == "__main__":
    main()
