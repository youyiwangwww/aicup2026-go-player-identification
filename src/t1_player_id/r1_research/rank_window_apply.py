"""Evaluate and apply a fixed V2 playing-level penalty."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from . import contracts, pool_assign
from .official_predict import POOLS
from .rank_signal import LEVELS
from .rank_window_probe import SPLITS, baseline_ranks, load_levels, noisy_levels, transform


R2_MEASURED = {
    "query": {
        1: (.392, .407, .150, .051),
        2: (.442, .407, .110, .041),
        3: (.492, .404, .080, .024),
        5: (.514, .394, .070, .022),
    },
    "candidate": (.567, .371, .050, .012),
}
V2_POOLS = ("pub2", "priv2")
NONE = {"method": "none"}
PROB_HEADER = ["key"] + [f"p_{level}" for level in LEVELS]


def validate_penalty(k, lam):
    if k < 0 or not np.isfinite(lam) or lam < 0:
        raise ValueError("k and lam must be finite and nonnegative")


def dev_episodes(directory, sims, hashes):
    episodes = []
    for episode in pool_assign.V2:
        pred = Path(directory) / f"pred_{episode}.npz"
        questions = sims / episode / "answer_key.jsonl"
        candidates = sims / episode / "candidate_sources.jsonl"
        for path in (pred, questions, candidates):
            if str(path) not in hashes:
                hashes[str(path)] = contracts.sha256(path)
        data = pool_assign.load(pred)
        unsupported = set(data["N"]) - R2_MEASURED["query"].keys()
        if unsupported:
            raise ValueError(f"unsupported N in {episode}: {unsupported}")
        query, candidate, _ = load_levels(data, questions, candidates)
        z = pool_assign.transform(data["scores"], method="none")
        before, top1 = baseline_ranks(data["scores"], z, data["answers"])
        episodes.append(dict(N=data["N"], answers=data["answers"], z=z, before=before,
                             top1=top1, query=query, candidate=candidate))
    return episodes


def dev_run(episodes, k, lam, seed=None):
    rng = None if seed is None else np.random.default_rng([20261123, seed, 35])
    rows = []
    for ep in episodes:
        query, candidate = ep["query"], ep["candidate"]
        if rng is not None:
            query = query.copy()
            for n, probabilities in R2_MEASURED["query"].items():
                mask = ep["N"] == n
                query[mask] = noisy_levels(query[mask], probabilities, rng)
            candidate = noisy_levels(candidate, R2_MEASURED["candidate"], rng)
        distance = abs(query[:, None] - candidate)
        scores = transform(ep["z"], distance, ("soft", k, lam))
        after = contracts.ranks(scores, ep["answers"])
        # The baseline uses raw scores to break ties introduced by normalization.
        if lam == 0:
            after = ep["before"]
        within = distance <= k
        rows.append(dict(N=ep["N"], before=ep["before"], after=after,
                         top1_within_k=within[np.arange(len(query)), ep["top1"]],
                         candidates_within_k=within.mean(axis=1)))
    return rows


def metrics(ranks):
    return dict(wtop5=float(contracts.weighted5(ranks).mean()), top1=float((ranks == 1).mean()))


def mean_sd(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values)))


def summarize_split(runs, split):
    before = np.concatenate([ep["before"] for ep in runs[0][split]])
    after = [np.concatenate([ep["after"] for ep in run[split]]) for run in runs]
    baseline = metrics(before)
    outcomes = [metrics(ranks) for ranks in after]
    result = dict(before=baseline, after={}, delta={})
    for metric, value in baseline.items():
        values = [outcome[metric] for outcome in outcomes]
        deltas = [after_value - value for after_value in values]
        result["after"][metric] = mean_sd(values)
        result["delta"][metric] = dict(mean_sd(deltas), per_seed=deltas)
    return result


def summarize_dev(runs):
    report = {label: summarize_split(runs, split) for label, split in SPLITS.items()}
    split = SPLITS["diagnostic_e3e4"]
    report["within_k"] = {
        field: mean_sd([np.concatenate([ep[field] for ep in run[split]]).mean()
                        for run in runs])
        for field in ("top1_within_k", "candidates_within_k")
    }
    ns = np.concatenate([ep["N"] for ep in runs[0][split]])
    before = np.concatenate([ep["before"] for ep in runs[0][split]])
    after = np.stack([np.concatenate([ep["after"] for ep in run[split]]) for run in runs])
    report["diagnostic_e3e4"]["delta_by_N"] = {
        n: (dict(wtop5=float((contracts.weighted5(after[:, mask])
                             - contracts.weighted5(before[mask])).mean()),
                 top1=float((after[:, mask] == 1).mean() - (before[mask] == 1).mean()))
            if mask.any() else None)
        for n in R2_MEASURED["query"] for mask in (ns == n,)
    }
    return report


def dev_check(predictions, sims, out, seeds=20, k=2, lam=.5):
    sims, out = Path(sims), Path(out)
    if out.exists():
        raise FileExistsError(out)
    validate_penalty(k, lam)
    if seeds < 1:
        raise ValueError("seeds must be positive")
    hashes, results = {}, {}
    for name, directory in predictions.items():
        episodes = dev_episodes(directory, sims, hashes)
        result = summarize_dev([dev_run(episodes, k, lam, seed) for seed in range(seeds)])
        result["oracle"] = summarize_dev([dev_run(episodes, k, lam)])
        results[name] = result
    report = dict(inputs=dict(predictions={name: str(path) for name, path in predictions.items()},
                              sims=str(sims), sha256=hashes),
                  k=k, lam=lam, seeds=seeds, noise_model=R2_MEASURED, results=results,
                  code_identity=contracts.code_identity())
    contracts.write_json(out, report)
    for name, result in results.items():
        selection = result["selection_e0e2"]["delta"]["wtop5"]["mean"]
        diag = result["diagnostic_e3e4"]["delta"]["wtop5"]
        within = result["within_k"]["top1_within_k"]["mean"]
        print(f"{name} e0-e2 delta {selection:+.5f} | e3+e4 delta {diag['mean']:+.5f} "
              f"(sd {diag['sd']:.5f}) | top1_within_k e3+e4 {within:.5f}")
    return report


def read_log_probs(path):
    log_probs = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            if next(reader, None) != PROB_HEADER:
                raise ValueError("invalid probability header")
            for row in reader:
                if len(row) != len(PROB_HEADER) or not row[0] or row[0] in log_probs:
                    raise ValueError(f"invalid probability row or duplicate key at line {reader.line_num}")
                values = np.array([float(value) for value in row[1:]])
                if (not np.isfinite(values).all() or (values <= 0).any()
                        or abs(values.sum() - 1) > 1e-6):
                    raise ValueError(f"invalid probabilities for {row[0]}")
                log_probs[row[0]] = np.log(values)
        except csv.Error as error:
            raise ValueError(f"invalid probability CSV: {error}") from error
    return log_probs


def game_keys(questions_path, candidates_path):
    questions, players = {}, defaultdict(list)
    with questions_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            qid = row["question_id"]
            n = int(row.get("num_games") or "")
            if n < 1 or qid in questions:
                raise ValueError(f"invalid num_games or duplicate question: {qid}")
            keys = []
            for index in range(1, n + 1):
                if not (row.get(f"sgf_{index}") or "").strip():
                    raise ValueError(f"empty sgf_{index} for {qid}")
                keys.append(f"{qid}#{index}")
            questions[qid] = keys
    with candidates_path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            players[row["player_id"]].append(row["game_id"])
    return questions, players


def aligned_levels(ids, keys, log_probs):
    return np.array([np.argmax(np.sum([log_probs[key] for key in keys[str(value)]], axis=0))
                     for value in ids])


def pool_diagnostics(ns, query, candidate, distance, before, after, k):
    def histogram(levels):
        return np.bincount(levels, minlength=len(LEVELS)).tolist()

    top1_distance = distance[np.arange(len(query)), before[:, 0]]
    within = top1_distance <= k
    groups = {int(n): ns == n for n in np.unique(ns)}
    return dict(
        query_level_histogram=histogram(query),
        query_level_histogram_by_N={n: histogram(query[mask]) for n, mask in groups.items()},
        candidate_level_histogram=histogram(candidate),
        pairs_outside_k=float((distance > k).mean()),
        candidates_within_k=float((distance <= k).mean(axis=1).mean()),
        top1_distance_histogram=dict(zip(("0", "1", "2", "3", "4+"),
                                         np.bincount(np.minimum(top1_distance, 4), minlength=5).tolist())),
        top1_within_k=float(within.mean()),
        top1_within_k_by_N={n: float(within[mask].mean()) for n, mask in groups.items()},
        top1_changes=int((before[:, 0] != after[:, 0]).sum()),
        top5_changes=int((before[:, :5] != after[:, :5]).any(axis=1).sum()),
    )


def changed_lines(source, target, question_pools):
    counts = dict.fromkeys(V2_POOLS, 0)
    old, new = (raw.splitlines(keepends=True) for raw in (source, target))
    if len(old) != len(new) or old[0] != new[0]:
        raise ValueError("submission line count or header changed")
    for original, replacement in zip(old[1:], new[1:]):
        if original == replacement:
            continue
        qid = next(csv.reader([original.decode("utf-8")]))[0]
        if qid not in question_pools:
            raise ValueError(f"non-V2 line changed: {qid}")
        counts[question_pools[qid]] += 1
    return counts


def apply(probs, probs_sha256, test_dir, candidate_dir, out, k=2, lam=.5):
    probs, test_dir, candidate_dir, out = map(Path, (probs, test_dir, candidate_dir, out))
    contracts.verify_hash(probs, probs_sha256)
    if out.exists():
        raise FileExistsError(out)
    validate_penalty(k, lam)
    log_probs = read_log_probs(probs)
    hashes = {str(probs): probs_sha256}
    # write_csv also reads the V1 files to validate the official universe.
    for question_file, candidate_file, _ in POOLS.values():
        for filename in (question_file, candidate_file):
            path = test_dir / filename
            hashes[str(path)] = contracts.sha256(path)
    keys = {pool: game_keys(*(test_dir / name for name in POOLS[pool][:2]))
            for pool in V2_POOLS}
    expected = {key for pair in keys.values() for owners in pair
                for games in owners.values() for key in games}
    missing, extra = expected - log_probs.keys(), log_probs.keys() - expected
    if missing or extra:
        raise ValueError(f"probability key mismatch: missing={len(missing)}, extra={len(extra)}")

    arrays, diagnostics, question_pools = {}, {}, {}
    for pool, (questions, players) in keys.items():
        path = candidate_dir / f"scores_{pool}.npz"
        hashes[str(path)] = contracts.sha256(path)
        data = pool_assign.load(path, official=True)
        qids, pids, scores = data["qids"], data["pids"], data["S"]
        if set(map(str, qids)) != questions.keys() or set(map(str, pids)) != players.keys():
            raise ValueError(f"{pool}: score IDs differ from official pool")
        question_pools.update(dict.fromkeys(questions, pool))
        ns = np.array([len(questions[str(qid)]) for qid in qids])
        query = aligned_levels(qids, questions, log_probs)
        candidate = aligned_levels(pids, players, log_probs)
        distance = abs(query[:, None] - candidate)
        z = pool_assign.transform(scores, method="none")
        penalised = transform(z, distance, ("soft", k, lam))
        before, after = (pool_assign.order(matrix, NONE) for matrix in (scores, penalised))
        diagnostics[pool] = pool_diagnostics(ns, query, candidate, distance, before, after, k)
        arrays[pool] = dict(S=penalised, qids=qids, pids=pids)

    source = candidate_dir / "submission_player.csv"
    hashes[str(source)] = contracts.sha256(source)
    source_bytes = source.read_bytes()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    inputs.mkdir()
    for pool, data in arrays.items():
        np.savez(inputs / f"scores_{pool}.npz", **data)
    (inputs / source.name).write_bytes(source_bytes)
    setting = out / "setting_none.json"
    contracts.write_json(setting, NONE)
    manifest = pool_assign.write_csv(candidate_dir=inputs, setting=setting, pools=list(V2_POOLS),
                                     out=out / "candidate", test_dir=test_dir)
    target = out / "candidate" / source.name
    for pool, count in changed_lines(source_bytes, target.read_bytes(), question_pools).items():
        diagnostics[pool]["changed_lines"] = count
    for path, digest in hashes.items():
        contracts.verify_hash(path, digest)
    digest = contracts.sha256(target)
    report = dict(pools=diagnostics, manifest=manifest, output_sha256=digest,
                  inputs_sha256=hashes, k=k, lam=lam, upload="NOT_PERFORMED",
                  code_identity=contracts.code_identity())
    contracts.write_json(out / "apply_report.json", report)
    for pool, stats in diagnostics.items():
        print(f"{pool} top-1 changes {stats['top1_changes']} | "
              f"E2 top1_within_k {stats['top1_within_k']:.5f} | SHA-256 {digest}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    dev = sub.add_parser("dev-check")
    dev.add_argument("--pred", action="append", required=True, metavar="NAME=DIR")
    dev.add_argument("--sims", required=True)
    dev.add_argument("--seeds", type=int, default=20)
    official = sub.add_parser("apply")
    for name in ("probs", "probs-sha256", "test-dir", "candidate-dir"):
        official.add_argument(f"--{name}", required=True)
    for command in (dev, official):
        command.add_argument("--out", required=True)
        command.add_argument("--k", type=int, default=2)
        command.add_argument("--lam", type=float, default=.5)
    args = vars(parser.parse_args(argv))
    if args.pop("command") == "apply":
        return apply(**args)
    predictions = {}
    for value in args.pop("pred"):
        name, _, directory = value.partition("=")
        if not name or not directory or name in predictions:
            raise ValueError(f"expected unique NAME=DIR prediction: {value}")
        predictions[name] = directory
    return dev_check(predictions, **args)


if __name__ == "__main__":
    main()
