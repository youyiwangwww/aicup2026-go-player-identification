"""Build and evaluate the R1 handicap-game specialist signal."""
import argparse
from collections import Counter
import csv
from functools import wraps
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from . import backend, contracts, humansl_extract_modes as extraction
from . import humansl_features as features
from . import pool_assign

V2_POOLS = ("pub2", "priv2")
SELECTION_GATE = 0.003
DIAGNOSTIC_GATE = 0
ROOT_PROPERTY = re.compile(r"\s*([A-Z]+)((?:\s*\[(?:\\[\s\S]|[^\\\]])*\])+)")
ROOT_VALUE = re.compile(r"\[(?:\\[\s\S]|[^\\\]])*\]")


def hd_of(sgf):
    """Read HD from root properties, respecting escaped SGF value characters."""
    start = re.match(r"\(\s*;", sgf) if isinstance(sgf, str) else None
    if start is None:
        raise ValueError("SGF must start with a root node")
    hd = []
    pos = start.end()
    while match := ROOT_PROPERTY.match(sgf, pos):
        if match[1] == "HD":
            hd.extend(ROOT_VALUE.findall(match[2]))
        pos = match.end()
    if sgf[pos:].lstrip()[:1] not in (";", "(", ")"):
        raise ValueError("invalid SGF root properties")
    if len(hd) != 1 or not re.fullmatch(r"\[[0-9]+\]", hd[0]):
        raise ValueError("SGF root requires exactly one HD[n]")
    return int(hd[0][1:-1])


def checked(function):
    """Expose missing and malformed inputs as command-level ValueErrors."""
    @wraps(function)
    def run(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except (FileNotFoundError, KeyError, TypeError, IndexError, csv.Error,
                EOFError, BadZipFile) as error:
            raise ValueError(f"{function.__name__}: invalid or missing input: {error}") from error
    return run


def record(hashes, path):
    hashes[str(path)] = contracts.sha256(path)
    return path


def verify_inputs(hashes):
    for path, digest in hashes.items():
        contracts.verify_hash(path, digest)


def new_output(*paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(path)


@checked
def train_list(root, training, hd, out, expect_games=530230, expect_players=6461):
    if type(hd) is not int or hd < 0:
        raise ValueError("hd must be a nonnegative integer")
    out = Path(out)
    report_path = out.with_name(out.name + ".json")
    new_output(out, report_path)
    split = Path(root)/"data/splits/r1"
    hashes = {}
    for name in ("assignments.csv", "split_manifest.json"):
        record(hashes, split/name)
    rows, provenance = extraction.select_train(root, training, expect_games, expect_players)
    counts, players, ids = Counter(), Counter(), []
    for row in rows:
        value = hd_of(row["sgf"])
        counts[value] += 1
        if value == hd:
            ids.append(row["game_id"])
            players[row["player_id"]] += 1
    if not ids:
        raise ValueError(f"no selected training games with HD[{hd}]")
    for name, key in (("assignments.csv", "assignments_sha256"),
                      ("split_manifest.json", "split_manifest_sha256")):
        if hashes[str(split/name)] != provenance[key]:
            raise ValueError(f"artifact hash mismatch: {split/name}")
    hashes.update({str(Path(training)/name): digest
                   for name, digest in provenance["raw_sha256"].items()})
    verify_inputs(hashes)
    report = dict(hd=hd, counts_by_hd=dict(sorted(counts.items())), games=len(ids),
                  players=len(players), players_ge10=sum(n >= 10 for n in players.values()),
                  provenance=provenance, inputs_sha256=hashes,
                  code_identity=contracts.code_identity())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(sorted(ids)) + "\n")
    report["sha256"] = contracts.sha256(out)
    contracts.write_json(report_path, report)
    print("games={games} players={players} players_ge10={players_ge10} sha256={sha256}".format(**report))
    return report


def ids_ok(ids):
    return (ids.ndim == 1 and ids.dtype.kind == "U" and len(ids) > 0
            and all(ids) and len(set(ids)) == len(ids))


def prototypes(emb, games, side, id_key, hd):
    ids = emb[id_key]
    residual, owner, valid = (emb[f"{side}_{key}"] for key in ("residual", "owner", "valid"))
    count = len(games)
    if (not ids_ok(ids) or residual.ndim != 2 or residual.shape[0] != count
            or residual.shape[1] == 0 or residual.dtype.kind != "f"
            or not np.isfinite(residual).all() or valid.shape != (count,)
            or valid.dtype.kind != "b" or owner.shape != (count,)
            or owner.dtype.kind not in "iu" or np.any((owner < 0) | (owner >= len(ids)))):
        raise ValueError(f"invalid {side} embedding arrays or game counts")
    mask = valid & np.array([hd_of(sgf) == hd for sgf, _ in games], dtype=bool)
    counts = np.bincount(owner[mask].astype(np.intp), minlength=len(ids))
    sums = np.zeros((len(ids), residual.shape[1]), dtype=np.float64)
    np.add.at(sums, owner[mask], residual[mask])
    return backend.l2(sums / np.maximum(counts[:, None], 1)), counts > 0, int(mask.sum())


def score_unit(enumerated, cand_games, query_games, emb, hd):
    features.align(enumerated, emb)
    cand, has_c, nc = prototypes(emb, cand_games, "candidate", "pids", hd)
    query, has_q, nq = prototypes(emb, query_games, "query", "qids", hd)
    if cand.shape[1] != query.shape[1]:
        raise ValueError("candidate/query embedding dimensions differ")
    scores = np.zeros((len(query), len(cand)), dtype=np.float32)
    if has_q.any() and has_c.sum() >= 2:
        raw = query[has_q].astype(np.float64) @ cand[has_c].astype(np.float64).T
        scores[np.ix_(has_q, has_c)] = (raw - raw.mean(1, keepdims=True)) / (raw.std(1, keepdims=True) + 1e-9)
    contracts.finite_scores(scores)
    stats = dict(questions_with_hd=int(has_q.sum()), candidates_with_hd=int(has_c.sum()),
                 masked_query_games=nq, masked_candidate_games=nc,
                 zero_rows=int((~np.any(scores, axis=1)).sum()))
    return dict(scores=scores, **{key: emb[key] for key in features.ALIGN_KEYS}), stats


def save_npz(path, arrays):
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


@checked
def signal(emb, mode, hd, out, sup=None, test_dir=None):
    if mode not in ("dev", "official") or (mode == "dev") != (sup is not None) or (
            mode == "official") != (test_dir is not None):
        raise ValueError("dev requires --sup and official requires --test-dir")
    if type(hd) is not int or hd < 0:
        raise ValueError("hd must be a nonnegative integer")
    out = Path(out)
    new_output(out)
    paths = sorted(Path(emb).glob("hsl_*.npz"))
    allowed = pool_assign.V2 if mode == "dev" else V2_POOLS
    if not paths or any(path.stem[4:] not in allowed for path in paths):
        raise ValueError(f"expected nonempty {mode} embedding units from {allowed}")
    hashes, units, results = {}, {}, {}
    for path in paths:
        unit = path.stem[4:]
        record(hashes, path)
        if mode == "dev":
            directory = Path(sup)/"sims"/unit
            for name in ("candidates.csv", "questions.csv"):
                record(hashes, directory/name)
            enumerated, cand, query = features.episode_games(directory)
        else:
            qf, cf = (record(hashes, Path(test_dir)/name) for name in extraction.POOLS[unit])
            enumerated, cand, query = extraction.enumerate_games(
                extraction.read_csv(cf), extraction.read_csv(qf))
            extraction.validate_official(unit, enumerated)
        with np.load(path, allow_pickle=False) as arrays:
            results[unit], units[unit] = score_unit(enumerated, cand, query, arrays, hd)
    verify_inputs(hashes)
    manifest = dict(mode=mode, hd=hd, inputs_sha256=hashes, units=units,
                    code_identity=contracts.code_identity())
    out.mkdir(parents=True, exist_ok=False)
    for unit, arrays in results.items():
        path = out/f"score_{unit}.npz"
        save_npz(path, arrays)
        units[unit]["sha256"] = contracts.sha256(path)
    contracts.write_json(out/"manifest.json", manifest)
    return manifest


def aligned_signal(path, base, scores):
    with np.load(path, allow_pickle=False) as arrays:
        for key in ("qids", "pids"):
            if not ids_ok(base[key]) or not np.array_equal(arrays[key], base[key]):
                raise ValueError(f"{path}: alignment mismatch: {key}")
        values = arrays["scores"]
    if values.shape != scores.shape or values.dtype.kind != "f":
        raise ValueError(f"{path}: invalid signal scores shape or dtype")
    return contracts.finite_scores(values)


def prereg_settings(path):
    spec = json.loads(path.read_text(encoding="utf-8"))["dev_evaluation"]
    expected = [f"selection(w*) - selection(0) >= {SELECTION_GATE}",
                f"diagnostic(w*) - diagnostic(0) >= {DIAGNOSTIC_GATE}"]
    if spec["adopt_if"] != expected:
        raise ValueError("preregistration adopt_if thresholds changed")
    weights = spec["weights"]
    if (not isinstance(weights, list) or any(type(w) not in (int, float) or
            not np.isfinite(w) or w < 0 for w in weights)
            or 0 not in weights or len(set(weights)) != len(weights)):
        raise ValueError("preregistration requires unique, finite nonnegative weights including 0")
    bootstrap = re.search(r"paired player-group bootstrap \((\d+) resamples, seed (\d+)\)",
                          spec["diagnostic"])
    if bootstrap is None or tuple(map(int, bootstrap.groups())) != (2000, 20261123):
        raise ValueError("preregistration bootstrap requires 2000 resamples and seed 20261123")
    return sorted(weights), *map(int, bootstrap.groups())


def subset_delta(delta, mask):
    return dict(questions=int(mask.sum()), delta=float(delta[mask].mean()) if mask.any() else None)


@checked
def evaluate(base_pred, signal, preregistration, preregistration_sha256, out):
    out, preregistration = Path(out), Path(preregistration)
    new_output(out)
    contracts.verify_hash(preregistration, preregistration_sha256)
    hashes = {str(preregistration): preregistration_sha256}
    weights, resamples, seed = prereg_settings(preregistration)
    metrics = {}
    for unit in pool_assign.V2:
        base = pool_assign.load(record(hashes, Path(base_pred)/f"pred_{unit}.npz"))
        if (base["N"].dtype.kind not in "iu" or np.any(base["N"] < 1)
                or base["group"].dtype.kind not in "Uiu" or
                not all(str(g).strip() for g in base["group"])):
            raise ValueError(f"{unit}: invalid N or player group")
        z = pool_assign.transform(base["scores"], "none")
        values = aligned_signal(record(hashes, Path(signal)/f"score_{unit}.npz"), base, z)
        points = {w: contracts.weighted5(contracts.ranks(z + w*values, base["answers"]))
                  for w in weights}
        metrics[unit] = (base, np.any(values, axis=1), points)
    results = {}
    for w in weights:
        episodes = {unit: float(points[w].mean()) for unit, (_, _, points) in metrics.items()}
        means = list(episodes.values())
        results[w] = dict(episodes=episodes, selection=float(np.mean(means[:3])),
                          diagnostic=float(np.mean(means[3:])))
    w_star = max(weights, key=lambda w: results[w]["selection"])
    selection_delta = results[w_star]["selection"] - results[0]["selection"]
    diagnostic_delta = results[w_star]["diagnostic"] - results[0]["diagnostic"]
    diagnostic = [metrics[unit] for unit in pool_assign.V2[3:]]
    before, after = (np.concatenate([points[w] for _, _, points in diagnostic]) for w in (0, w_star))
    delta = after - before
    groups = np.concatenate([base["group"] for base, _, _ in diagnostic])
    ns = np.concatenate([base["N"] for base, _, _ in diagnostic])
    has_hd = np.concatenate([has_hd for _, has_hd, _ in diagnostic])
    bootstrap = backend.paired_bootstrap(before, after, groups, seed=seed, repeats=resamples)
    ci = bootstrap["ci95"]
    decision = "ADOPT" if selection_delta >= SELECTION_GATE and diagnostic_delta >= DIAGNOSTIC_GATE else "REJECT"
    verify_inputs(hashes)
    report = dict(weights=weights, results=results, w_star=w_star, decision=decision,
                  selection_delta=selection_delta, diagnostic_delta=diagnostic_delta,
                  gates=dict(selection=SELECTION_GATE, diagnostic=DIAGNOSTIC_GATE),
                  bootstrap=bootstrap,
                  delta_by_hd=dict(with_hd=subset_delta(delta, has_hd),
                                   without_hd=subset_delta(delta, ~has_hd)),
                  delta_by_N={int(n): subset_delta(delta, ns == n) for n in np.unique(ns)},
                  inputs_sha256=hashes, code_identity=contracts.code_identity())
    out.parent.mkdir(parents=True, exist_ok=True)
    contracts.write_json(out, report)
    print(f"{decision} w*={w_star:g}")
    print(f"selection delta {selection_delta:+.6f}")
    print(f"diagnostic delta {diagnostic_delta:+.6f} | bootstrap 95% CI [{ci[0]:+.6f}, {ci[1]:+.6f}]")
    return report


@checked
def apply(decision, signal, candidate_dir, test_dir, out, weight=None):
    from .official_predict import official_universe
    from .rank_window_apply import NONE, changed_lines

    candidate_dir, test_dir, out = map(Path, (candidate_dir, test_dir, out))
    new_output(out)
    hashes = {}
    frozen = json.loads(record(hashes, Path(decision)).read_text(encoding="utf-8"))
    w_star = frozen["w_star"]
    if (frozen["decision"] not in ("ADOPT", "REJECT") or type(w_star) not in (int, float)
            or not np.isfinite(w_star) or w_star < 0):
        raise ValueError("invalid eval decision or w_star")
    explicit_zero = type(weight) in (int, float) and weight == 0
    weight = w_star if weight is None else weight
    if (type(weight) not in (int, float) or not np.isfinite(weight) or weight < 0 or
            (not explicit_zero and (frozen["decision"] != "ADOPT" or weight != w_star))):
        raise ValueError("apply requires ADOPT and weight equal to w_star, or explicit weight 0")
    source = record(hashes, candidate_dir/"submission_player.csv")
    for names in extraction.POOLS.values():
        for name in names:
            record(hashes, test_dir/name)
    source_bytes = source.read_bytes()
    universe = official_universe(test_dir)
    contracts.validate_submission(source, universe)
    arrays, question_pools = {}, {}
    for pool in V2_POOLS:
        base = pool_assign.load(record(hashes, candidate_dir/f"scores_{pool}.npz"), official=True)
        qf, cf = (test_dir/name for name in extraction.POOLS[pool])
        qids = {r["question_id"] for r in extraction.read_csv(qf)}
        pids = {r["player_id"] for r in extraction.read_csv(cf)}
        if set(base["qids"]) != qids or set(base["pids"]) != pids:
            raise ValueError(f"{pool}: score IDs differ from official pool")
        question_pools.update(dict.fromkeys(qids, pool))
        z = pool_assign.transform(base["S"], "none")
        values = aligned_signal(record(hashes, Path(signal)/f"score_{pool}.npz"), base, z)
        arrays[pool] = dict(S=contracts.finite_scores(z + weight*values),
                            qids=base["qids"], pids=base["pids"])
    verify_inputs(hashes)
    identity = contracts.code_identity()
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for pool, data in arrays.items():
            save_npz(work/f"scores_{pool}.npz", data)
        with (work/source.name).open("xb") as stream:
            stream.write(source_bytes)
        setting = work/"setting_none.json"
        contracts.write_json(setting, NONE)
        manifest = pool_assign.write_csv(work, setting, list(V2_POOLS), work/"candidate", test_dir)
        target_bytes = (work/"candidate"/source.name).read_bytes()
    if weight == 0 and target_bytes != source_bytes:
        raise ValueError("weight 0 does not reproduce the E2 CSV")
    diagnostics = manifest["pools"]
    for pool, count in changed_lines(source_bytes, target_bytes, question_pools).items():
        diagnostics[pool]["changed_lines"] = count
    verify_inputs(hashes)
    out.mkdir(parents=True, exist_ok=False)
    target = out/source.name
    with target.open("xb") as stream:
        stream.write(target_bytes)
    validation = contracts.validate_submission(target, universe)
    report = dict(pools=diagnostics, weight=weight, output_sha256=validation["sha256"],
                  validation=validation, upload="NOT_PERFORMED", inputs_sha256=hashes,
                  code_identity=identity)
    contracts.write_json(out/"apply_report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {
        "train-list": (train_list, ("root", "training")),
        "signal": (signal, ("emb",)),
        "eval": (evaluate, ("base-pred", "signal", "preregistration", "preregistration-sha256")),
        "apply": (apply, ("decision", "signal", "candidate-dir", "test-dir")),
    }
    for name, (function, required) in commands.items():
        command = sub.add_parser(name)
        command.set_defaults(function=function)
        for option in (*required, "out"):
            command.add_argument(f"--{option}", required=True)
        if name in ("train-list", "signal"):
            command.add_argument("--hd", type=int, required=True)
        if name == "train-list":
            command.add_argument("--expect-games", type=int, default=530230)
            command.add_argument("--expect-players", type=int, default=6461)
        if name == "signal":
            command.add_argument("--mode", choices=("dev", "official"), required=True)
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--sup")
            source.add_argument("--test-dir")
        if name == "apply":
            command.add_argument("--weight", type=float)
    options = vars(parser.parse_args(argv))
    options.pop("command")
    return options.pop("function")(**options)


if __name__ == "__main__":
    main()
