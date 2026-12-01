"""Preregistered multi-signal HSL development evaluation and official inference."""
import argparse
import csv
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np

from . import backend, contracts, humansl_eval as E, matched_eval
from . import official_predict_hsl as O
from .humansl_features import align

WEIGHTS = (0, .5, 1, 1.5, 2, 3, 4)
CAUTION = E.CAUTION
V2 = tuple(f"v2_e{i}" for i in range(5))


def declarations(items, projections=False):
    result = {}
    for item in items or ():
        parts = item.split("=", 1)
        if len(parts) != 2 or not re.fullmatch(r"[A-Za-z0-9_]+", parts[0]) or parts[0] in result:
            raise ValueError("invalid or duplicate signal declaration")
        name, value = parts
        if projections:
            value = value.rsplit("=", 1)
            if len(value) != 2 or not all(value):
                raise ValueError("projection requires NAME=PATH=SHA256")
        elif not value:
            raise ValueError("signal directory required")
        result[name] = value
    return result


def predictions(base, signals, weights):
    pred = {ep: score.copy() for ep, score in base.items()}
    for signal, weight in zip(signals, weights):
        if weight != 0:
            for ep in V2:
                pred[ep] = pred[ep] + weight*signal[ep]
    return pred


def load_score(path, expected, shape):
    with np.load(path, allow_pickle=False) as z:
        align(z, expected)
        scores = z["scores"].copy()
    if scores.shape != shape:
        raise ValueError("score signal shape mismatch")
    contracts.finite_scores(scores)
    return scores


def run(sup, real, nn_scores, preregistration, preregistration_sha256, out,
        signal, min_selection, min_diag, projection=(), weights=WEIGHTS, reference=None,
        score_signal=(), save_pred=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if save_pred is not None:
        save_pred = Path(save_pred)
        if save_pred.exists():
            raise FileExistsError(f"output already exists: {save_pred}")
        if save_pred.resolve() == out.resolve():
            raise ValueError("save-pred and out must differ")
    dirs = declarations(signal)
    score_dirs = declarations(score_signal)
    if set(dirs) & set(score_dirs):
        raise ValueError("duplicate signal declaration")
    hsl_names = set(dirs)
    dirs.update(score_dirs)
    projections = declarations(projection, True)
    if not dirs or not set(projections) <= hsl_names or (reference is not None and reference not in dirs):
        raise ValueError("signals required; projections and reference must name declared signals")
    weights = E.beta_grid(weights)
    if len(weights)**len(dirs) > 20000:
        raise ValueError("grid exceeds 20000 combinations")
    if not np.isfinite([min_selection, min_diag]).all():
        raise ValueError("finite thresholds required")
    contracts.verify_hash(preregistration, preregistration_sha256)
    prereg = Path(preregistration).read_bytes()
    json.loads(prereg)
    if hashlib.sha256(prereg).hexdigest() != preregistration_sha256:
        raise ValueError("preregistration changed during verification")
    inputs = {str(preregistration): preregistration_sha256}
    data = matched_eval.read_data(sup, real, nn_scores)
    recipe, base = matched_eval.original_recipe(data)
    signals, details = [], {}
    for name, directory in dirs.items():
        signal_type = "score" if name in score_dirs else "hsl"
        proj = None
        if name in projections:
            path, digest = projections[name]
            contracts.verify_hash(path, digest)
            inputs[str(path)] = digest
            proj = O.Projection(path)
            contracts.verify_hash(path, digest)
        scores, hashes, invalid = {}, {}, {}
        for ep in V2:
            path = Path(directory)/f"{signal_type}_{ep}.npz"
            if not path.is_file():
                raise ValueError(f"missing V2 episode for {name}: {ep}")
            digest = contracts.sha256(path)
            inputs[str(path)] = hashes[ep] = digest
            if signal_type == "score":
                score = load_score(path, data[ep], base[ep].shape)
            else:
                with np.load(path, allow_pickle=False) as z:
                    align(z, data[ep])
                    h = dict(z)
                if proj is not None:
                    for prefix in ("candidate", "query"):
                        h[prefix+"_residual"] = proj.apply(h[prefix+"_residual"])
                score, invalid[ep] = E.hsl_scores(h)
            if score.shape != base[ep].shape:
                raise ValueError("HSL score shape mismatch")
            contracts.verify_hash(path, digest)
            scores[ep] = backend.z(score)
        signals.append(scores)
        details[name] = dict(type=signal_type, dir=str(directory), sha256=hashes, invalid=invalid,
                             projection=projections.get(name))
    def value(ws):
        return E.metric(data, predictions(base, signals, ws), contracts.SELECTION["v2"])
    rows = [dict(weights=list(ws), selection=value(ws)) for ws in itertools.product(weights, repeat=len(dirs))]
    rows.sort(key=lambda row: (-row["selection"], sum(row["weights"]), tuple(row["weights"])))
    chosen = rows[0]
    singles = {}
    for i, name in enumerate(dirs):
        values = {}
        for w in weights:
            ws = [0]*len(dirs); ws[i] = w
            values[str(w)] = value(ws)
        best = max(weights, key=lambda w: (values[str(w)], -w))
        singles[name] = dict(weight=best, selection=values[str(best)], selection_by_weight=values)
    pred = predictions(base, signals, chosen["weights"])
    if save_pred is not None:
        # Metrics and exported scores must use exactly the same precision.
        pred = {ep: score.astype(np.float32) for ep, score in pred.items()}
        chosen["selection"] = E.metric(data, pred, contracts.SELECTION["v2"])
    def bootstrap(before, after, eps):
        def per_query(p):
            return np.concatenate([contracts.weighted5(contracts.ranks(p[e], data[e]["a"])) for e in eps])
        return backend.paired_bootstrap(per_query(before), per_query(after),
                                        np.concatenate([data[e]["group"] for e in eps]))
    diagnostic = bootstrap(base, pred, V2[3:])
    vs_reference = None
    if reference is not None:
        ws = [0]*len(dirs); ws[list(dirs).index(reference)] = singles[reference]["weight"]
        ref = predictions(base, signals, ws)
        vs_reference = dict(name=reference, weight=singles[reference]["weight"],
                            diagnostic_e3e4=bootstrap(ref, pred, V2[3:]),
                            selection=bootstrap(ref, pred, contracts.SELECTION["v2"]))
    result = dict(adopt=bool(chosen["selection"] >= min_selection and diagnostic["delta"] >= min_diag),
                  weights=dict(zip(dirs, chosen["weights"])), selection=chosen["selection"],
                  selection_base=E.metric(data, base, contracts.SELECTION["v2"]),
                  diag_e3e4_delta=diagnostic["delta"], vs_reference=vs_reference,
                  min_selection=min_selection, min_diag=min_diag, caution=CAUTION)
    for path, digest in inputs.items():
        contracts.verify_hash(path, digest)
    if save_pred is not None:
        save_pred.mkdir(parents=True, exist_ok=False)
        for ep, score in pred.items():
            np.savez(save_pred/f"pred_{ep}.npz", scores=score,
                     answers=data[ep]["a"], **{k: data[ep][k] for k in
                     ("qids", "pids", "N", "color", "group")})
        contracts.write_json(save_pred/"manifest.json", dict(
            weights=result["weights"], episodes=list(pred),
            files={p.name: contracts.sha256(p) for p in sorted(save_pred.glob("*.npz"))}))
    out.mkdir(parents=True, exist_ok=False)
    (out/"preregistration.json").write_bytes(prereg)
    contracts.write_json(out/"base_recipe.json", recipe)
    matched_eval.paired_report(data, pred, data, base, out/"ensemble_vs_base.json")
    contracts.write_json(out/"diagnostic_e3e4.json", diagnostic | dict(caution=CAUTION))
    contracts.write_json(out/"ensemble_report.json", dict(top_grid=rows[:20], single_best=singles,
                         signals=details, projections=projections, caution=CAUTION))
    contracts.write_json(out/"decision.json", result)
    contracts.write_json(out/"artifacts.json", dict(
        files={p.name: contracts.sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        program_sha256=contracts.sha256(__file__),
        self_exclusion="artifacts.json excluded to avoid circular self-hashing"))
    return result


def predict(test_dir, checkpoint, checkpoint_sha256, fusion, fusion_sha256, out,
            spec, spec_sha256, device="cuda"):
    out, test_dir = Path(out), Path(test_dir)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    inputs = {}
    def register(path, digest):
        path = str(path)
        if path in inputs and inputs[path] != digest:
            raise ValueError(f"conflicting input hashes: {path}")
        contracts.verify_hash(path, digest)
        inputs[path] = digest
    for path, digest in ((spec, spec_sha256), (checkpoint, checkpoint_sha256), (fusion, fusion_sha256)):
        register(path, digest)
    config = json.loads(Path(spec).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or set(config) != {"v1", "v2"}:
        raise ValueError("spec requires v1 and v2 lists")
    prepared = {}
    for kind, entries in config.items():
        if not isinstance(entries, list):
            raise ValueError("spec entries must be lists")
        seen = set(); prepared[kind] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("invalid spec entry")
            name, w = entry.get("name"), entry.get("weight")
            if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", name)
                    or name in seen or isinstance(w, bool) or not isinstance(w, (int, float)) or not np.isfinite(w)):
                raise ValueError("unique signal names and finite weights required")
            seen.add(name)
            signal_type = entry.get("type", "hsl")
            if signal_type not in ("hsl", "score"):
                raise ValueError("unknown signal type")
            if signal_type == "score" and (entry.get("projection") is not None
                                           or entry.get("projection_sha256") is not None):
                raise ValueError("score projection must be null")
            if w == 0:
                continue
            directory = Path(entry["dir"])
            register(directory/"manifest.json", entry["manifest_sha256"])
            json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
            path, digest = entry.get("projection"), entry.get("projection_sha256")
            if (path is None) != (digest is None):
                raise ValueError("projection and SHA required together")
            proj = None
            if path is not None:
                register(path, digest)
                proj = O.Projection(path)
            prepared[kind].append((name, w, directory, proj, signal_type))
    ck = O.torch.load(checkpoint, map_location="cpu", weights_only=False); cfg = ck["cfg"]
    model = O.TS.Enc(cfg["L"], cfg["d"], cfg["layers"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    T = O.TS.sym_tables().to(device)
    frozen = json.loads(Path(fusion).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    rows, pools, score_hashes = [], {}, {}
    for pool, (qf, cf, kind) in O.POOLS.items():
        for filename in (qf, cf):
            path = test_dir/filename
            register(path, contracts.sha256(path))
        pids, qids, S, rule = O.base_scores(pool, test_dir, model, cfg, T, frozen, device)
        matrices, records = {}, []
        for name, weight, directory, proj, signal_type in prepared[kind]:
            path = directory/f"{signal_type}_{pool}.npz"
            digest = contracts.sha256(path); register(path, digest)
            expected, _, _, _ = O.enumerate_pool(test_dir, pool, cfg["L"])
            if signal_type == "score":
                if (not np.array_equal(expected['pids'], pids)
                        or not np.array_equal(expected['qids'], qids)):
                    raise ValueError("base score alignment mismatch")
                score = load_score(path, expected, S.shape)
                counts = None
            else:
                score, counts = O.load_hsl(path, expected, proj)
            contracts.verify_hash(path, digest)
            S = S + weight*backend.z(score)
            matrices[signal_type+"_"+name] = score
            records.append(dict(name=name, type=signal_type, weight=weight, file=str(path), sha256=digest, counts=counts))
        contracts.finite_scores(S)
        top = np.argsort(-S, 1, kind="stable")[:, :5]
        rows.extend([q]+[pids[j] for j in top[i]] for i, q in enumerate(qids))
        pools[pool] = dict(rule=rule, entries=records, questions=len(qids), candidates=len(pids),
                          margin_top1_top2_median=float(np.median(np.sort(S, 1)[:, -1]-np.sort(S, 1)[:, -2])))
        path = out/f"scores_{pool}.npz"
        np.savez(path, S=S, pids=pids, qids=qids, **matrices)
        score_hashes[path.name] = contracts.sha256(path)
    path = out/"submission_player.csv"
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(contracts.HEADER); writer.writerows(rows)
    validation = contracts.validate_submission(path, O.official_predict.official_universe(test_dir))
    for filename, digest in inputs.items():
        contracts.verify_hash(filename, digest)
    manifest = dict(inputs_sha256=inputs, pools=pools, validation=validation,
                    output_sha256=contracts.sha256(path), scores_sha256=score_hashes, upload="NOT_PERFORMED")
    contracts.write_json(out/"manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval")
    for name in ("sup", "real", "nn-scores", "preregistration", "preregistration-sha256", "out"):
        ev.add_argument("--"+name, required=True)
    ev.add_argument("--signal", action="append", default=[])
    ev.add_argument("--score-signal", action="append", default=[])
    ev.add_argument("--projection", action="append", default=[])
    ev.add_argument("--weights", type=float, nargs="+", default=WEIGHTS)
    ev.add_argument("--reference")
    ev.add_argument("--save-pred")
    for name in ("min-selection", "min-diag"):
        ev.add_argument("--"+name, required=True, type=float)
    pr = sub.add_parser("predict")
    for name in ("test-dir", "checkpoint", "checkpoint-sha256", "fusion", "fusion-sha256", "out", "spec", "spec-sha256"):
        pr.add_argument("--"+name, required=True)
    pr.add_argument("--device", default="cuda")
    args = vars(parser.parse_args(argv)); command = args.pop("command")
    return (run if command == "eval" else predict)(**args)


if __name__ == "__main__":
    main()
