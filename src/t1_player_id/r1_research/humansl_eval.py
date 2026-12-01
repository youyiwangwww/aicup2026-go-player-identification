"""CPU-only preregistered S8 third-signal evaluation on development episodes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import backend, matched_eval
from .contracts import SELECTION, ranks, weighted5, sha256, verify_hash, write_json
from .humansl_features import align, EPISODES

BETAS = (0, 0.05, 0.1, 0.2, 0.3, 0.5)
CAUTION = ("beta selected on v2_e0..e2 (optimistic selection bias); v2_e3..e4 are "
           "previously used development diagnostics, not independent confirmation")


def hsl_scores(hsl):
    def means(prefix, count):
        residual = np.asarray(hsl[prefix+"_residual"], np.float32)
        owner = np.asarray(hsl[prefix+"_owner"])
        valid = np.asarray(hsl[prefix+"_valid"])
        if (residual.ndim != 2 or owner.shape != (len(residual),) or valid.shape != owner.shape
                or valid.dtype != np.bool_ or not np.issubdtype(owner.dtype, np.integer)
                or (owner < 0).any() or (owner >= count).any()
                or not np.isfinite(residual).all()):
            raise ValueError("invalid HSL residual/owner/valid arrays")
        sums = np.zeros((count, residual.shape[1]), np.float32)
        np.add.at(sums, owner[valid], residual[valid])
        counts = np.bincount(owner[valid], minlength=count)
        return backend.l2(sums/np.maximum(counts[:, None], 1)), counts > 0
    c, cv = means("candidate", len(hsl["pids"]))
    q, qv = means("query", len(hsl["qids"]))
    scores = q @ c.T
    invalid = ~qv[:, None] | ~cv[None, :]
    # Compute the floor from valid candidates, never from zero-filled placeholders.
    for i in range(len(q)):
        floor = float(scores[i, cv].min()) if qv[i] and cv.any() else 0.0
        scores[i, invalid[i]] = floor
    return scores, {"invalid_queries": int((~qv).sum()),
                    "invalid_candidates": int((~cv).sum()), "invalid_pairs": int(invalid.sum())}


def predictions(base, hsl, beta):
    return {ep: p + beta*backend.z(hsl[ep]) if ep in hsl and ep.startswith("v2_") else p.copy()
            for ep, p in base.items()}


def metric(data, pred, eps):
    return float(np.mean([weighted5(ranks(pred[ep], data[ep]["a"])).mean() for ep in eps]))


def beta_grid(betas):
    betas = tuple(betas)
    if (0 not in betas or any(not np.isfinite(b) or b < 0 for b in betas)
            or len(set(betas)) != len(betas)):
        raise ValueError("betas must include 0 and be unique finite nonnegative numbers")
    return tuple(sorted(betas))


def choose_beta(data, base, hsl, betas=BETAS):
    betas = beta_grid(betas)
    if not set(SELECTION["v2"]) <= set(hsl):
        raise ValueError("all V2 selection episodes required")
    values = {str(b): metric(data, predictions(base, hsl, b), SELECTION["v2"]) for b in betas}
    return max(betas, key=lambda b: (values[str(b)], -b)), values


def decision(selection_delta, diagnostic_delta):
    present = bool(selection_delta >= 0.005 and diagnostic_delta > 0)
    return {"signal_present": present, "status": "SIGNAL_PRESENT_EXPAND" if present else "STOP_S8",
            "v2_selection_delta": float(selection_delta), "diag_e3e4_delta": float(diagnostic_delta),
            "caution": CAUTION}


def run(sup, real, nn_scores, hsl, preregistration, preregistration_sha256, out, betas=BETAS):
    betas = beta_grid(betas)
    out, hsl = Path(out), Path(hsl)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    verify_hash(preregistration, preregistration_sha256)
    prereg = Path(preregistration).read_bytes()
    json.loads(prereg)
    if hashlib.sha256(prereg).hexdigest() != preregistration_sha256:
        raise ValueError("preregistration changed during verification")
    data = matched_eval.read_data(sup, real, nn_scores)
    recipe, base = matched_eval.original_recipe(data)
    signals, invalid, hashes = {}, {}, {}
    for ep in EPISODES:
        path = hsl/f"hsl_{ep}.npz"
        if not path.exists():
            continue
        hashes[ep] = sha256(path)
        with np.load(path, allow_pickle=False) as z:
            align(z, data[ep])
            signals[ep], invalid[ep] = hsl_scores(z)
        if signals[ep].shape != base[ep].shape:
            raise ValueError("HSL score shape mismatch")
        verify_hash(path, hashes[ep])
    if not {"v2_e3", "v2_e4"} <= set(signals):
        raise ValueError("both V2 diagnostic episodes required")
    beta, selection = choose_beta(data, base, signals, betas)
    pred = predictions(base, signals, beta)
    out.mkdir(parents=True, exist_ok=False)
    (out/"preregistration.json").write_bytes(prereg)
    write_json(out/"base_recipe.json", recipe)
    matched_eval.paired_report(data, pred, data, base, out/"s8_vs_s2d.json")
    eps = ("v2_e3", "v2_e4")
    def per_query(p):
        return np.concatenate([weighted5(ranks(p[e], data[e]["a"])) for e in eps])
    diagnostic = backend.paired_bootstrap(per_query(base), per_query(pred),
                                        np.concatenate([data[e]["group"] for e in eps]))
    selection_delta = metric(data, pred, SELECTION["v2"])-metric(data, base, SELECTION["v2"])
    result = decision(selection_delta, diagnostic["delta"]) | {"beta": beta}
    write_json(out/"diagnostic_e3e4.json", diagnostic | {"caution": CAUTION})
    write_json(out/"hsl_report.json", {"selection_by_beta": selection, "beta": beta,
               "hsl_wtop5": {ep: metric(data, signals, [ep]) for ep in signals},
               "invalid": invalid, "hsl_sha256": hashes, "caution": CAUTION})
    write_json(out/"decision.json", result)
    write_json(out/"artifacts.json", {"files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
               "program_sha256": sha256(__file__),
               "self_exclusion": "artifacts.json excluded to avoid circular self-hashing"})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sup", "real", "nn-scores", "hsl", "preregistration", "preregistration-sha256", "out"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--betas", type=float, nargs="+", default=BETAS)
    return run(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
