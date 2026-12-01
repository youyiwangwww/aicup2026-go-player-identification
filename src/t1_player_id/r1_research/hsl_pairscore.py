"""Build aligned player scores by aggregating opponent game-pair cosines."""
import argparse
from pathlib import Path

import numpy as np

from . import backend, contracts
from .humansl_features import ALIGN_KEYS
from .official_predict_hsl import Projection


def pair_scores(hsl, agg="maxmean", k=1, tau=.05, block_size=256):
    if (agg not in ("maxmean", "topk_softmax") or type(k) is not int or k < 1
            or not np.isfinite(tau) or tau <= 0 or block_size < 1):
        raise ValueError("invalid aggregation settings")
    vectors, owners, valid = {}, {}, {}
    for prefix, ids in (("candidate", "pids"), ("query", "qids")):
        x = np.asarray(hsl[prefix+"_residual"], np.float32)
        owner = np.asarray(hsl[prefix+"_owner"])
        mask = np.asarray(hsl[prefix+"_valid"])
        if (x.ndim != 2 or owner.shape != (len(x),) or mask.shape != owner.shape
                or mask.dtype != np.bool_ or not np.issubdtype(owner.dtype, np.integer)
                or (owner < 0).any() or (owner >= len(hsl[ids])).any()
                or not np.isfinite(x).all()):
            raise ValueError("invalid HSL residual/owner/valid arrays")
        vectors[prefix] = backend.l2(x[mask]).astype(np.float32)
        owners[prefix] = owner[mask]
        valid[prefix] = np.bincount(owner[mask], minlength=len(hsl[ids])) > 0
    c, q = vectors['candidate'], vectors['query']
    if c.shape[1] != q.shape[1]:
        raise ValueError("residual dimensions mismatch")
    cv, qv = valid['candidate'], valid['query']
    scores = np.zeros((len(qv), len(cv)), np.float32)
    counts = np.bincount(owners['query'], minlength=len(qv))
    for j in np.flatnonzero(cv):
        games = c[owners['candidate'] == j]
        for start in range(0, len(q), block_size):
            cosine = q[start:start+block_size] @ games.T
            if agg == 'maxmean':
                n = min(k, len(games))
                values = np.partition(cosine, len(games)-n, axis=1)[:, -n:].mean(axis=1)
            else:
                # Subtract before division: stable even at very small tau.
                maximum = cosine.max(axis=1)
                values = maximum + tau*np.log(np.exp(
                    (cosine-maximum[:, None])/tau).sum(axis=1))
            np.add.at(scores[:, j], owners['query'][start:start+block_size], values)
    scores /= np.maximum(counts[:, None], 1)
    invalid = ~qv[:, None] | ~cv[None, :]
    for i in range(len(qv)):
        scores[i, invalid[i]] = scores[i, cv].min() if qv[i] and cv.any() else 0.
    stats = dict(invalid_queries=int((~qv).sum()), invalid_candidates=int((~cv).sum()),
                 invalid_pairs=int(invalid.sum()))
    for prefix in ('candidate', 'query'):
        mask = np.asarray(hsl[prefix+'_valid'])
        stats[prefix+'_invalid_games'] = int((~mask).sum())
        stats[prefix+'_valid_games'] = int(mask.sum())
    return scores, stats


def build(hsl, out, projection=None, projection_sha256=None, agg="maxmean", k=1, tau=.05):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    if (projection is None) != (projection_sha256 is None):
        raise ValueError("projection and SHA required together")
    # Validate settings even if the input directory is empty.
    if agg not in ('maxmean', 'topk_softmax') or type(k) is not int or k < 1 or not np.isfinite(tau) or tau <= 0:
        raise ValueError("invalid aggregation settings")
    paths = sorted(Path(hsl).glob('hsl_*.npz'))
    if not paths:
        raise ValueError("no HSL units found")
    inputs = {}
    proj = None
    if projection is not None:
        contracts.verify_hash(projection, projection_sha256)
        inputs[str(projection)] = projection_sha256
        proj = Projection(projection)
        contracts.verify_hash(projection, projection_sha256)
    manifest = dict(inputs_sha256=inputs, projection=str(projection) if projection else None,
                    projection_sha256=projection_sha256, agg=agg, k=k, tau=tau, units={})
    out.mkdir(parents=True, exist_ok=False)
    for path in paths:
        digest = contracts.sha256(path)
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        alignment = {key: arrays[key] for key in ALIGN_KEYS}
        if proj is not None:
            for prefix in ('candidate', 'query'):
                arrays[prefix+'_residual'] = proj.apply(arrays[prefix+'_residual'])
        scores, invalid = pair_scores(arrays, agg, k, tau)
        contracts.verify_hash(path, digest)
        unit = path.stem[len('hsl_'):]
        target = out/f'score_{unit}.npz'
        np.savez(target, scores=scores, **alignment)
        manifest['units'][unit] = dict(input_sha256=digest, invalid=invalid,
                                       output_sha256=contracts.sha256(target))
    for path, digest in inputs.items():
        contracts.verify_hash(path, digest)
    contracts.write_json(out/'manifest.json', manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    command = sub.add_parser('build')
    for name in ('hsl', 'out'):
        command.add_argument('--'+name, required=True)
    command.add_argument('--projection')
    command.add_argument('--projection-sha256')
    command.add_argument('--agg', choices=('maxmean', 'topk_softmax'), default='maxmean')
    command.add_argument('--k', type=int, default=1)
    command.add_argument('--tau', type=float, default=.05)
    args = vars(parser.parse_args(argv)); args.pop('command')
    return build(**args)


if __name__ == '__main__':
    main()
