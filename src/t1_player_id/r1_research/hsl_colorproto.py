"""Build aligned colour-matched prototype score signals from HSL game vectors."""
import argparse
from pathlib import Path

import numpy as np

from . import backend, contracts
from .humansl_features import ALIGN_KEYS
from .official_predict_hsl import Projection


def _settings(lam, min_games):
    if (not np.isfinite(lam) or not 0 <= lam <= 1
            or type(min_games) is not int or min_games < 1):
        raise ValueError("lam must be finite in [0, 1]; min_games must be a positive integer")


def _prototypes(hsl, prefix, ids):
    x = np.asarray(hsl[prefix+'_residual'], np.float32)
    owner = np.asarray(hsl[prefix+'_owner'])
    valid = np.asarray(hsl[prefix+'_valid'])
    color = np.asarray(hsl[prefix+'_color'])
    count = len(hsl[ids])
    if (x.ndim != 2 or x.shape[1] < 1 or owner.shape != (len(x),)
            or valid.shape != owner.shape or valid.dtype != np.bool_
            or not np.issubdtype(owner.dtype, np.integer)
            or (owner < 0).any() or (owner >= count).any()
            or color.shape != owner.shape or not np.issubdtype(color.dtype, np.integer)
            or not np.isin(color, [0, 1]).all() or not np.isfinite(x).all()):
        raise ValueError("invalid HSL residual/owner/valid/color arrays")
    x = backend.l2(x[valid])
    owner, color = owner[valid], color[valid]
    counts = np.zeros((count, 2), np.int64)
    sums = np.zeros((count, 2, x.shape[1]), np.float32)
    np.add.at(counts, (owner, color), 1)
    np.add.at(sums, (owner, color), x)
    means = sums / np.maximum(counts[..., None], 1)
    proto = backend.l2(means.reshape(-1, x.shape[1])).reshape(sums.shape)
    all_proto = backend.l2(sums.sum(axis=1) / np.maximum(counts.sum(axis=1)[:, None], 1))
    return proto, all_proto, counts


def colorproto_scores(hsl, lam=0.0, min_games=2):
    """Return float32 [query, candidate] scores and auditable fallback counts.

    Fallbacks count active query-colour/candidate combinations, excluding invalid
    candidates. They are counted even at lam=1, when both terms use all games.
    Zero-norm games/prototypes retain backend.l2's zero-vector convention.
    """
    _settings(lam, min_games)
    c, ca, cn = _prototypes(hsl, 'candidate', 'pids')
    q, _, qn = _prototypes(hsl, 'query', 'qids')
    if c.shape[-1] != q.shape[-1]:
        raise ValueError("residual dimensions mismatch")
    cv, qv = cn.sum(axis=1) > 0, qn.sum(axis=1) > 0
    scores = np.zeros((len(qn), len(cn)), np.float32)
    fallbacks = {}
    for k, name in enumerate(('black', 'white')):
        missing = cn[:, k] < min_games
        matched = np.where(missing[:, None], ca, c[:, k])
        weight = qn[:, k] / np.maximum(qn.sum(axis=1), 1)
        scores += (weight[:, None] * ((1-lam)*(q[:, k] @ matched.T)
                                     + lam*(q[:, k] @ ca.T))).astype(np.float32)
        fallbacks[name] = int((qn[:, k] > 0).sum()) * int((missing & cv).sum())
    invalid = ~qv[:, None] | ~cv[None, :]
    for i in range(len(qn)):
        scores[i, invalid[i]] = scores[i, cv].min() if qv[i] and cv.any() else 0.
    stats = dict(invalid_queries=int((~qv).sum()), invalid_candidates=int((~cv).sum()),
                 invalid_pairs=int(invalid.sum()), fallbacks=sum(fallbacks.values()),
                 fallbacks_by_color=fallbacks)
    for prefix in ('candidate', 'query'):
        mask = np.asarray(hsl[prefix+'_valid'])
        stats[prefix+'_valid_games'] = int(mask.sum())
        stats[prefix+'_invalid_games'] = int((~mask).sum())
    return scores, stats


def build(hsl, out, projection=None, projection_sha256=None, lam=0.0, min_games=2):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    values = [float(lam)] if np.isscalar(lam) else [float(v) for v in lam]
    if not values or len(set(values)) != len(values):
        raise ValueError("lam values must be nonempty and unique")
    for value in values:
        _settings(value, min_games)
    if (projection is None) != (projection_sha256 is None):
        raise ValueError("projection and SHA required together")
    paths = sorted(Path(hsl).glob('hsl_*.npz'))
    if not paths:
        raise ValueError("no HSL units found")
    inputs = {}
    proj = None
    if projection is not None:
        contracts.verify_hash(projection, projection_sha256)
        inputs[str(projection)] = contracts.sha256(projection)
        proj = Projection(projection)
        contracts.verify_hash(projection, inputs[str(projection)])
    manifests, destinations = {}, {}
    out.mkdir(parents=True, exist_ok=False)
    for value in values:
        target = out if len(values) == 1 else out / ('lam'+str(value).removesuffix('.0'))
        if target != out:
            target.mkdir(exist_ok=False)
        destinations[value] = target
        manifests[value] = dict(inputs_sha256=inputs, lam=value, min_games=min_games,
                                projection=str(projection) if projection is not None else None,
                                projection_sha256=projection_sha256, units={}, fallbacks=0,
                                fallback_count_unit='active query-colour / valid candidate pair')
    for path in paths:
        digest = contracts.sha256(path)
        inputs[str(path)] = digest
        with np.load(path, allow_pickle=False) as z:
            arrays = dict(z)
        contracts.verify_hash(path, digest)
        alignment = {key: arrays[key] for key in ALIGN_KEYS}
        if proj is not None:
            for prefix in ('candidate', 'query'):
                arrays[prefix+'_residual'] = proj.apply(arrays[prefix+'_residual'])
        unit = path.stem[len('hsl_'):]
        for value in values:
            scores, stats = colorproto_scores(arrays, value, min_games)
            target = destinations[value]/f'score_{unit}.npz'
            np.savez(target, scores=scores, **alignment)
            manifests[value]['units'][unit] = dict(input_sha256=digest, counts=stats,
                                                   output_sha256=contracts.sha256(target))
            manifests[value]['fallbacks'] += stats['fallbacks']
    for path, digest in inputs.items():
        contracts.verify_hash(path, digest)
    for value in values:
        contracts.write_json(destinations[value]/'manifest.json', manifests[value])
    return manifests[values[0]] if len(values) == 1 else manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    command = sub.add_parser('build')
    for name in ('hsl', 'out'):
        command.add_argument('--'+name, required=True)
    command.add_argument('--lam', type=float, nargs='+', default=[0.0])
    command.add_argument('--min-games', type=int, default=2)
    command.add_argument('--projection')
    command.add_argument('--projection-sha256')
    args = vars(parser.parse_args(argv))
    args.pop('command')
    return build(**args)


if __name__ == '__main__':
    main()
