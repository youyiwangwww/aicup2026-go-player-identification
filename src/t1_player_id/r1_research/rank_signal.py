"""Train a playing-strength classifier and export aligned retrieval scores."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from . import contracts
from .hsl_projection import split_players
from .humansl_features import ALIGN_KEYS

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
PRIOR_FLOOR = 1e-8


def source_rank(source):
    match = re.fullmatch(r'train_(D|C|B|A|[1-6]D)\.csv', str(source))
    if match is None:
        raise ValueError(f'invalid rank source: {source}')
    return LEVELS.index(match[1])


def features(residual, scalar, scalar_valid, valid):
    r, s, sv, v = map(np.asarray, (residual, scalar, scalar_valid, valid))
    n = len(r)
    if (r.shape != (n, 384) or s.shape != (n, 6) or sv.shape != s.shape
            or sv.dtype != np.bool_ or v.shape != (n,) or v.dtype != np.bool_
            or not np.isfinite(r[v]).all() or np.isinf(s[v]).any()):
        raise ValueError('invalid game features')
    return np.concatenate((r, np.nan_to_num(s), sv.astype(np.float32)), axis=1).astype(np.float32)


def load_train(directory, manifest_sha256):
    directory = Path(directory)
    manifest_path = directory/'manifest.json'
    contracts.verify_hash(manifest_path, manifest_sha256)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('mode') != 'train':
        raise ValueError('train manifest required')
    selection_path = directory/'selection.json'
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    xs, ids, ys, hashes = [], [], [], {}
    for path in sorted(directory.glob('train_shard_*.npz')):
        meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        digest = meta['sha256']
        contracts.verify_hash(path, digest)
        if ('selection_sha256' in selection
                and meta.get('selection_sha256') != selection['selection_sha256']):
            raise ValueError('shard selection mismatch')
        if 'units' in manifest and manifest['units'].get(path.stem, {}).get('sha256') != digest:
            raise ValueError('manifest shard mismatch')
        # Deliberately do not materialize the archive: move_* can be enormous.
        with np.load(path, allow_pickle=False, mmap_mode=None) as z:
            pid, source, valid = z['player_id'], z['source'], z['valid']
            x = features(z['residual'], z['scalar'], z['scalar_valid'], valid)
            if pid.shape != (len(x),) or source.shape != pid.shape:
                raise ValueError('invalid player/source arrays')
            y = np.array([source_rank(s) for s in source], dtype=np.int64)
            xs.append(x[valid]); ids.append(pid[valid].astype(str)); ys.append(y[valid])
        contracts.verify_hash(path, digest)
        hashes[str(path)] = digest
    if not xs or not sum(map(len, xs)):
        raise ValueError('no valid training games')
    x, pid, y = np.concatenate(xs), np.concatenate(ids), np.concatenate(ys)
    for p in np.unique(pid):
        if len(np.unique(y[pid == p])) != 1:
            raise ValueError('inconsistent player ranks')
    contracts.verify_hash(manifest_path, manifest_sha256)
    return x, pid, y, dict(shards_sha256=hashes, selection_sha256=contracts.sha256(selection_path))


def log_normalize(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - (m + np.log(np.exp(x-m).sum(axis=-1, keepdims=True)))


def aggregate(logp, owner, valid, count, prior):
    """Return normalized log posteriors and the number of empty owners."""
    logp, owner, valid = np.asarray(logp), np.asarray(owner), np.asarray(valid)
    prior = np.asarray(prior, dtype=np.float64)
    if (logp.shape != (len(owner), len(prior)) or valid.shape != owner.shape
            or valid.dtype != np.bool_ or not np.issubdtype(owner.dtype, np.integer)
            or (owner < 0).any() or (owner >= count).any()
            or not np.isfinite(logp[valid]).all() or (prior <= 0).any()
            or not np.isfinite(prior).all() or not np.isclose(prior.sum(), 1)):
        raise ValueError('invalid posterior/owner/prior arrays')
    n = np.bincount(owner[valid], minlength=count)
    sums = np.zeros((count, len(prior)), dtype=np.float64)
    np.add.at(sums, owner[valid], logp[valid])
    sums -= (n[:, None]-1)*np.log(prior)
    sums[n == 0] = 0  # Explicitly uniform, not the class prior.
    return log_normalize(sums), int((n == 0).sum())


def compatibility(query, candidate, prior, block_size=256):
    # Log space avoids underflow for sharply concentrated, disjoint ranks.
    result = np.empty((len(query), len(candidate)), np.float32)
    for start in range(0, len(query), block_size):
        values = query[start:start+block_size, None, :] + candidate[None, :, :] - np.log(prior)
        m = values.max(axis=2)
        result[start:start+block_size] = m + np.log(np.exp(values-m[..., None]).sum(axis=2))
    return result


def metrics(logp, y, ids, prior):
    pred = logp.argmax(1)
    correct = []
    for pid in np.unique(ids):
        indices = np.flatnonzero(ids == pid)
        for start in range(0, len(indices)-9, 10):
            group = indices[start:start+10]
            posterior, _ = aggregate(logp[group], np.zeros(10, dtype=int), np.ones(10, bool), 1, prior)
            correct.append(int(posterior.argmax(1)[0] == y[group[0]]))
    return dict(game_accuracy=float((pred == y).mean()),
                within_one_accuracy=float((np.abs(pred-y) <= 1).mean()),
                log_loss=float(-logp[np.arange(len(y)), y].mean()),
                player_10_accuracy=float(np.mean(correct)) if correct else None,
                player_10_groups=len(correct))


def train(train_dir, train_manifest_sha256, out, val_fraction=.05, seed=42,
          device='cuda', l2_grid=(0., .001, .01), steps=150, lr=.05):
    out = Path(out)
    if out.exists() or out.with_suffix('.json').exists():
        raise FileExistsError(out)
    if (out.suffix != '.pt' or not l2_grid or not np.isfinite(l2_grid).all()
            or min(l2_grid) < 0 or steps < 1 or not np.isfinite(lr) or lr <= 0):
        raise ValueError('invalid training settings')
    x, ids, y, provenance = load_train(train_dir, train_manifest_sha256)
    pt, pv = split_players(ids, val_fraction, seed)
    mask = np.isin(ids, pt)
    mean = x[mask].mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x[mask].std(0, dtype=np.float64), 1e-6).astype(np.float32)
    counts = np.bincount(y[mask], minlength=len(LEVELS))
    prior = np.maximum(counts/counts.sum(), PRIOR_FLOOR)
    prior /= prior.sum()
    xt = torch.as_tensor((x[mask]-mean)/std, device=device)
    yt = torch.as_tensor(y[mask], device=device)
    xv = torch.as_tensor((x[~mask]-mean)/std, device=device)
    best, history = None, []
    for l2 in sorted(set(map(float, l2_grid))):
        torch.manual_seed(seed)
        model = torch.nn.Linear(396, len(LEVELS)).to(device)
        with torch.no_grad():
            model.weight.zero_(); model.bias.copy_(torch.as_tensor(np.log(prior), device=device))
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(xt), yt) + l2*model.weight.square().sum()/2
            if not torch.isfinite(loss):
                raise ValueError('nonfinite training loss')
            loss.backward(); optimizer.step()
        with torch.no_grad():
            lp = model(xv).log_softmax(1).cpu().numpy().astype(np.float64)
        report = metrics(lp, y[~mask], ids[~mask], prior)
        history.append(dict(l2=l2, metrics=report))
        if best is None or report['log_loss'] < best['metrics']['log_loss']:
            best = dict(weight=model.weight.detach().cpu().clone(),
                        bias=model.bias.detach().cpu().clone(), l2=l2, metrics=report)
    metadata = dict(levels=LEVELS, chosen_l2=best['l2'], metrics=best['metrics'],
                    validation_grid=history, players_train=pt, players_val=pv,
                    train_class_counts=counts.tolist(), prior_floor=PRIOR_FLOOR,
                    class_prior=prior.tolist(), games_train=int(mask.sum()),
                    games_val=int((~mask).sum()), device=str(device),
                    train_manifest_sha256=train_manifest_sha256, provenance=provenance,
                    seed=seed, steps=steps, lr=lr, val_fraction=val_fraction)
    contracts.verify_hash(Path(train_dir)/'manifest.json', train_manifest_sha256)
    for path, digest in provenance['shards_sha256'].items():
        contracts.verify_hash(path, digest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as f:
        torch.save(dict(type='rank_logistic', weight=best['weight'], bias=best['bias'],
                        mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                        prior=torch.from_numpy(prior), **metadata), f)
    contracts.write_json(out.with_suffix('.json'), metadata | dict(sha256=contracts.sha256(out)))
    return metadata


def load_model(path, digest):
    contracts.verify_hash(path, digest)
    model = torch.load(path, map_location='cpu', weights_only=True)
    if model.get('type') != 'rank_logistic' or model.get('levels') != LEVELS:
        raise ValueError('invalid rank model')
    for key, shape in [('weight', (10, 396)), ('bias', (10,)), ('mean', (396,)),
                       ('std', (396,)), ('prior', (10,))]:
        a = model[key].numpy()
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError('invalid rank model arrays')
    if (model['std'] <= 0).any() or (model['prior'] <= 0).any() or not np.isclose(model['prior'].sum(), 1):
        raise ValueError('invalid model std/prior')
    contracts.verify_hash(path, digest)
    return model


def score_arrays(h, model):
    posterior, stats = {}, {}
    prior = model['prior'].numpy()
    for prefix, key in [('query', 'qids'), ('candidate', 'pids')]:
        valid = h[prefix+'_valid']
        x = features(*(h[prefix+'_'+k] for k in ('residual', 'scalar', 'scalar_valid', 'valid')))
        # Invalid rows need not contain finite residuals.
        x[~valid] = 0
        lp = np.empty((len(x), 10), np.float64)
        for start in range(0, len(x), 8192):
            t = torch.from_numpy(x[start:start+8192])
            with torch.no_grad():
                lp[start:start+8192] = torch.nn.functional.linear(
                    (t-model['mean'])/model['std'], model['weight'], model['bias']).log_softmax(1).numpy()
        posterior[prefix], empty = aggregate(lp, h[prefix+'_owner'], valid, len(h[key]), prior)
        stats['invalid_'+('queries' if prefix == 'query' else 'candidates')] = empty
        stats[prefix+'_invalid_games'] = int((~valid).sum())
        stats[prefix+'_valid_games'] = int(valid.sum())
    return compatibility(posterior['query'], posterior['candidate'], prior), stats


def _oracle_ranks(path, candidate):
    result = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        key = str(row['player_id' if candidate else 'question_id'])
        levels = {source_rank(g['source']) for g in row['games']} if candidate else {LEVELS.index(row['rank'])}
        if len(levels) != 1 or key in result:
            raise ValueError('inconsistent or duplicate oracle ranks')
        result[key] = levels.pop()
    return result


def _build(hsl, out, predictor, inputs, kind):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    paths = sorted(Path(hsl).glob('hsl_*.npz'))
    if not paths:
        raise ValueError('no HSL units found')
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(type='score', signal=kind, inputs_sha256=inputs, units={})
    needed = set(ALIGN_KEYS) | {p+'_'+k for p in ('query', 'candidate')
                              for k in ('residual', 'scalar', 'scalar_valid', 'valid')}
    for path in paths:
        digest = contracts.sha256(path); inputs[str(path)] = digest
        with np.load(path, allow_pickle=False, mmap_mode=None) as z:
            keys = needed if kind == 'rank' else ALIGN_KEYS
            h = {key: z[key] for key in keys}
        for key in ('pids', 'qids'):
            if (h[key].ndim != 1 or len(h[key]) == 0
                    or len(np.unique(h[key].astype(str))) != len(h[key])):
                raise ValueError('invalid or duplicate ids')
        unit = path.stem[4:]
        scores, stats = predictor(h, unit)
        contracts.finite_scores(scores)
        contracts.verify_hash(path, digest)
        target = out/f'score_{unit}.npz'
        np.savez(target, scores=scores.astype(np.float32), **{k: h[k] for k in ALIGN_KEYS})
        manifest['units'][unit] = dict(input_sha256=digest, invalid=stats,
                                       output_sha256=contracts.sha256(target))
    for path, digest in inputs.items():
        contracts.verify_hash(path, digest)
    contracts.write_json(out/'manifest.json', manifest)
    return manifest


def score(model, model_sha256, hsl, out):
    if Path(out).exists():
        raise FileExistsError(out)
    fitted = load_model(model, model_sha256)
    return _build(hsl, out, lambda h, unit: score_arrays(h, fitted),
                  {str(model): model_sha256}, 'rank')


def oracle(sims, hsl, out, mode='exact'):
    if Path(out).exists():
        raise FileExistsError(out)
    if mode not in ('exact', 'absdiff'):
        raise ValueError('invalid oracle mode')
    inputs = {}
    def predict(h, unit):
        if re.fullmatch(r'v2_e\d+', unit) is None:
            raise ValueError('oracle requires dev v2_eK units')
        ranks = []
        for candidate, key, filename in [(False, 'qids', 'answer_key.jsonl'),
                                         (True, 'pids', 'candidate_sources.jsonl')]:
            path = Path(sims)/unit/filename
            inputs[str(path)] = contracts.sha256(path)
            mapping = _oracle_ranks(path, candidate)
            ids = h[key].astype(str)
            if set(mapping) != set(ids):
                raise ValueError('oracle ids mismatch')
            ranks.append(np.array([mapping[i] for i in ids]))
        delta = np.abs(ranks[0][:, None]-ranks[1][None, :])
        return ((delta == 0) if mode == 'exact' else -delta), {}
    return _build(hsl, out, predict, inputs, 'oracle_'+mode)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    for name in ('train-dir', 'train-manifest-sha256', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--val-fraction', type=float, default=.05)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    p.add_argument('--l2-grid', type=float, nargs='+', default=[0., .001, .01])
    p.add_argument('--steps', type=int, default=150)
    p.add_argument('--lr', type=float, default=.05)
    p = sub.add_parser('score')
    for name in ('model', 'model-sha256', 'hsl', 'out'):
        p.add_argument('--'+name, required=True)
    p = sub.add_parser('oracle')
    for name in ('sims', 'hsl', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--mode', choices=('exact', 'absdiff'), default='exact')
    args = vars(parser.parse_args(argv))
    return globals()[args.pop('command')](**args)


if __name__ == '__main__':
    main()
