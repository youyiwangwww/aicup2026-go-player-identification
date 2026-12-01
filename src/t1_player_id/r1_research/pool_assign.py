"""Pool-level soft assignment; local evaluation and submission files only."""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from . import backend, contracts

V2 = tuple(f"v2_e{i}" for i in range(5))


def logsumexp(x, axis):
    m = x.max(axis=axis, keepdims=True)
    return m + np.log(np.exp(x-m).sum(axis=axis, keepdims=True))


def transform(scores, method="none", tau=1., cap=1., iters=50):
    scores = contracts.finite_scores(np.asarray(scores, dtype=np.float64))
    if method not in ("none", "sinkhorn", "dualsoftmax"):
        raise ValueError("unknown method")
    if not np.isfinite([tau, cap]).all() or tau <= 0 or cap <= 0:
        raise ValueError("positive finite tau and cap required")
    if isinstance(iters, bool) or int(iters) != iters or iters < 1:
        raise ValueError("positive integer iters required")
    z = backend.z(scores)
    if method == "none":
        return z
    x = z/tau
    if not np.isfinite(x).all():
        raise ValueError("temperature is too small")
    if method == "dualsoftmax":
        return (x-logsumexp(x, 1)) + (x-logsumexp(x, 0))
    x = x-x.max(1, keepdims=True)
    for _ in range(iters):
        x -= logsumexp(x, 1)
        x -= np.maximum(0., logsumexp(x, 0)-np.log(cap))
    x -= logsumexp(x, 1)
    return np.maximum(x, np.log(1e-300))


def order(scores, setting):
    s = contracts.finite_scores(np.asarray(scores, dtype=np.float64))
    t = transform(s, **setting)
    return np.lexsort((np.broadcast_to(np.arange(s.shape[1]), s.shape), -s, -t), axis=1)


def load(path, official=False):
    with np.load(path, allow_pickle=False) as archive:
        d = {k: archive[k].copy() for k in archive.files}
    s = contracts.finite_scores(d["S" if official else "scores"])
    if d['qids'].shape != (s.shape[0],) or d['pids'].shape != (s.shape[1],):
        raise ValueError("score/ID shape mismatch")
    for key in ('qids', 'pids'):
        if len(set(map(str, d[key]))) != len(d[key]):
            raise ValueError("duplicate IDs")
    if not official:
        contracts.ranks(s, d['answers'])
        for key in ('N', 'color', 'group'):
            if d[key].shape != (s.shape[0],):
                raise ValueError("metadata shape mismatch")
    return d


def per_question(d, setting):
    ranking = order(d['scores'], setting)
    ranks = np.argmax(ranking == d['answers'][:, None], axis=1)+1
    return contracts.weighted5(ranks), (ranks == 1).astype(float), ranking[:, 0]


def metric(w, t):
    return dict(wtop5=float(np.mean(w)), top1=float(np.mean(t)), questions=len(w))


def selection_key(row):
    s = row['setting']
    return (-row['selection']['wtop5'], s['method'] != 'none', -s['tau'], -s['cap'], s['method'])


def evaluate(pred, out, methods=('sinkhorn', 'dualsoftmax'),
             taus=(.05, .1, .2, .3, .5, 1.), caps=(1., 1.5, 2.), iters=50):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    data = {ep: load(Path(pred)/f'pred_{ep}.npz') for ep in V2}
    settings = [dict(method='none', tau=1., cap=1., iters=iters)]
    for method in dict.fromkeys(methods):
        if method not in ('sinkhorn', 'dualsoftmax', 'none'):
            raise ValueError('unknown method')
        if method == 'none':
            continue
        for tau in taus:
            for cap in (caps if method == 'sinkhorn' else (max(caps),)):
                settings.append(dict(method=method, tau=tau, cap=cap, iters=iters))
    if len(taus) == 0 or len(caps) == 0:
        raise ValueError('nonempty grids required')
    def results(setting):
        return {ep: per_question(d, setting) for ep, d in data.items()}
    def pooled(r, eps):
        return metric(np.concatenate([r[e][0] for e in eps]), np.concatenate([r[e][1] for e in eps]))
    rows = []
    for setting in settings:
        r = results(setting)
        rows.append(dict(setting=setting, selection=pooled(r, V2[:3]),
                         episodes={e: metric(*r[e][:2]) for e in V2}))
    chosen = min(rows, key=selection_key)['setting']
    before, after = results(settings[0]), results(chosen)
    comparisons = {}
    for label, eps in (('selection_e0e2', V2[:3]), ('diagnostic_e3e4', V2[3:])):
        comparisons[label] = dict(before=pooled(before, eps), after=pooled(after, eps))
        comparisons[label]['by_N'] = {}
        comparisons[label]['by_color'] = {}
        for key, field in (('N', 'by_N'), ('color', 'by_color')):
            values = np.concatenate([data[e][key] for e in eps])
            for value in np.unique(values):
                mask = values == value
                comparisons[label][field][str(value)] = {
                    name: metric(np.concatenate([r[e][0] for e in eps])[mask],
                                 np.concatenate([r[e][1] for e in eps])[mask])
                    for name, r in (('before', before), ('after', after))}
    bootstrap = backend.paired_bootstrap(
        np.concatenate([before[e][0] for e in V2[3:]]),
        np.concatenate([after[e][0] for e in V2[3:]]),
        np.concatenate([data[e]['group'] for e in V2[3:]]))
    report = dict(setting=chosen, grid=rows, comparisons=comparisons, bootstrap=bootstrap,
                  distinct_top1={e: dict(before=len(set(before[e][2])), after=len(set(after[e][2])),
                                         truth=len(set(data[e]['answers']))) for e in V2})
    contracts.write_json(out, report)
    return report


def read_setting(path):
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    s = d.get('setting', d)
    if not isinstance(s, dict) or set(s)-{'method', 'tau', 'cap', 'iters'} or 'method' not in s:
        raise ValueError('invalid setting')
    transform(np.zeros((1, 1)), **s)
    return s


def top_rows(d, setting):
    if len(d['pids']) < 5:
        raise ValueError('at least five candidates required')
    ix = order(d['S'], setting)[:, :5]
    return [[str(q)]+[str(d['pids'][j]) for j in ix[i]] for i, q in enumerate(d['qids'])]


def apply(scores, setting, out_dir):
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    s = read_setting(setting)
    d = load(scores, official=True)
    rows = top_rows(d, s)
    pool = Path(scores).stem.removeprefix('scores_')
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/f'assigned_{pool}.npz', S=transform(d['S'], **s), pids=d['pids'], qids=d['qids'])
    with (out/f'top5_{pool}.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(contracts.HEADER)
        writer.writerows(rows)


def write_csv(candidate_dir, setting, pools, out, test_dir=None):
    root, out = Path(candidate_dir), Path(out)
    if out.exists():
        raise FileExistsError(out)
    if not pools or len(set(pools)) != len(pools) or set(pools)-{'pub2', 'priv2'}:
        raise ValueError('unique V2 pools required')
    s = read_setting(setting)
    source = root/'submission_player.csv'
    raw = source.read_bytes().splitlines(keepends=True)
    parsed = list(csv.reader(io.StringIO(b''.join(raw).decode('utf-8-sig'))))
    if len(raw) != len(parsed) or parsed[0] != contracts.HEADER or len(parsed) != 1601:
        raise ValueError('header and 1600 single-line rows required')
    rows = parsed[1:]
    universe, replacements, stats = {}, {}, {}
    hashes = {str(source): contracts.sha256(source), str(setting): contracts.sha256(setting)}
    for pool in pools:
        path = root/f'scores_{pool}.npz'
        d = load(path, official=True)
        hashes[str(path)] = contracts.sha256(path)
        allowed = set(map(str, d['pids']))
        new = top_rows(d, s)
        old = order(d['S'], dict(method='none'))[:, 0]
        actual = order(d['S'], s)[:, 0]
        stats[pool] = dict(top1_changes=int(np.sum(old != actual)),
                           distinct_top1_before=len(set(old)), distinct_top1_after=len(set(actual)))
        for row in new:
            if row[0] in replacements:
                raise ValueError('overlapping pools')
            replacements[row[0]] = row
            universe[row[0]] = allowed
    ids = [r[0] for r in rows if len(r) == 6]
    if len(ids) != 1600 or len(set(ids)) != 1600 or not set(replacements) <= set(ids):
        raise ValueError('invalid or missing question IDs')
    original_top1 = {r[0]: r[1] for r in rows}
    for pool in pools:
        d = load(root/f'scores_{pool}.npz', official=True)
        stats[pool]['top1_changes'] = sum(
            original_top1[str(q)] != replacements[str(q)][1] for q in d['qids'])
        stats[pool]['distinct_top1_before'] = len({original_top1[str(q)] for q in d['qids']})
    # Unselected pools are validated against their saved candidate universes when available.
    from .official_predict_hsl import POOLS
    for pool in POOLS:
        path = root/f'scores_{pool}.npz'
        if pool not in pools and path.is_file():
            d = load(path, official=True)
            hashes[str(path)] = contracts.sha256(path)
            for q in d['qids']:
                universe[str(q)] = set(map(str, d['pids']))
    if test_dir is not None:
        from .official_predict import official_universe
        universe = official_universe(test_dir)
    for row in rows:
        effective = replacements.get(row[0], row)
        if row[0] not in universe:
            raise ValueError('same-pool validation requires saved scores for every pool or --test-dir')
        if len(set(effective[1:])) != 5 or not set(effective[1:]) <= universe[row[0]]:
            raise ValueError('duplicate candidate or outside actual pool')
    out.mkdir(parents=True, exist_ok=False)
    target = out/'submission_player.csv'
    with target.open('xb') as f:
        f.write(raw[0])
        for original, row in zip(raw[1:], rows):
            if row[0] not in replacements:
                f.write(original)
            else:
                buffer = io.StringIO(newline='')
                csv.writer(buffer, lineterminator='\r\n' if original.endswith(b'\r\n') else '\n').writerow(replacements[row[0]])
                f.write(buffer.getvalue().encode('utf-8'))
    validation = contracts.validate_submission(target, universe)
    for path, digest in hashes.items():
        contracts.verify_hash(path, digest)
    manifest = dict(inputs_sha256=hashes, setting=s, pools=stats, validation=validation,
                    output_sha256=contracts.sha256(target), upload='NOT_PERFORMED')
    contracts.write_json(out/'manifest.json', manifest)
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    ev = sub.add_parser('eval')
    ev.add_argument('--pred', required=True)
    ev.add_argument('--out', required=True)
    ev.add_argument('--methods', nargs='+', default=['sinkhorn', 'dualsoftmax'])
    ev.add_argument('--taus', nargs='+', type=float, default=[.05, .1, .2, .3, .5, 1.])
    ev.add_argument('--caps', nargs='+', type=float, default=[1., 1.5, 2.])
    ev.add_argument('--iters', type=int, default=50)
    ap = sub.add_parser('apply')
    for name in ('scores', 'setting', 'out-dir'):
        ap.add_argument('--'+name, required=True)
    wc = sub.add_parser('write-csv')
    for name in ('candidate-dir', 'setting', 'out'):
        wc.add_argument('--'+name, required=True)
    wc.add_argument('--pools', nargs='+', default=['pub2', 'priv2'])
    wc.add_argument('--test-dir')
    args = vars(p.parse_args(argv))
    command = args.pop('command')
    return {'eval': evaluate, 'apply': apply, 'write-csv': write_csv}[command](**args)


if __name__ == '__main__':
    main()
