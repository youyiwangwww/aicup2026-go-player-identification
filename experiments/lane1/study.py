"""Lane 1 score-only analysis. Run from any directory."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
T = ROOT / 'exp/t1'
RELEASE = T / 'r2_rebuild_e8_20261123/release'
E2 = T / 'official_candidates/20261117_ensE2_20261116T173532Z'
SIM = ROOT / '.r1-worktree/exp/t1/r1_research/sims'
MATCHED = T / 'r1_local_20261124/sims_matched_v3'
OFF = T / 'official_input_v2_20261108/tests'
ORIENT = T / 'r1_local_20261123/orient'
REGION = T / 'r1_local_20261118/region_Z_20261118T141839Z'
POOLS = {'pub2': 'public', 'priv2': 'private'}
csv.field_size_limit(10**9)
MOVE = re.compile(r';\s*[BW]\[[a-s]{0,2}\]')
HD = re.compile(r'\bHD\[(\d+)\]')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def metadata(path, ids):
    rows = {row['question_id']: row for row in read_csv(path)}
    assert set(rows) == set(ids)
    records = []
    for qid in ids:
        row = rows[qid]
        n = int(row['num_games'])
        sgfs = [row[f'sgf_{i}'] for i in range(1, n + 1)]
        colors = ''.join(sorted(row[f'color_{i}'] for i in range(1, n + 1)))
        handicaps = [int(match[1]) if (match := HD.search(sgf)) else 0 for sgf in sgfs]
        records.append((n, colors, handicaps.count(1) / n,
                        np.mean([len(MOVE.findall(sgf)) for sgf in sgfs])))
    return dict(zip(('N', 'colors', 'HD1', 'moves'), map(np.array, zip(*records))))


def aligned(path, target, key):
    with np.load(path) as source:
        indices = []
        for axis in ('qids', 'pids'):
            lookup = {item: i for i, item in enumerate(source[axis])}
            assert len(lookup) == len(source[axis]) == len(target[axis])
            indices.append([lookup[item] for item in target[axis]])
        return source[key][np.ix_(*indices)].astype(float)


def load_episode(name):
    if name in POOLS:
        base = E2 / f'scores_{name}.npz'
        other = RELEASE / 'candidate_E8' / base.name
        questions = OFF / f'player_identification_test2_{POOLS[name]}.csv'
        key, zdir, odir = 'S', 'official', 'O_off'
    else:
        base = RELEASE / 'eval/E2r_pred' / f'pred_{name}.npz'
        other = RELEASE / 'eval/E8_pred' / base.name
        questions = SIM / name / 'questions.csv'
        key, zdir, odir = 'scores', 'dev', 'O_dev'
    with np.load(base) as source:
        data = {k: source[k] for k in ('qids', 'pids')}
        data['A'] = source[key].astype(float)
        if name not in POOLS:
            data.update({k: source[k] for k in ('answers', 'group')})
    data['B'] = aligned(other, data, key)
    if name not in POOLS:
        with np.load(other) as source:
            assert np.array_equal(source['qids'], data['qids'])
            assert np.array_equal(source['pids'][source['answers']], data['pids'][data['answers']])
            assert np.array_equal(source['group'], data['group'])
    for label, directory in [('Z', REGION / zdir), ('O', ORIENT / odir)]:
        data[label] = aligned(directory / f'score_{name}.npz', data, 'scores')
    data.update(metadata(questions, data['qids']))
    data['mixed'] = np.array(['B' in c and 'W' in c for c in data['colors']])
    for label in ('A', 'B', 'Z', 'O'):
        assert data[label].shape == (400, 600) and np.isfinite(data[label]).all()
        data[f'z{label}'] = standardize(data[label])
    return data


def standardize(scores, axis=1):
    scale = scores.std(axis=axis, keepdims=True)
    return (scores - scores.mean(axis=axis, keepdims=True)) / np.where(scale > 0, scale, 1)


def profile(scores):
    top = scores.argmax(axis=1)
    duplicate = np.bincount(top)[top] > 1
    two = np.partition(standardize(scores), -2, axis=1)[:, -2:]
    return top, duplicate, two[:, 1] - two[:, 0]


def ranking(scores, answers, csv_ties=False):
    target = scores[np.arange(len(scores)), answers]
    ahead = scores > target[:, None]
    if csv_ties:
        ahead |= (scores == target[:, None]) & (np.arange(scores.shape[1]) < answers[:, None])
    ranks = 1 + ahead.sum(axis=1)
    return ranks, np.where(ranks <= 5, np.exp(1 - ranks), 0.)


def bins(values, cuts, labels):
    return np.asarray(labels)[np.digitize(values, cuts)]


def strata(data, scores):
    _, duplicate, margin = profile(scores)
    return {
        'N': data['N'].astype(str),
        'colors': data['colors'],
        'color_type': np.where(data['mixed'], 'mix', 'single'),
        'HD1': np.where(data['HD1'] == 0, 'HD0', np.where(data['HD1'] == 1, 'HD1', 'mixed')),
        'moves': bins(data['moves'], [180, 220, 260], ['<180', '180–219', '220–259', '≥260']),
        'margin': bins(margin, [.25, .5, 1], ['<0.25', '0.25–0.49', '0.5–0.99', '≥1']),
        'duplicate': np.where(duplicate, 'yes', 'no'),
    }


def weighting(selection, official):
    fields = ('colors', 'HD1', 'moves', 'margin', 'duplicate')

    def features(episodes, domain):
        result = []
        for data in episodes:
            labels = strata(data, data['A'])
            for i, n in enumerate(data['N']):
                values = {f'N={n}'}
                values.update(f'{k}={labels[k][i]}' for k in fields)
                values.add(f'N={n}/color_type={labels["color_type"][i]}')
                values.add(f'HD1_fraction={data["HD1"][i]:.2f}')
                result.append((values, domain))
        return result

    rows = features(selection, 0) + features(official, 1)
    names = sorted(set.union(*(values for values, _ in rows)))

    def design(rows):
        return np.array([[name in values for name in names] for values, _ in rows])

    x = design(rows)
    y = np.array([domain for _, domain in rows])
    model = LogisticRegression(C=1).fit(x, y)
    prior = (y == 0).sum() / (y == 1).sum()
    raw = np.exp(model.decision_function(x[y == 0])) * prior
    weights = np.clip(raw, .25, 4.)
    diagnostics = dict(
        ess=float(weights.sum()**2 / (weights @ weights)),
        quantiles=np.quantile(weights, [0, .05, .5, .95, 1]).tolist(),
        clipped=int(np.count_nonzero(raw != weights)),
        features={name: [x[y == 0, j].mean(), np.average(x[y == 0, j], weights=weights),
                         x[y == 1, j].mean()] for j, name in enumerate(names)},
    )
    return weights, diagnostics


def anatomy(episodes, label):
    scores = [d[label] for d in episodes]
    stats = [profile(s) for s in scores]
    margins = np.concatenate([p[2] for p in stats])
    duplicates = np.concatenate([p[1] for p in stats])
    labels = [strata(d, s) for d, s in zip(episodes, scores)]
    result = dict(duplicate_rate=duplicates.mean(), margin_median=np.median(margins))
    values = None
    if 'answers' in episodes[0]:
        ranks, values = map(np.concatenate, zip(*(ranking(s, d['answers'])
                                                   for s, d in zip(scores, episodes))))
        gaps = np.concatenate([s.max(1) - s[np.arange(len(s)), d['answers']]
                               for d in episodes for s in [d[f'z{label}']]])
        wrong = ranks > 1
        result.update(wtop5=values.mean(), wrong_n=int(wrong.sum()),
                      wrong_rank_quantiles=np.quantile(ranks[wrong], [.25, .5, .75, .9]).tolist(),
                      wrong_gap_z_quantiles=np.quantile(gaps[wrong], [.25, .5, .75, .9]).tolist(),
                      wrong_rank_counts=dict(Counter(map(str, bins(ranks[wrong], [6, 11, 21],
                                                                   ['2–5', '6–10', '11–20', '≥21'])))))
    result['strata'] = {}
    for key in labels[0]:
        group = np.concatenate([row[key] for row in labels])
        result['strata'][key] = {}
        for value in sorted(set(group)):
            mask = group == value
            row = dict(n=int(mask.sum()), duplicate_rate=duplicates[mask].mean(),
                       margin_median=np.median(margins[mask]))
            if values is not None:
                row['wtop5'] = values[mask].mean()
            result['strata'][key][value] = row
    return result


def consistency(scores, threshold, weight):
    """Allow only mutual nearest rows sharing at least two top-five candidates."""
    z = standardize(scores)
    corr = z @ z.T / z.shape[1]
    shortlist = np.argpartition(z, -5, axis=1)[:, -5:]
    membership = np.zeros(z.shape, dtype=np.float32)
    np.put_along_axis(membership, shortlist, 1, axis=1)
    corr[(membership @ membership.T) < 2] = -np.inf
    np.fill_diagonal(corr, -np.inf)
    peer = corr.argmax(axis=1)
    rows = np.arange(len(z))
    mask = (peer[peer] == rows) & (corr[rows, peer] >= threshold)
    result = z.copy()
    result[mask] = (1 - weight) * z[mask] + weight * z[peer[mask]]
    return result, [(int(i), int(peer[i])) for i in rows[mask] if i < peer[i]]


def apply(method, params, data, base='A', model=None):
    other = 'B' if base == 'A' else 'A'
    a, b = data[f'z{base}'], data[f'z{other}']
    weight = params.get('w', 0)
    if method == 'csls':
        k = params['k']
        penalty = np.partition(a, -k, axis=0)[-k:].mean(axis=0)
        return a - weight * penalty
    if method == 'column_z':
        return (1 - weight) * a + weight * standardize(a, axis=0)
    if method == 'inverted_softmax':
        return a - weight * params['t'] * logsumexp(a / params['t'], axis=0)
    if method == 'mutual_proximity':
        col = standardize(a, axis=0)
        return (1 - weight) * a + weight * (log_ndtr(a) + log_ndtr(col))
    if method in ('z_blend', 'rank_blend', 'adaptive_blend'):
        if method == 'rank_blend':
            a, b = (standardize(rankdata(s, axis=1)) for s in (a, b))
        if method == 'adaptive_blend':
            weak = (data['N'] == 1) if params['gate'] == 'N1' else ~data['mixed']
            weight = np.where(weak, weight, params['rest'])[:, None]
        return (1 - weight) * a + weight * b
    if method == 'logistic':
        x, rows, cols = pair_features(data, base)
        result = a - a.max(axis=1, keepdims=True) - 100
        logits = model.decision_function(x).reshape(cols.shape)
        result[rows, cols] = logits
        return result
    if method == 'consistency':
        return consistency(a, params['threshold'], weight)[0]
    if method == 'ambiguous':
        _, dup, margin = profile(a)
        mask = dup if params['gate'] == 'duplicate' else margin < params['gate']
        return a + weight * mask[:, None] * data[f'z{params["signal"]}']
    raise ValueError(method)


def pair_features(data, base):
    other = 'B' if base == 'A' else 'A'
    a, b, z, o = (data[f'z{k}'] for k in (base, other, 'Z', 'O'))
    cols = np.argsort(-a, axis=1, kind='stable')[:, :20]
    rows = np.arange(len(a))[:, None]
    diff = b[rows, cols] - a[rows, cols]
    rank_b = rankdata(-b, axis=1)[rows, cols]
    features = np.stack([a[rows, cols], diff, z[rows, cols], o[rows, cols],
                         np.log1p(rank_b), diff * (~data['mixed'])[:, None],
                         diff * (data['N'] == 1)[:, None]], axis=-1)
    return features.reshape(-1, features.shape[-1]), rows, cols


def fit(episodes, base, c):
    xy = []
    for data in episodes:
        x, _, cols = pair_features(data, base)
        xy.append((x, (cols == data['answers'][:, None]).ravel()))
    x, y = map(np.concatenate, zip(*xy))
    return LogisticRegression(C=c, max_iter=500).fit(x, y)


def grid():
    return {
        'csls': [dict(k=k, w=w) for k in (5, 10, 25, 50) for w in (.1, .25, .5, 1)],
        'column_z': [dict(w=w) for w in (.05, .1, .2, .35, .5, 1)],
        'inverted_softmax': [dict(t=t, w=w) for t in (.25, .5, 1, 2) for w in (.1, .25, .5, 1)],
        'mutual_proximity': [dict(w=w) for w in (.1, .25, .5, .75, 1)],
        'z_blend': [dict(w=w) for w in (.1, .25, .5, .75, 1)],
        'rank_blend': [dict(w=w) for w in (.1, .25, .5, .75, 1)],
        'adaptive_blend': [dict(gate=g, w=w, rest=r) for g in ('N1', 'single')
                           for w in (0, .25, .5, .75, 1) for r in (0, .25, .5, .75, 1) if w != r],
        'logistic': [dict(c=c) for c in (.0001, .001, .01, .1, 1)],
        'consistency': [dict(threshold=t, w=w) for t in (.65, .75, .85, .9, .95) for w in (.15, .3)],
        'ambiguous': [dict(gate=g, signal=s, w=w) for g in ('duplicate', .25, .5, .75)
                      for s in ('Z', 'O') for w in (.025, .05, .1, .2)],
    }


def paired_ci(delta, episodes):
    groups = np.concatenate([d['group'] for d in episodes])
    _, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=delta)
    counts = np.bincount(inv)
    sample = np.random.default_rng(0).integers(len(sums), size=(2000, len(sums)))
    return np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [.025, .975]).tolist()


def impact(before, after):
    old, new = profile(before), profile(after)
    return dict(top1_changed=int((old[0] != new[0]).sum()),
                duplicate_rate=float(new[1].mean()), duplicate_delta=float(new[1].mean() - old[1].mean()),
                margin_median=float(np.median(new[2])), margin_delta=float(np.median(new[2]) - np.median(old[2])))


def measure(dev, official, weights, base):
    selection, diag = dev[:3], dev[3:]
    reference = [ranking(d[base], d['answers'])[1] for d in dev]
    sel_ref = np.concatenate(reference[:3])
    diag_ref = np.concatenate(reference[3:])
    baseline = dict(selection=sel_ref.mean(), weighted=np.average(sel_ref, weights=weights),
                    diagnostic=diag_ref.mean(), rounds=[v.mean() for v in reference])
    methods = {}
    for method, options in grid().items():
        trials = []
        for params in options:
            model = fit(selection, base, params['c']) if method == 'logistic' else None
            scores = [apply(method, params, d, base, model) for d in selection]
            values = np.concatenate([ranking(s, d['answers'])[1] for s, d in zip(scores, selection)])
            trials.append(dict(params=params, selection=values.mean()))
        # Stable grid order resolves ties without consulting diagnosis or official pools.
        params = max(trials, key=lambda row: row['selection'])['params']
        model = fit(selection, base, params['c']) if method == 'logistic' else None
        scores = [apply(method, params, d, base, model) for d in dev]
        values = [ranking(s, d['answers'])[1] for s, d in zip(scores, dev)]
        sel = np.concatenate(values[:3])
        held = np.concatenate(values[3:])
        delta = held - diag_ref
        ci = paired_ci(delta, diag)
        official_impact = {name: impact(data[base], apply(method, params, data, base, model))
                           for name, data in official.items()}
        row = dict(params=params, selection=sel.mean(), selection_delta=(sel-sel_ref).mean(),
                   diagnostic=held.mean(), diagnostic_delta=delta.mean(), ci=ci,
                   weighted=np.average(sel, weights=weights),
                   weighted_delta=np.average(sel-sel_ref, weights=weights),
                   rounds=[v.mean() for v in values], official=official_impact,
                   gate=bool((sel-sel_ref).mean() >= .005 and ci[0] > 0), trials=trials)
        if method == 'logistic':
            # The selection figure is in-sample. Also report episode-out estimates
            # after excluding overlapping player groups from each training fold.
            crossfit = []
            for i, held_episode in enumerate(selection):
                training = []
                for j, data in enumerate(selection):
                    if j == i:
                        continue
                    keep = ~np.isin(data['group'], held_episode['group'])
                    row_keys = ('A', 'zA', 'zB', 'zZ', 'zO', 'mixed', 'N', 'answers')
                    training.append({key: data[key][keep] for key in row_keys})
                cv_model = fit(training, base, params['c'])
                score = apply(method, params, held_episode, base, cv_model)
                crossfit.append(ranking(score, held_episode['answers'])[1].mean())
            row['selection_episode_out'] = crossfit
            row['coef'] = model.coef_[0].tolist()
        if method == 'consistency':
            row['trigger_pairs'] = {
                name: len(consistency(data[base], params['threshold'], params['w'])[1])
                for name, data in zip([f'v2_e{i}' for i in range(5)] + list(official),
                                      dev + list(official.values()))
            }
        if method == 'rank_blend':
            ordered = [ranking(s, d['answers'], csv_ties=True)[1] for s, d in zip(scores, dev)]
            row['csv_order_tie_sensitivity'] = dict(
                selection_delta=(np.concatenate(ordered[:3]) - sel_ref).mean(),
                diagnostic_delta=(np.concatenate(ordered[3:]) - diag_ref).mean(),
                ci=paired_ci(np.concatenate(ordered[3:]) - diag_ref, diag),
            )
        methods[method] = row
    return dict(baseline=baseline, methods=methods)


def matched_proxy(params, directory):
    result = {}
    for i in range(5):
        name = f'v2_e{i}'
        with (MATCHED / name / 'answer_key.jsonl').open(encoding='utf-8-sig') as stream:
            answers = {r['question_id']: r['answer'] for r in map(json.loads, stream)}
        counts = Counter(answers.values())
        assert len(answers) == 400 and Counter(counts.values()) == {1: 380, 2: 10}
        row = dict(shared_answer_pairs=10)
        if directory is not None:
            with np.load(directory / f'score_{name}.npz') as data:
                pids = {pid: j for j, pid in enumerate(data['pids'])}
                target = np.array([pids[answers[qid]] for qid in data['qids']])
                scores = data['scores']
            smoothed, pairs = consistency(scores, params['threshold'], params['w'])
            row.update(trigger_pairs=len(pairs), true_trigger_pairs=int(sum(target[a] == target[b] for a, b in pairs)),
                       wtop5=ranking(scores, target)[1].mean(),
                       delta=(ranking(smoothed, target)[1] - ranking(scores, target)[1]).mean())
        result[name] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--anatomy-only', action='store_true')
    parser.add_argument('--matched-orient', type=Path)
    args = parser.parse_args()
    dev = [load_episode(f'v2_e{i}') for i in range(5)]
    official = {name: load_episode(name) for name in POOLS}
    weights, balance = weighting(dev[:3], list(official.values()))
    result = dict(anatomy={'E2r': anatomy(dev, 'A'), 'E8': anatomy(dev, 'B'),
                          **{name: anatomy([d], 'A') for name, d in official.items()}},
                  weighting=balance)
    if not args.anatomy_only:
        result['E2r'] = measure(dev, official, weights, 'A')
        result['E8'] = measure(dev, official, weights, 'B')
        params = result['E2r']['methods']['consistency']['params']
        result['matched_v3'] = matched_proxy(params, args.matched_orient)
    target = HERE / ('anatomy.json' if args.anatomy_only else 'results.json')
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Wrote {target.name}')
    for base in ('E2r', 'E8'):
        if base in result:
            print(base, {m: round(row['selection_delta'], 5) for m, row in result[base]['methods'].items()})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
