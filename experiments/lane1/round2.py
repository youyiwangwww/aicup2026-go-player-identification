"""Run Lane 1 round two without overwriting any artifacts."""
import csv
import hashlib
import json

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from study import E2, HERE, POOLS, RELEASE, T, apply, fit, load_episode, paired_ci, profile, ranking, standardize


C4 = T / 'official_candidates/20261123_E2_C4seed'
CANDIDATE = HERE / 'candidates/inverted_softmax_on_C4seed/submission_player.csv'
FIXED = (.25, .5)
TEMPERATURES = (.05, .1, .15, .25, 0.)
WEIGHTS = (.25, .5, .75, 1.)
PRELIMINARY = {'keep_0.75': .018, 'keep_0.5': .009, 'copy_0.1': .026, 'copy_0.25': .021}


def transform(z, t, w):
    penalty = t * logsumexp(z / t, axis=0) if t else z.max(axis=0)
    return z - w * penalty


def evaluate(scores, episodes):
    return [ranking(s, d['answers'])[1] for s, d in zip(scores, episodes, strict=True)]


def selection(values):
    return float(np.mean([v.mean() for v in values[:3]]))


def summary(values, reference, episodes):
    delta = np.concatenate([a - b for a, b in zip(values[3:], reference[3:], strict=True)])
    return dict(selection=selection(values), selection_delta=selection(values) - selection(reference),
                diagnostic_delta=float(delta.mean()), ci=paired_ci(delta, episodes[3:]))


def extend(episodes, reference):
    trials = []
    for t in TEMPERATURES:
        for w in WEIGHTS:
            scores = [transform(d['zA'], t, w) for d in episodes[:3]]
            trials.append(dict(t=t, w=w, selection=selection(evaluate(scores, episodes[:3]))))
    finite = max((r for r in trials if r['t']), key=lambda r: r['selection'])
    limit = max((r for r in trials if not r['t']), key=lambda r: r['selection'])
    fixed = next(r for r in trials if (r['t'], r['w']) == FIXED)
    advantage = finite['selection'] - fixed['selection']
    chosen = finite if advantage >= .003 else fixed
    for row in (finite, limit, fixed):
        scores = [transform(d['zA'], row['t'], row['w']) for d in episodes]
        row.update(summary(evaluate(scores, episodes), reference, episodes))
    return dict(trials=trials, finite_best=finite, limit_best=limit, fixed=fixed,
                finite_advantage=advantage, switch=advantage >= .003,
                chosen={k: chosen[k] for k in ('t', 'w')})


def stack(episodes, fixed_scores):
    reference = evaluate(fixed_scores, episodes)
    masks = [profile(s)[1] for s in fixed_scores]

    def orient(w, count):
        return [s + w * mask[:, None] * d['zO']
                for s, mask, d in zip(fixed_scores[:count], masks[:count], episodes[:count], strict=True)]

    orient_trials = [dict(w=w, selection=selection(evaluate(orient(w, 3), episodes[:3])))
                     for w in (0., .05, .1, .2, .3)]
    ow = max(orient_trials, key=lambda row: row['selection'])['w']
    orientation = summary(evaluate(orient(ow, 5), episodes), reference, episodes)
    adjusted = [dict(d, A=s, zA=standardize(s)) for d, s in zip(episodes, fixed_scores, strict=True)]
    logistic_trials = []
    for c in (.0001, .001, .01, .1, 1):
        model = fit(adjusted[:3], 'A', c)
        scores = [apply('logistic', {}, d, model=model) for d in adjusted[:3]]
        logistic_trials.append(dict(c=c, selection=selection(evaluate(scores, episodes[:3]))))
    best = max(logistic_trials, key=lambda row: row['selection'])
    model = fit(adjusted[:3], 'A', best['c'])
    logistic = [apply('logistic', {}, d, model=model) for d in adjusted]
    return dict(orient=dict(orientation, w=ow, trials=orient_trials, triggered=[int(m.sum()) for m in masks]),
                logistic=dict(summary(evaluate(logistic, episodes), reference, episodes),
                              c=best['c'], trials=logistic_trials, coef=model.coef_[0].tolist()))


def stress(episodes):
    results = {}
    for mode, fraction in [('keep', .75), ('keep', .5), ('copy', .1), ('copy', .25)]:
        rng = np.random.default_rng(0)
        repeats = []
        for _ in range(20):
            deltas = []
            for d in episodes:
                z, answers = d['zA'], d['answers']
                chosen = rng.choice(len(z), size=int(len(z) * fraction), replace=False)
                if mode == 'keep':
                    original = z[chosen]
                    target = answers[chosen]
                    changed = transform(original, *FIXED)
                else:
                    original, target = z, answers
                    copy = z[chosen].copy()
                    columns = np.arange(z.shape[1])
                    for new, col in zip(copy, answers[chosen], strict=True):
                        other = columns[columns != col]
                        new[other] = rng.permutation(new[other])
                    changed = transform(np.concatenate((z, copy)), *FIXED)[:len(z)]
                deltas.append(float((ranking(changed, target)[1] - ranking(original, target)[1]).mean()))
            repeats.append(deltas)
        runs = np.asarray(repeats)
        aggregates = {}
        for split, part in [('selection', runs[:, :3]), ('diagnostic', runs[:, 3:]), ('all', runs)]:
            per_repeat = part.mean(axis=1)
            aggregates[split] = dict(mean=float(per_repeat.mean()), minimum=float(per_repeat.min()))
        label = f'{mode}_{fraction}'
        results[label] = dict(aggregates, per_episode_repeats=repeats, preliminary=PRELIMINARY[label])
    return results


def c4_z(scores):
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)


def top5(scores, pids):
    return [tuple(row) for row in pids[np.argsort(-scores, axis=1, kind='stable')[:, :5]]]


def source_rows(path):
    return {r['question_id']: tuple(r[f'top_{i}'] for i in range(1, 6))
            for r in read_submission(path)}


def read_submission(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def rebuild():
    report = json.loads((C4 / 'build_report.json').read_text(encoding='utf-8'))
    historical = C4 / 'submission_player.csv'
    assert hashlib.sha256(historical.read_bytes()).hexdigest() == report['manifest']['output_sha256']
    expected = source_rows(historical)
    base_rows = source_rows(E2 / 'submission_player.csv')
    reconstructed = {}
    checks = {}
    for pool in POOLS:
        filename = f'scores_{pool}.npz'
        with np.load(E2 / filename) as a, np.load(RELEASE / 'candidate_E8' / filename) as b:
            qids, pids = a['qids'], a['pids']
            assert np.array_equal(qids, b['qids']) and np.array_equal(pids, b['pids'])
            old_c = c4_z(a['hsl_C'].astype(float))
            c4 = (old_c + 3 * b['score_Cmix'].astype(float)) / 4
            scores = a['S'].astype(float) - 2 * old_c + 2 * c4_z(c4)
        assert np.isfinite(scores).all()
        original = top5(scores, pids)
        mismatches = [(str(q), expected[q], row) for q, row in zip(qids, original, strict=True)
                      if expected[q] != row]
        if mismatches:
            raise ValueError(f'{pool}: {len(mismatches)}/{len(qids)} C4seed V2 rows differ; first five {mismatches[:5]}')
        count = sum(row[0] != base_rows[q][0] for q, row in zip(qids, original, strict=True))
        assert count == report['stats'][pool]['top1_changes']
        checks[pool] = dict(reproduced=len(qids), c4_vs_e2=count)
        reconstructed[pool] = (qids, pids, scores, original)

    replacements = {}
    for pool, (qids, pids, scores, original) in reconstructed.items():
        adjusted = top5(transform(standardize(scores), *FIXED), pids)
        checks[pool].update(top1_vs_e2=sum(row[0] != base_rows[q][0] for q, row in zip(qids, adjusted, strict=True)),
                            top1_vs_c4=sum(a[0] != b[0] for a, b in zip(adjusted, original, strict=True)))
        replacements.update(zip(qids, adjusted, strict=True))
    return checks, replacements


def write_candidate(replacements):
    source = (E2 / 'submission_player.csv').read_bytes()
    assert hashlib.sha256(source).hexdigest().startswith('29dfb7d0')
    old = source.splitlines(keepends=True)
    output = [old[0]]
    changed = set()
    for line in old[1:]:
        qid = line.decode('utf-8').split(',', 1)[0]
        if qid in replacements:
            ending = line[len(line.rstrip(b'\r\n')):]
            output.append(','.join((qid, *replacements[qid])).encode('utf-8') + ending)
            changed.add(qid)
        else:
            output.append(line)
    assert changed == set(replacements) and len(changed) == 800
    assert len(output) == 1601
    CANDIDATE.parent.mkdir(parents=True, exist_ok=True)
    with CANDIDATE.open('xb') as stream:
        stream.writelines(output)
    new = CANDIDATE.read_bytes()
    readback = new.splitlines(keepends=True)
    assert len(readback) == 1601
    assert sum(a == b for a, b in zip(old, readback, strict=True)
               if a.decode('utf-8').split(',', 1)[0] not in changed) == 801
    rows = read_submission(CANDIDATE)
    assert len(rows) == len({r['question_id'] for r in rows}) == 1600
    assert all(len(row) == 6 and len({row[f'top_{i}'] for i in range(1, 6)}) == 5 for row in rows)
    actual = source_rows(CANDIDATE)
    assert all(actual[q] == row for q, row in replacements.items())
    return hashlib.sha256(new).hexdigest()


def render(result):
    grid = result['grid']
    lines = ['# Lane 1 第二輪', '', '## Inverted softmax 延伸格點', '',
             '表格是 E2r e0–e2 的平均 WTop5。t→0 只作極限對照。',
             '', '| t | w=0.25 | w=0.5 | w=0.75 | w=1 |', '|---:|---:|---:|---:|---:|']
    for t in TEMPERATURES:
        values = [f'{r["selection"]:.5f}' for r in grid['trials'] if r['t'] == t]
        lines.append(f'| {t if t else "→0"} | ' + ' | '.join(values) + ' |')
    best, limit, fixed = (grid[k] for k in ('finite_best', 'limit_best', 'fixed'))
    lines.extend(['', f'最佳有限格點 t={best["t"]}、w={best["w"]}，比原設定高 {grid["finite_advantage"]:+.5f}。'
                  f'依 +0.003 門檻，{"換用" if grid["switch"] else "維持"} t={grid["chosen"]["t"]}、w={grid["chosen"]["w"]}。',
                  '以表中相鄰溫度和權重的變化判讀平坦程度。'
                  f'有限格點在最佳權重下跨溫度的極差為 '
                  f'{np.ptp([r["selection"] for r in grid["trials"] if r["t"] and r["w"] == best["w"]]):.5f}，'
                  f'在最佳溫度下跨權重的極差為 '
                  f'{np.ptp([r["selection"] for r in grid["trials"] if r["t"] == best["t"]]):.5f}。'
                  f'最佳溫度{"在" if best["t"] in (.05, .25) else "離開"}有限格點邊界。',
                  '', '| 設定 | 選擇差 | e3＋e4 差［95% 區間］ |', '|---|---:|---:|'])

    def row(label, value):
        lo, hi = value['ci']
        return f'| {label} | {value["selection_delta"]:+.5f} | {value["diagnostic_delta"]:+.5f}［{lo:+.5f}, {hi:+.5f}］ |'

    lines.extend(row(label, value) for label, value in
                 [('原設定', fixed), ('最佳有限格點', best), (f'極限，w={limit["w"]}', limit)])
    orient, logistic = (result['stack'][key] for key in ('orient', 'logistic'))
    lines.extend(['', '## 疊加', '', '差值以原設定 inverted softmax 為基準。'
                  '方位只加在修正後仍共用第一名的題。logistic 用修正後分數建立前 20 名清單，再用第一輪的七個特徵重訓。'
                  '選擇回合的 logistic 分數含訓練內估計。區間均按玩家群組抽樣 2,000 次，seed 0。',
                  '', '| 設定 | 選擇差 | e3＋e4 差［95% 區間］ |', '|---|---:|---:|',
                  row(f'O，w={orient["w"]}', orient), row(f'logistic，C={logistic["c"]}', logistic),
                  '', '## 壓力測試', '',
                  '每種情境重複 20 次，seed 0。留題時沿用原來的 600 候選，只評留下的題。'
                  '複製時保留答案欄，打亂其餘 599 欄，只評原題。'
                  '各格是重複間的平均差／最小差，皆相對同情境原始 E2r。',
                  '', '| 情境 | e0–e2 | e3＋e4 | 五回合 | 初算平均 |', '|---|---:|---:|---:|---:|'])
    for label, stats in result['stress'].items():
        cells = [f'{stats[k]["mean"]:+.4f}／{stats[k]["minimum"]:+.4f}' for k in ('selection', 'diagnostic', 'all')]
        lines.append(f'| {label} | ' + ' | '.join(cells) + f' | {stats["preliminary"]:+.3f} |')
    means = [r['all']['mean'] for r in result['stress'].values()]
    worst_difference = max(abs(r['all']['mean'] - r['preliminary']) for r in result['stress'].values())
    lines.extend(['', f'四個五回合平均有 {sum(x > 0 for x in means)} 個為正，與初算的最大差為 {worst_difference:.4f}。'
                  '初算的回合範圍與抽樣序列未提供。複製列只模擬答案欄重複，真實同人題可能也共享其他高分欄。'])
    lines.extend(['', '## C4seed 官方候選', '',
                  '照原公式重建後，pub2／priv2 原始 C4seed 前五各 400 列完全一致。'
                  '套原設定後已讀回驗證 1,600 列，800 列 V1 與 E2 逐位元相同。'
                  'C4seed 缺對應的完整開發題驗證；以下是無答案的改動量。',
                  '', '| 池 | 第一名變更 vs E2 | 第一名變更 vs C4seed |', '|---|---:|---:|'])
    for pool, values in result['c4seed']['pools'].items():
        lines.append(f'| {pool} | {values["top1_vs_e2"]} | {values["top1_vs_c4"]} |')
    lines.extend(['', f'[候選 CSV](candidates/inverted_softmax_on_C4seed/submission_player.csv)，'
                  f'SHA256 `{result["c4seed"]["sha256"]}`。', '',
                  '本機指令 `exp/t1/r1_methods_20261124/.winvenv/Scripts/python.exe -B exp/t1/r1_methods_20261124/lane1/round2.py`。'
                  '腳本會拒絕覆寫既有輸出。', ''])
    return '\n'.join(lines)


def main():
    outputs = [HERE / 'round2.json', HERE / 'round2.md', CANDIDATE]
    for path in outputs:
        if path.exists():
            raise FileExistsError(path)
    checks, replacements = rebuild()
    print('C4seed V2 exact reproduction: pub2 400/400, priv2 400/400', flush=True)
    episodes = [load_episode(f'v2_e{i}') for i in range(5)]
    baseline = evaluate([d['A'] for d in episodes], episodes)
    fixed = [transform(d['zA'], *FIXED) for d in episodes]
    results = dict(grid=extend(episodes, baseline), stack=stack(episodes, fixed), stress=stress(episodes))
    sha = write_candidate(replacements)
    results['c4seed'] = dict(pools=checks, sha256=sha, rows=1600, v1_byte_identical=800)
    for path, content in zip(outputs[:2], [json.dumps(results, indent=2, allow_nan=False) + '\n',
                                            render(results)], strict=True):
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(content)
    print(f'Wrote round2.json, round2.md and C4seed candidate. CSV SHA256 {sha}')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
