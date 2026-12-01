"""Player include-list for the clean sequence model C (R2 issue #12): R1 train ∩ R2 train.

Usage: python -I make_clean_players.py R1_ASSIGNMENTS R2_ASSIGNMENTS OUT_TXT
Writes OUT_TXT (one player id per line, sorted, UTF-8, '\n') and OUT_TXT.json (counts, overlaps, SHA-256).
Refuses to overwrite. Fails if the list touches any R2 non-train partition or any non-train R1 partition.
"""
import csv, hashlib, json, sys
from collections import defaultdict
from pathlib import Path

r1_csv, r2_csv, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
if out.exists() or out.with_suffix(out.suffix + '.json').exists():
    raise SystemExit(f'refuse to overwrite {out}')
csv.field_size_limit(10**9)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partitions(path):
    parts = defaultdict(set)
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            parts[row['partition']].add(row['player_id'])
    return parts


inputs = {r1_csv: sha(r1_csv), r2_csv: sha(r2_csv)}
r1, r2 = partitions(r1_csv), partitions(r2_csv)
for name, parts in (('r1', r1), ('r2', r2)):
    seen = defaultdict(list)
    for part, ids in parts.items():
        for p in ids:
            seen[p].append(part)
    multi = [p for p, v in seen.items() if len(v) > 1]
    if multi:
        raise SystemExit(f'{name}: {len(multi)} players in more than one partition')
clean = sorted(r1['train'] & r2['train'])
forbidden_r2 = {k: len(set(clean) & v) for k, v in r2.items() if k != 'train'}
forbidden_r1 = {k: len(set(clean) & v) for k, v in r1.items() if k != 'train'}
if any(forbidden_r2.values()) or any(forbidden_r1.values()):
    raise SystemExit(f'leak: r2 {forbidden_r2} r1 {forbidden_r1}')
if any(not p or p != p.strip() or '\n' in p for p in clean):
    raise SystemExit('bad player id')
with out.open('x', encoding='utf-8', newline='\n') as f:
    f.write(''.join(p + '\n' for p in clean))
for path, digest in inputs.items():
    if sha(path) != digest:
        raise SystemExit(f'input changed: {path}')
report = dict(
    purpose='include-list for clean sequence model C: R1 train ∩ R2 train (R2 issue #12)',
    inputs_sha256=inputs, players=len(clean), sha256=sha(out),
    r1_partitions={k: len(v) for k, v in sorted(r1.items())},
    r2_partitions={k: len(v) for k, v in sorted(r2.items())},
    overlap_with_r2_non_train=forbidden_r2, overlap_with_r1_non_train=forbidden_r1,
    program_sha256=sha(__file__))
with open(str(out) + '.json', 'x', encoding='utf-8') as f:
    json.dump(report, f, indent=1, ensure_ascii=False)
print(json.dumps(report, indent=1, ensure_ascii=False))
