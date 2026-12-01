"""Average standardized HSL model scores into one precomputed score signal."""
import argparse
from pathlib import Path

import numpy as np

from . import backend, contracts, humansl_eval
from .humansl_features import ALIGN_KEYS, align
from .official_predict_hsl import Projection


def parse_projections(items, count):
    """Parse zero-based IDX=PATH=SHA256 declarations (paths may contain '=')."""
    result = {}
    for item in items or ():
        try:
            index, value = item.split('=', 1)
            path, digest = value.rsplit('=', 1)
            if not index.isascii() or not index.isdecimal():
                raise ValueError
            index = int(index)
            if not 0 <= index < count or index in result or not path or not digest:
                raise ValueError
        except (ValueError, AttributeError):
            raise ValueError('projection requires unique zero-based IDX=PATH=SHA256') from None
        result[index] = (path, digest)
    return result


def build(signal, out, projection=()):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    directories = [Path(path) for path in signal]
    if len(directories) < 2:
        raise ValueError('at least two signals required')
    declarations = parse_projections(projection, len(directories))
    files = [{p.stem[len('hsl_'):]: p for p in directory.glob('hsl_*.npz')}
             for directory in directories]
    if any(set(paths) != set(files[0]) for paths in files[1:]):
        raise ValueError('HSL unit sets differ across signals')
    if not files[0]:
        raise ValueError('no HSL units found')
    units = sorted(files[0])
    inputs, projections = {}, {}

    def register(path, digest):
        name = str(path)
        if name in inputs and inputs[name] != digest:
            raise ValueError(f'conflicting input hashes: {path}')
        inputs[name] = digest

    for index, (path, digest) in declarations.items():
        contracts.verify_hash(path, digest)
        register(path, digest)
        projections[index] = Projection(path)
        contracts.verify_hash(path, digest)
    manifest = dict(inputs_sha256=inputs, unit_list=units, units={},
                    signals=[dict(index=i, dir=str(path),
                                  projection=list(declarations[i]) if i in declarations else None)
                             for i, path in enumerate(directories)],
                    weights=[1 / len(directories)] * len(directories))
    for unit in units:
        alignment, total, records = None, None, []
        for index, paths in enumerate(files):
            path = paths[unit]
            digest = contracts.sha256(path)
            register(path, digest)
            with np.load(path, allow_pickle=False) as z:
                arrays = dict(z)
            contracts.verify_hash(path, digest)
            # Validate even the first signal's required alignment keys.
            align(arrays, arrays if alignment is None else alignment)
            if alignment is None:
                alignment = {key: arrays[key].copy() for key in ALIGN_KEYS}
            if index in projections:
                for prefix in ('candidate', 'query'):
                    key = prefix + '_residual'
                    arrays[key] = projections[index].apply(arrays[key])
            scores, invalid = humansl_eval.hsl_scores(arrays)
            standardized = backend.z(scores)
            total = standardized.copy() if total is None else total + standardized
            for prefix in ('candidate', 'query'):
                valid = arrays[prefix + '_valid']
                invalid[prefix + '_invalid_games'] = int((~valid).sum())
                invalid[prefix + '_valid_games'] = int(valid.sum())
            records.append(dict(index=index, input_sha256=digest, invalid=invalid))
        scores = (total / len(directories)).astype(np.float32)
        contracts.finite_scores(scores)
        if unit == units[0]:
            out.mkdir(parents=True, exist_ok=False)
        target = out / f'score_{unit}.npz'
        np.savez(target, scores=scores, **alignment)
        manifest['units'][unit] = dict(signals=records,
                                       output_sha256=contracts.sha256(target))
    for path, digest in inputs.items():
        contracts.verify_hash(path, digest)
    contracts.write_json(out / 'manifest.json', manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    command = sub.add_parser('build')
    command.add_argument('--signal', action='append', required=True)
    command.add_argument('--projection', action='append', default=[])
    command.add_argument('--out', required=True)
    args = vars(parser.parse_args(argv))
    args.pop('command')
    return build(**args)


if __name__ == '__main__':
    main()
