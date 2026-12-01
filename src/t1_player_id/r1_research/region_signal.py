"""Build aligned region_proto score signals without model inference.

Example: build --mode dev --sims SIMS --episodes v2_e0 --out DIR
Official inputs use the extractor's strict pool validation and game ordering.
"""
import argparse
from pathlib import Path

import numpy as np

from . import contracts, humansl_extract_modes as modes, humansl_features as features
from . import region_probe as region


def region_scores(arrays, cand, query):
    """Use region_probe's candidate-only IDF and normalized mean prototypes."""
    (c, cv), (q, qv) = region.game_vectors(
        [region.tokens(*game) for game in cand],
        [region.tokens(*game) for game in query])
    cp, cpv = region.prototypes(c, arrays['candidate_owner'], len(arrays['pids']))
    qp, qpv = region.prototypes(q, arrays['query_owner'], len(arrays['qids']))
    valid = qpv[:, None] & cpv[None, :]
    scores = region.fill_invalid((qp @ cp.T).toarray(), valid).astype(np.float32)
    contracts.finite_scores(scores)
    return scores, dict(candidate_invalid_games=int((~cv).sum()),
                        query_invalid_games=int((~qv).sum()),
                        invalid_candidates=int((~cpv).sum()),
                        invalid_queries=int((~qpv).sum()),
                        invalid_pairs=int((~valid).sum()))


def build(mode, out, sims=None, episodes=None, test_dir=None, pools=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    if mode == 'dev':
        names = list(features.EPISODES if episodes is None else episodes)
        if sims is None or test_dir is not None or pools is not None:
            raise ValueError('dev requires sims; test_dir and pools are official only')
        allowed = features.EPISODES
    elif mode == 'official':
        names = list(modes.POOLS if pools is None else pools)
        if test_dir is None or sims is not None or episodes is not None:
            raise ValueError('official requires test_dir; sims and episodes are dev only')
        allowed = modes.POOLS
    else:
        raise ValueError('mode must be dev or official')
    if not names or len(set(names)) != len(names) or not set(names) <= set(allowed):
        raise ValueError('invalid or duplicate episodes/pool names')

    inputs = {}
    manifest = dict(inputs_sha256=inputs, settings=dict(
        mode=mode, units=names, signal='region_proto', target='target colour',
        feature_definition='region_probe.tokens',
        idf='log(n_games/df), candidate-pool games only; binary bag',
        prototype='L2 per game then L2 mean per owner; cosine',
        invalid='valid candidate row minimum; invalid query or all-invalid row = 0'),
        units={})
    # Read and validate the first unit before creating an output directory.
    for name in names:
        if mode == 'dev':
            directory = Path(sims)/name
            paths = [directory/'candidates.csv', directory/'questions.csv']
        else:
            qname, cname = modes.POOLS[name]
            paths = [Path(test_dir)/cname, Path(test_dir)/qname]
        hashes = {str(path): contracts.sha256(path) for path in paths}
        inputs.update(hashes)
        if mode == 'dev':
            arrays, cand, query = features.episode_games(directory)
        else:
            cf, qf = paths
            arrays, cand, query = modes.enumerate_games(modes.read_csv(cf), modes.read_csv(qf))
            modes.validate_official(name, arrays)
        for path, digest in hashes.items():
            contracts.verify_hash(path, digest)
        scores, invalid = region_scores(arrays, cand, query)
        for path, digest in hashes.items():
            contracts.verify_hash(path, digest)
        if name == names[0]:
            out.mkdir(parents=True, exist_ok=False)
        target = out/f'score_{name}.npz'
        with target.open('xb') as stream:
            np.savez(stream, scores=scores, **{key: arrays[key] for key in features.ALIGN_KEYS})
        manifest['units'][name] = dict(inputs_sha256=hashes, invalid=invalid,
                                     output_sha256=contracts.sha256(target))
    for path, digest in inputs.items():
        contracts.verify_hash(path, digest)
    contracts.write_json(out/'manifest.json', manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    command = sub.add_parser('build')
    command.add_argument('--mode', choices=('dev', 'official'), required=True)
    command.add_argument('--sims', type=Path)
    command.add_argument('--episodes', nargs='+')
    command.add_argument('--test-dir', type=Path)
    command.add_argument('--pools', nargs='+')
    command.add_argument('--out', type=Path, required=True)
    args = vars(parser.parse_args(argv))
    args.pop('command')
    return build(**args)


if __name__ == '__main__':
    main()
