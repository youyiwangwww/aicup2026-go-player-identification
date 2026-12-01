"""Embed SGF games directly with the R1 HumanSL sequence model."""
import argparse
import csv
from contextlib import ExitStack
from itertools import chain, islice
import json
from pathlib import Path
import shutil
from tempfile import TemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from . import contracts, hsl_seqmodel, humansl_extract_modes, humansl_features


# Keep inference boundaries independent of the CSV read size. Changing batch
# shapes can change floating-point results even with deterministic kernels.
_INFERENCE_GAMES = 2000


def _check_max_ply(max_ply):
    if (isinstance(max_ply, (bool, np.bool_)) or
            not isinstance(max_ply, (int, np.integer)) or max_ply < 1):
        raise ValueError('max_ply must be a positive integer')


class GameEmbedder:
    def __init__(self, katago_python, humansl_checkpoint, humansl_checkpoint_sha256,
                 model, model_sha256, device='cuda', hsl_batch=256, embed_batch=256,
                 workers=0, *, _predictor=None, _config=None):
        if min(hsl_batch, embed_batch) < 1 or workers < 0:
            raise ValueError('batch sizes must be positive and workers nonnegative')
        contracts.verify_hash(humansl_checkpoint, humansl_checkpoint_sha256)
        contracts.verify_hash(model, model_sha256)
        checkpoint = torch.load(model, map_location='cpu', weights_only=True)
        contracts.verify_hash(model, model_sha256)
        if checkpoint['type'] != 'hsl_seqmodel_v1':
            raise ValueError('wrong model type')

        if _predictor is None:
            _config, _predictor = humansl_extract_modes.load_predictor(
                katago_python, humansl_checkpoint, device)
        self.config, self.predictor = _config, _predictor
        self.katago_python, self.device, self.workers = katago_python, device, workers
        self.hsl_batch, self.embed_batch = hsl_batch, embed_batch
        config = checkpoint['config']
        self.out_dim, self.max_moves = config['out_dim'], config['max_moves']
        self.net = hsl_seqmodel.SequenceModel(config, checkpoint['norm']).to(device)
        self.net.load_state_dict(checkpoint['state_dict'])
        self.net.eval()

    def embed(self, items, max_ply=1000):
        """Return aligned embeddings, validity, extracted move counts and errors."""
        _check_max_ply(max_ply)
        return self._embed_tasks(list(self._tasks(items, max_ply)))

    def _tasks(self, items, max_ply):
        for sgf, colour in items:
            if colour not in ('B', 'W'):
                raise ValueError(f'invalid colour: {colour!r}')
            yield sgf, colour, self.config, 0, max_ply

    def _embed_tasks(self, tasks):
        prepared = humansl_features.prepared_games(tasks, self.katago_python, self.workers)
        _, rejected, _, points = humansl_features.extract(
            prepared, self.predictor, self.hsl_batch, return_points=True)
        arrays = humansl_extract_modes.move_features(points, self.predictor.channels)
        games = hsl_seqmodel.sequences(arrays, '', len(points))
        moves = np.diff(arrays['move_offsets'])
        errors = [None if count else 'no extracted target moves' for count in moves]
        valid = moves > 0
        for failure in rejected:
            i = failure['game_index']
            valid[i] = False
            errors[i] = failure['error']

        embeddings = np.zeros((len(points), self.out_dim), np.float32)
        indices = np.flatnonzero(valid)
        if len(indices):
            selected = [games[i] for i in indices]
            if any(not all(np.isfinite(a).all() for a in game) for game in selected):
                raise ValueError('nonfinite valid moves')
            embeddings[indices] = hsl_seqmodel.encode(
                self.net, selected, self.max_moves, self.device, self.embed_batch)
        return dict(embeddings=embeddings, valid=valid, moves=moves, errors=errors)


def _csv_chunks(path, chunk):
    previous_limit = csv.field_size_limit(2**31 - 1)
    seen = set()
    try:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            required = ('game_id', 'colour', 'sgf')
            if not set(required).issubset(reader.fieldnames or ()):
                raise ValueError('CSV requires game_id,colour,sgf columns')
            while rows := list(islice(reader, chunk)):
                for row in rows:
                    game_id, colour, sgf = (row[key] for key in required)
                    if None in (game_id, colour, sgf):
                        raise ValueError('CSV row is missing game_id, colour or sgf')
                    if game_id in seen:
                        raise ValueError(f'duplicate game_id: {game_id!r}')
                    seen.add(game_id)
                    yield game_id, colour, sgf
    finally:
        csv.field_size_limit(previous_limit)


def _embedding_blocks(rows, embedder, max_ply):
    for first in rows:
        ids, colours = [], []

        def items():
            for game_id, colour, sgf in chain((first,), islice(rows, _INFERENCE_GAMES - 1)):
                ids.append(game_id)
                colours.append(colour)
                yield sgf, colour

        result = embedder._embed_tasks(embedder._tasks(items(), max_ply))
        yield ids, colours, result


def _write_npz(output, ids, colours, fields, count):
    with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
        for key, values in (('game_ids', ids), ('colours', colours)):
            with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                np.lib.format.write_array(member, np.asarray(values, dtype=str),
                                          allow_pickle=False)
        for key, (stream, dtype, tail) in fields.items():
            stream.seek(0)
            with archive.open(key + '.npy', 'w', force_zip64=True) as member:
                header = dict(descr=np.lib.format.dtype_to_descr(np.dtype(dtype)),
                              fortran_order=False, shape=(count, *tail))
                np.lib.format.write_array_header_1_0(member, header)
                shutil.copyfileobj(stream, member, length=1 << 20)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('katago-python', 'humansl-checkpoint', 'humansl-checkpoint-sha256',
                 'model', 'model-sha256', 'out'):
        parser.add_argument('--' + name, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input', type=Path)
    source.add_argument('--sgf', type=Path)
    parser.add_argument('--colour', choices=('B', 'W'))
    parser.add_argument('--device', default='cuda')
    for name, default in (('max-ply', 1000), ('chunk', 2000), ('workers', 0),
                          ('hsl-batch', 256), ('embed-batch', 256)):
        parser.add_argument('--' + name, type=int, default=default)
    args = parser.parse_args(argv)
    if (args.sgf is None) != (args.colour is None):
        parser.error('--colour is required with --sgf and only allowed with --sgf')
    _check_max_ply(args.max_ply)
    if args.chunk < 1:
        raise ValueError('chunk must be positive')

    out = Path(args.out)
    sidecar = out.with_suffix('.json')
    if out == sidecar:
        raise ValueError('output and sidecar must have different paths')
    for path in (out, sidecar):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)

    input_path = args.input if args.input is not None else args.sgf
    digest = contracts.sha256(input_path)
    embedder = GameEmbedder(
        args.katago_python, args.humansl_checkpoint, args.humansl_checkpoint_sha256,
        args.model, args.model_sha256, args.device, args.hsl_batch, args.embed_batch,
        args.workers)
    ids, colours, errors = [], [], []
    valid = 0
    with ExitStack() as stack:
        fields = {
            'embeddings': (stack.enter_context(TemporaryFile()), np.float32, (embedder.out_dim,)),
            'valid': (stack.enter_context(TemporaryFile()), np.bool_, ()),
            'moves': (stack.enter_context(TemporaryFile()), np.int64, ()),
        }
        if args.input is not None:
            rows = _csv_chunks(input_path, min(args.chunk, _INFERENCE_GAMES))
            stack.callback(rows.close)
        else:
            rows = iter([(input_path.stem, args.colour, input_path.read_text(encoding='utf-8-sig'))])
        for block_ids, block_colours, result in _embedding_blocks(rows, embedder, args.max_ply):
            ids.extend(block_ids)
            colours.extend(block_colours)
            for key, (stream, _, _) in fields.items():
                stream.write(result[key].tobytes())
            valid += int(result['valid'].sum())
            errors.extend(dict(game_id=game_id, error=error)
                          for game_id, error in zip(block_ids, result['errors'])
                          if error is not None)

        report = dict(input_sha256=digest, model_sha256=args.model_sha256,
                      humansl_checkpoint_sha256=args.humansl_checkpoint_sha256,
                      max_ply=args.max_ply, device=args.device,
                      counts=dict(games=len(ids), valid=valid, invalid=len(ids) - valid),
                      errors=errors, program_sha256=contracts.sha256(__file__),
                      note='embeddings are L2-normalised; cosine = dot product')
        archive = stack.enter_context(TemporaryFile())
        _write_npz(archive, ids, colours, fields, len(ids))
        archive.seek(0)
        contracts.verify_hash(input_path, digest)
        with out.open('xb') as output, sidecar.open('x', encoding='utf-8') as metadata:
            shutil.copyfileobj(archive, output)
            json.dump(report, metadata, indent=2, ensure_ascii=False, allow_nan=False)
    return report


if __name__ == '__main__':
    main()
