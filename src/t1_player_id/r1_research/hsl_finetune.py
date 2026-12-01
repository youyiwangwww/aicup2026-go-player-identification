"""End-to-end HumanSL trunk adaptation using hash-verified cached positions."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as checkpoint_forward

from .contracts import ranks, weighted5, sha256, verify_hash, write_json
from .episodic import prototype_loss
from .hsl_projection import load_train as verify_train, split_players
from .hsl_seqmodel import SequenceModel


def load_katago(katago_python, checkpoint, device):
    # Deliberately do not use load_predictor: it enables deterministic algorithms.
    from .humansl_features import init_worker
    init_worker(katago_python)
    from katago.train.load_model import load_model
    model, _, _ = load_model(checkpoint, use_swa=False, pos_len=19, device=device)
    return model


def checked_load(path, digest):
    verify_hash(path, digest)
    result = torch.load(path, map_location='cpu', weights_only=True)
    verify_hash(path, digest)
    return result


class InputGame(NamedTuple):
    spatial: np.ndarray
    glob: np.ndarray
    pla: np.ndarray
    actual: np.ndarray
    ply: np.ndarray
    meta_rows: np.ndarray


def input_games(z, prefix, count):
    """Validate cached CSR and return packed per-game arrays, without unpacking."""
    names = ('offsets', 'spatial', 'global', 'pla', 'actual', 'ply')
    required = [prefix+'input_'+name for name in names] + ['input_meta_rows', 'input_spatial_shape']
    if any(name not in z for name in required):
        raise ValueError('missing input arrays')
    offsets, spatial, glob, pla, actual, ply = [z[prefix+'input_'+k] for k in names]
    meta = z['input_meta_rows']
    n = len(spatial)
    if (offsets.dtype != np.int64 or offsets.shape != (count+1,) or offsets[0] != 0 or
            offsets[-1] != n or np.any(np.diff(offsets) < 0) or
            spatial.dtype != np.uint8 or spatial.shape != (n, 993) or
            glob.dtype != np.float32 or glob.shape != (n, 19) or
            pla.dtype != np.int8 or pla.shape != (n,) or
            actual.dtype != np.int16 or actual.shape != (n,) or
            ply.dtype != np.int16 or ply.shape != (n,) or
            meta.dtype != np.float32 or meta.ndim != 2 or
            not np.array_equal(z['input_spatial_shape'], [22, 19, 19]) or
            np.any(pla < 0) or np.any(pla >= len(meta)) or
            np.any(actual < 0) or np.any(actual >= 361) or np.any(ply < 0) or
            not np.isfinite(glob).all() or not np.isfinite(meta).all()):
        raise ValueError('invalid input CSR arrays')
    games = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        if np.any(np.diff(ply[a:b].astype(np.int64)) < 0):
            raise ValueError('input ply must be increasing')
        games.append(InputGame(spatial[a:b], glob[a:b], pla[a:b], actual[a:b], ply[a:b], meta))
    return games


def load_train(directory, digest):
    _, _, provenance = verify_train(directory, digest)
    games, ids = [], []
    shared_rows, meta_width = [], None
    for path in sorted(Path(directory).glob('train_shard_*.npz')):
        expected = provenance['shards_sha256'][path.name]
        verify_hash(path, expected)
        with np.load(path, allow_pickle=False) as z:
            shard_games = input_games(z, '', len(z['player_id']))
            meta = z['input_meta_rows']
            if meta_width is None:
                meta_width = meta.shape[1]
            elif meta.shape[1] != meta_width:
                raise ValueError('input_meta_rows widths differ across train shards')
            mapping = np.empty(len(meta), dtype=np.int8)
            for local_index, row in enumerate(meta):
                shared_index = next((j for j, shared in enumerate(shared_rows)
                                     if np.array_equal(row, shared)), None)
                if shared_index is None:
                    shared_index = len(shared_rows)
                    if shared_index > np.iinfo(np.int8).max:
                        raise ValueError('shared metadata indices exceed int8 capacity')
                    shared_rows.append(row.copy())
                mapping[local_index] = shared_index
            for i, game in enumerate(shard_games):
                if z['valid'][i] and len(game[0]):
                    games.append(game._replace(pla=mapping[game.pla]))
                    ids.append(str(z['player_id'][i]))
        verify_hash(path, expected)
    verify_hash(Path(directory)/'manifest.json', digest)
    if not games:
        raise ValueError('no valid nonempty input games')
    shared_meta = np.stack(shared_rows)
    games = [game._replace(meta_rows=shared_meta) for game in games]
    return games, np.asarray(ids), provenance


def select_points(game, maximum, rng=None):
    order = np.argsort(game.ply, kind='stable')[:maximum]
    if rng is not None:
        # Training subsamples from all cached points, then restores ply order.
        order = np.sort(rng.choice(len(game[0]), min(maximum, len(game[0])), replace=False))
        order = order[np.argsort(game.ply[order], kind='stable')]
    return InputGame(*(a[order] for a in game[:5]), game.meta_rows)


class FineTuner(nn.Module):
    def __init__(self, model, head, train_blocks=4, grad_checkpoint=False):
        super().__init__()
        if not 0 <= train_blocks <= len(model.blocks):
            raise ValueError('train_blocks outside model.blocks')
        self.katago, self.head = model, head
        self.train_blocks = train_blocks
        model.requires_grad_(False)
        head.requires_grad_(True)
        if train_blocks:
            for block in model.blocks[-train_blocks:]:
                block.requires_grad_(True)
                if grad_checkpoint:
                    original = block.forward
                    # Bind each method now, including keyword and non-tensor arguments.
                    def forward(*args, _original=original, **kwargs):
                        if torch.is_grad_enabled():
                            return checkpoint_forward(_original, *args, use_reentrant=False, **kwargs)
                        return _original(*args, **kwargs)
                    block.forward = forward
            if hasattr(model, 'norm_trunkfinal'):
                model.norm_trunkfinal.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        self.katago.eval()
        return self

    def point_features(self, spatial, glob, meta, actual):
        captured = []
        hook = self.katago.act_trunkfinal.register_forward_hook(lambda m, a, out: captured.append(out))
        try:
            context = torch.autocast('cuda', dtype=torch.bfloat16) if spatial.is_cuda else nullcontext()
            with context:
                output = self.katago(spatial, glob, input_meta=meta)
                logits = self.katago.postprocess_output(output)[0][0][:, 0, :]
        finally:
            hook.remove()
        trunk = captured[-1].float().flatten(2)
        logits = logits.float().detach()
        p = logits.softmax(-1)
        if p.shape != (len(trunk), 362) or trunk.shape[-1] != 361:
            raise ValueError('expected 19x19 trunk and 362 policy logits')
        actual = actual.long()
        idx = torch.arange(len(p), device=p.device)
        pa = p[idx, actual]
        weights = p[:, :361] / p[:, :361].sum(1, keepdim=True)
        residual = trunk[idx, :, actual] - (trunk @ weights.unsqueeze(-1)).squeeze(-1)
        log_pa = logits.log_softmax(-1)[idx, actual]
        scalar = torch.stack((log_pa, torch.log1p((p > pa[:, None]).sum(1).float()),
                              -torch.special.xlogy(p, p).sum(1)), 1)
        return residual, scalar.detach()

    def features(self, games, chunk=4096):
        if chunk < 1 or not games or any(len(g[0]) == 0 for g in games):
            raise ValueError('positive chunk and nonempty games required')
        device = next(self.head.parameters()).device
        # Only unpack one chunk at a time; concatenation preserves the trunk graph.
        packed, glob, pla, actual = [np.concatenate([g[i] for g in games]) for i in range(4)]
        offsets = np.concatenate(([0], np.cumsum([len(g[0]) for g in games])))
        parts = []
        for start in range(0, len(packed), chunk):
            end = min(start+chunk, len(packed))
            # Expand only this forward chunk, respecting each game's unit-level rows.
            metadata = []
            cursor = start
            game_index = int(np.searchsorted(offsets, start, side='right')-1)
            while cursor < end:
                stop = min(end, int(offsets[game_index+1]))
                metadata.append(games[game_index].meta_rows[pla[cursor:stop]])
                cursor = stop
                game_index += 1
            meta = np.concatenate(metadata)
            spatial = np.unpackbits(packed[start:end], axis=1, count=7942).reshape(-1, 22, 19, 19)
            tensors = [torch.as_tensor(a, device=device).float() for a in
                       (spatial, glob[start:end], meta)]
            r, s = self.point_features(*tensors, torch.as_tensor(actual[start:end], device=device))
            parts.append(torch.cat((r, s), 1))
        return torch.cat(parts)

    def forward(self, games, maximum=160, chunk=4096, rng=None):
        games = [select_points(g, maximum, rng) for g in games]
        values = self.features(games, chunk)
        lengths = [len(g[0]) for g in games]
        x = nn.utils.rnn.pad_sequence(values.split(lengths), batch_first=True)
        ply = nn.utils.rnn.pad_sequence([torch.as_tensor(np.minimum(g.ply.astype(np.int64)//4, 99),
                                                       device=x.device) for g in games], batch_first=True)
        mask = torch.arange(x.shape[1], device=x.device)[None] >= torch.tensor(lengths, device=x.device)[:, None]
        return self.head(x, ply, mask)

    def trunk_state(self):
        return {k: p.detach().cpu().clone() for k, p in self.katago.named_parameters() if p.requires_grad}


def build(katago_python, checkpoint, checkpoint_sha256, device, head_data,
          train_blocks, grad_checkpoint=False, load_katago=load_katago):
    verify_hash(checkpoint, checkpoint_sha256)
    base = load_katago(katago_python, checkpoint, device)
    verify_hash(checkpoint, checkpoint_sha256)
    head = SequenceModel(head_data['config'], head_data['norm'])
    head.load_state_dict(head_data['state_dict'])
    return FineTuner(base, head, train_blocks, grad_checkpoint).to(device)


@torch.no_grad()
def encode(net, games, maximum, chunk, batch=32):
    net.eval()
    return np.concatenate([net(games[i:i+batch], maximum, chunk).cpu().numpy()
                           for i in range(0, len(games), batch)])


def retrieval(net, games, groups, maximum, chunk, seed):
    rng = np.random.default_rng(seed)
    selected = [rng.permutation(g)[:8] for g in groups if len(g) >= 8]
    if len(selected) < 2:
        raise ValueError('validation requires >=2 players with >=8 games')
    e = torch.from_numpy(encode(net, [games[i] for g in selected for i in g], maximum, chunk))
    e = e.reshape(len(selected), 8, -1)
    ref = F.normalize(e[:, :5].mean(1), dim=-1)
    result = {}
    for k in (1, 3):
        score = (F.normalize(e[:, 5:5+k].mean(1), dim=-1) @ ref.T).numpy()
        r = ranks(score, np.arange(len(e)))
        result[str(k)] = dict(top1=float((r == 1).mean()), wtop5=float(weighted5(r).mean()))
    result['wtop5'] = float(np.mean([result[str(k)]['wtop5'] for k in (1, 3)]))
    return result


def train(train_dir, train_manifest_sha256, init_head, init_head_sha256,
          katago_python, checkpoint, checkpoint_sha256, out=None, device='cuda',
          train_blocks=4, steps=2000, players=32, refs=5, points_per_game=24,
          max_moves=160, lr_head=1e-4, lr_trunk=2e-5, warmup=200,
          weight_decay=0.05, temperature=0.1, val_fraction=0.05, eval_every=250,
          seed=42, grad_checkpoint=False, chunk=4096, load_katago=load_katago,
          bench=False):
    if not bench and out is None:
        raise ValueError('out required')
    out = Path(out) if out is not None else None
    if out is not None and (out.exists() or out.with_suffix('.json').exists()):
        raise FileExistsError(out)
    if (min(steps, refs, points_per_game, max_moves, eval_every, chunk) < 1 or players < 2 or
            warmup < 0 or not np.isfinite([lr_head, lr_trunk, weight_decay, temperature]).all() or
            min(lr_head, lr_trunk, temperature) <= 0 or weight_decay < 0):
        raise ValueError('invalid training configuration')
    hyperparameters = dict(train_blocks=train_blocks, steps=steps, players=players, refs=refs,
                           points_per_game=points_per_game, max_moves=max_moves, lr_head=lr_head,
                           lr_trunk=lr_trunk, warmup=warmup, weight_decay=weight_decay,
                           temperature=temperature, val_fraction=val_fraction, eval_every=eval_every,
                           seed=seed, grad_checkpoint=grad_checkpoint, chunk=chunk, device=str(device))
    games, ids, provenance = load_train(train_dir, train_manifest_sha256)
    pt, pv = split_players(ids, val_fraction, seed)
    groups = {p: np.flatnonzero(ids == p) for p in pt+pv}
    eligible = [groups[p] for p in pt if len(groups[p]) >= refs+5]
    if len(eligible) < players:
        raise ValueError('not enough eligible train players')
    head_data = checked_load(init_head, init_head_sha256)
    if head_data['type'] != 'hsl_seqmodel_v1':
        raise ValueError('wrong init head type')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(katago_python, checkpoint, checkpoint_sha256, device, head_data,
                train_blocks, grad_checkpoint, load_katago)
    optimizer = torch.optim.AdamW([
        dict(params=list(net.head.parameters()), lr=lr_head),
        dict(params=[p for p in net.katago.parameters() if p.requires_grad], lr=lr_trunk)],
        weight_decay=weight_decay)
    def evaluate():
        return retrieval(net, games, [groups[p] for p in pv], max_moves, chunk, seed+1)
    def snapshot():
        return net.trunk_state(), {k: v.detach().cpu().clone() for k, v in net.head.state_dict().items()}
    best = initial = evaluate() if not bench else None
    best_step = 0
    best_state = snapshot() if not bench else None
    history = []
    def report(step, metrics, loss, positions, elapsed):
        row = dict(step=step, metrics=metrics, loss=loss, positions_per_second=positions/max(elapsed, 1e-9),
                   peak_gpu_memory_gib=(torch.cuda.max_memory_allocated(device)/2**30
                                        if torch.device(device).type == 'cuda' else None))
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not bench:
        report(0, initial, None, 0, 0)
    if torch.device(device).type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    positions, elapsed = 0, 0.0
    for step in range(1, steps+1):
        net.train()
        k = int(rng.choice([1, 2, 3, 5]))
        chosen = [rng.choice(eligible[i], refs+k, replace=False)
                  for i in rng.choice(len(eligible), players, replace=False)]
        batch = [select_points(games[i], min(max_moves, len(games[i][0]))) for g in chosen for i in g]
        batch = [select_points(g, points_per_game, rng) for g in batch]
        factor = (step/max(1, warmup) if step <= warmup else
                  0.5*(1+math.cos(math.pi*(step-warmup)/max(1, steps-warmup))))
        for group, lr in zip(optimizer.param_groups, (lr_head, lr_trunk)):
            group['lr'] = lr*factor
        optimizer.zero_grad(set_to_none=True)
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        embeddings = net(batch, points_per_game, chunk).reshape(players, refs+k, -1)
        loss = prototype_loss(embeddings, references=refs, temperature=temperature)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        elapsed += time.perf_counter()-start
        positions += sum(len(g[0]) for g in batch)
        if step % eval_every == 0 or step == steps:
            metrics = evaluate() if not bench else None
            report(step, metrics, float(loss.detach()), positions, elapsed)
            positions, elapsed = 0, 0.0
            if not bench and metrics['wtop5'] > best['wtop5']:
                best, best_step, best_state = metrics, step, snapshot()
    metadata = dict(config=dict(head_data['config'], max_moves=max_moves), norm=head_data['norm'],
                    checkpoint_sha256=checkpoint_sha256, train_blocks=train_blocks,
                    history=history, best_step=best_step, val_metrics=best, initial_val_metrics=initial,
                    hyperparameters=hyperparameters, train_manifest_sha256=train_manifest_sha256,
                    init_head_sha256=init_head_sha256, players_train=pt, players_val=pv, provenance=provenance)
    if not bench:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('xb') as f:
            torch.save(dict(type='hsl_finetune_v1', trunk_state=best_state[0],
                            state_dict=best_state[1], **metadata), f)
        write_json(out.with_suffix('.json'), dict(**metadata, sha256=sha256(out)))
    return metadata


def embed(model, model_sha256, hsl_in, out, katago_python, checkpoint,
          checkpoint_sha256, device='cuda', chunk=4096, load_katago=load_katago):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if chunk < 1:
        raise ValueError('chunk must be positive')
    data = checked_load(model, model_sha256)
    if data['type'] != 'hsl_finetune_v1' or data['checkpoint_sha256'] != checkpoint_sha256:
        raise ValueError('wrong fine-tune model type or base checkpoint SHA')
    net = build(katago_python, checkpoint, checkpoint_sha256, device, data,
                data['train_blocks'], load_katago=load_katago)
    if set(data['trunk_state']) != set(net.trunk_state()):
        raise ValueError('trainable trunk parameter mismatch')
    with torch.no_grad():
        parameters = dict(net.katago.named_parameters())
        for name, value in data['trunk_state'].items():
            parameters[name].copy_(value)
    paths = sorted(Path(hsl_in).glob('hsl_*.npz'))
    if not paths:
        raise ValueError('no HSL inputs')
    report = dict(model_sha256=model_sha256, checkpoint_sha256=checkpoint_sha256, files={})
    # Validate all input units before creating the output directory.
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            for prefix in ('candidate', 'query'):
                input_games(z, prefix+'_', len(z[prefix+'_valid']))
    out.mkdir(parents=True, exist_ok=False)
    for path in paths:
        digest = sha256(path)
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if '_move_' not in k and 'input_' not in k}
            counts = {}
            for prefix in ('candidate', 'query'):
                valid = z[prefix+'_valid']
                if valid.dtype != np.bool_ or valid.shape != z[prefix+'_owner'].shape:
                    raise ValueError('invalid valid array')
                games = input_games(z, prefix+'_', len(valid))
                valid = valid & np.asarray([len(g[0]) > 0 for g in games])
                ix = np.flatnonzero(valid)
                vectors = np.zeros((len(valid), data['config']['out_dim']), np.float32)
                if len(ix):
                    vectors[ix] = encode(net, [games[i] for i in ix], data['config']['max_moves'], chunk)
                arrays[prefix+'_residual'], arrays[prefix+'_valid'] = vectors, valid
                counts[prefix] = dict(games=len(valid), invalid=int((~valid).sum()))
        verify_hash(path, digest)
        with (out/path.name).open('xb') as f:
            np.savez_compressed(f, **arrays)
        report['files'][path.name] = dict(input_sha256=digest, **counts)
    write_json(out/'manifest.json', report)
    return report


@torch.no_grad()
def selfcheck(hsl_in, katago_python, checkpoint, checkpoint_sha256, device='cuda',
              games=50, chunk=4096, load_katago=load_katago):
    if games < 1 or chunk < 1:
        raise ValueError('games and chunk must be positive')
    verify_hash(checkpoint, checkpoint_sha256)
    base = load_katago(katago_python, checkpoint, device)
    verify_hash(checkpoint, checkpoint_sha256)
    # The head is never used, but supplies the device for features().
    net = FineTuner(base, nn.Linear(1, 1), 0).to(device).eval()
    digest = sha256(hsl_in)
    with np.load(hsl_in, allow_pickle=False) as z:
        cached = input_games(z, 'candidate_', len(z['candidate_valid']))[:games]
        required = ['candidate_move_'+k for k in ('offsets', 'residual', 'scalar', 'ply')]
        if any(k not in z for k in required):
            raise ValueError('missing move arrays')
        offsets = z['candidate_move_offsets']
        if not np.array_equal(offsets, z['candidate_input_offsets']) or not np.array_equal(
                z['candidate_move_ply'], z['candidate_input_ply']):
            raise ValueError('move/input positions differ')
        nonempty = [g for g in cached if len(g[0])]
        if not nonempty:
            raise ValueError('no points to selfcheck')
        features = net.features(nonempty, chunk).cpu().numpy()
        n = len(features)
        width = features.shape[1]-3
        expected = np.concatenate((z['candidate_move_residual'][:n].astype(np.float32),
                                   z['candidate_move_scalar'][:n]), 1)
        if features.shape != expected.shape:
            raise ValueError('move/input feature shapes differ')
        diff = np.abs(features-expected)
        result = {name: dict(max_abs=float(d.max()), mean_abs=float(d.mean()))
                  for name, d in [('residual', diff[:, :width]), ('scalar', diff[:, width:])]}
        result['points'] = n
    verify_hash(hsl_in, digest)
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'embed', 'bench', 'selfcheck'):
        p = sub.add_parser(command)
        for name in ('katago-python', 'checkpoint', 'checkpoint-sha256'):
            p.add_argument('--'+name, required=True)
        p.add_argument('--device', default='cuda')
        p.add_argument('--chunk', type=int, default=4096)
        if command in ('train', 'bench'):
            for name in ('train-dir', 'train-manifest-sha256', 'init-head', 'init-head-sha256'):
                p.add_argument('--'+name, required=True)
            if command == 'train':
                p.add_argument('--out', required=True)
            for name, default in dict(train_blocks=4, steps=2000, players=32, refs=5,
                                      points_per_game=24, max_moves=160, warmup=200,
                                      eval_every=250, seed=42).items():
                p.add_argument('--'+name.replace('_', '-'), type=int, default=default)
            for name, default in dict(lr_head=1e-4, lr_trunk=2e-5, weight_decay=0.05,
                                      temperature=0.1, val_fraction=0.05).items():
                p.add_argument('--'+name.replace('_', '-'), type=float, default=default)
            p.add_argument('--grad-checkpoint', action='store_true')
        elif command == 'embed':
            for name in ('model', 'model-sha256', 'hsl-in', 'out'):
                p.add_argument('--'+name, required=True)
        else:
            p.add_argument('--hsl-in', required=True)
            p.add_argument('--games', type=int, default=50)
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'bench':
        train(**args, bench=True)
    else:
        {'train': train, 'embed': embed, 'selfcheck': selfcheck}[command](**args)


if __name__ == '__main__':
    main()
