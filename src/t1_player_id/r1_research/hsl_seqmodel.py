"""Train-only HumanSL move-sequence retrieval and compatible HSL export."""
import argparse
from copy import deepcopy
from contextlib import nullcontext
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .contracts import ranks, weighted5, sha256, verify_hash, write_json
from .episodic import prototype_loss
from .hsl_projection import load_train as verify_train, split_players


def sequences(z, prefix, count):
    """Validate CSR arrays before exposing per-game views."""
    offsets, residual, scalar, ply = [z[prefix + k] for k in
                                    ('move_offsets', 'move_residual', 'move_scalar', 'move_ply')]
    if (offsets.dtype != np.int64 or offsets.shape != (count + 1,) or
            offsets[0] != 0 or np.any(np.diff(offsets) < 0) or
            residual.ndim != 2 or residual.shape[1] != 384 or
            offsets[-1] != len(residual) or scalar.shape != (len(residual), 3) or
            ply.shape != (len(residual),) or not np.issubdtype(ply.dtype, np.integer) or
            np.any(ply < 0)):
        raise ValueError('invalid move CSR arrays')
    result = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        if np.any(np.diff(ply[a:b].astype(np.int64)) < 0):
            raise ValueError('move ply must be increasing')
        result.append((residual[a:b], scalar[a:b], ply[a:b]))
    return result


LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def load_train(directory, digest, with_ranks=False, with_game_ids=False):
    _, _, provenance = verify_train(directory, digest)
    games, ids = [], []
    levels, player_levels = [], {}
    game_ids = [] if with_game_ids else None
    for path in sorted(Path(directory).glob('train_shard_*.npz')):
        verify_hash(path, provenance['shards_sha256'][path.name])
        with np.load(path, allow_pickle=False) as z:
            seq = sequences(z, '', len(z['player_id']))
            if with_game_ids:
                shard_ids = z['game_id'] if 'game_id' in z else None
                if (shard_ids is None or shard_ids.shape != (len(seq),) or
                        shard_ids.dtype.kind != 'U' or np.any(shard_ids == '')):
                    raise ValueError(f'{path}: invalid or missing game_id array')
            if with_ranks and ('source' not in z or z['source'].shape != z['player_id'].shape):
                raise ValueError('invalid rank source array')
            for i, game in enumerate(seq):
                if z['valid'][i] and len(game[0]):
                    if not all(np.isfinite(a).all() for a in game):
                        raise ValueError('nonfinite valid moves')
                    games.append(game)
                    ids.append(str(z['player_id'][i]))
                    if with_game_ids:
                        game_ids.append(str(shard_ids[i]))
                    if with_ranks:
                        source = str(z['source'][i])
                        names = ['train_' + level + '.csv' for level in LEVELS]
                        if source not in names:
                            raise ValueError('invalid rank source name: ' + source)
                        level = names.index(source)
                        pid = ids[-1]
                        if pid in player_levels and player_levels[pid] != level:
                            raise ValueError('mixed levels for player: ' + pid)
                        player_levels[pid] = level
                        levels.append(level)
        verify_hash(path, provenance['shards_sha256'][path.name])
    verify_hash(Path(directory)/'manifest.json', digest)
    if not games:
        raise ValueError('no valid nonempty games')
    result = games, np.asarray(ids), provenance
    if with_ranks:
        result = (*result, np.asarray(levels, dtype=np.int64))
    return (*result, np.asarray(game_ids)) if with_game_ids else result


def sample_players(rng, count, players, levels=None, probability=0.0, window=1):
    """Return eligible-player indices; the disabled path uses no extra RNG."""
    if probability > 0 and rng.random() < probability:
        levels = np.asarray(levels)
        anchor = rng.choice(np.unique(levels))
        candidates = np.flatnonzero(np.abs(levels - anchor) <= window)
        while len(candidates) < players:
            window += 1
            candidates = np.flatnonzero(np.abs(levels - anchor) <= window)
        return rng.choice(candidates, players, replace=False)
    return rng.choice(count, players, replace=False)


class Plateau:
    """Track consecutive non-improving evaluations after warmup."""
    def __init__(self, patience):
        self.patience = patience
        self.factor = 1.0
        self.stale = 0

    def evaluate(self, improved):
        self.stale = 0 if improved else self.stale + 1
        if self.stale >= self.patience:
            self.stale = 0
            new_factor = max(1 / 64, self.factor * 0.5)
            if new_factor < self.factor:
                self.factor = new_factor
                return self.factor
        return None


def normalization(games, indices):
    # Float64 streaming moments avoid materializing the full move corpus.
    total = np.zeros(387, np.float64)
    square = total.copy()
    count = 0
    for i in indices:
        r, s, _ = games[i]
        x = np.concatenate((r, s), axis=1).astype(np.float64)
        total += x.sum(0)
        square += np.square(x).sum(0)
        count += len(x)
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 0)).clip(1e-6)
    return dict(mean=mean.astype(np.float32), std=std.astype(np.float32), moves=count)


def select_moves(game, maximum, rng=None):
    order = np.argsort(game[2], kind='stable')
    if len(order) > maximum:
        order = order[:maximum] if rng is None else np.sort(rng.choice(order, maximum, replace=False))
        order = order[np.argsort(game[2][order], kind='stable')]
    return tuple(a[order] for a in game)


def augment_moves(game, rng, move_drop=0.0, crop_prob=0.0):
    """Crop in ply order, then independently drop moves for training only."""
    if move_drop == 0 and crop_prob == 0:
        return game
    n = len(game[0])
    if n == 0:
        raise ValueError('cannot augment empty games')
    order = np.argsort(game[2], kind='stable')
    if crop_prob > 0 and rng.random() < crop_prob:
        length = int(rng.integers(min(16, n), n + 1))
        start = int(rng.integers(n - length + 1))
        order = order[start:start + length]
    if move_drop > 0:
        keep = rng.random(len(order)) >= move_drop
        if not keep.any():
            keep[int(rng.integers(len(order)))] = True
        order = order[keep]
    return tuple(a[order] for a in game)


def batch_moves(games, maximum, device, rng=None):
    chosen = [select_moves(g, maximum, rng) for g in games]
    length = max(len(g[0]) for g in chosen)
    if length == 0 or any(not len(g[0]) for g in chosen):
        raise ValueError('cannot encode empty games')
    x = np.zeros((len(games), length, 387), np.float32)
    ply = np.zeros((len(games), length), np.int64)
    mask = np.ones((len(games), length), bool)
    for i, (r, s, p) in enumerate(chosen):
        n = len(r)
        x[i, :n] = np.concatenate((r, s), 1)
        ply[i, :n] = np.minimum(p.astype(np.int64)//4, 99)
        mask[i, :n] = False
    return tuple(torch.as_tensor(a, device=device) for a in (x, ply, mask))


class SequenceModel(nn.Module):
    def __init__(self, config, norm):
        super().__init__()
        d = config['d_model']
        self.register_buffer('mean', torch.as_tensor(norm['mean']).float())
        self.register_buffer('std', torch.as_tensor(norm['std']).float())
        self.ply = nn.Embedding(100, d)
        self.input = nn.Linear(387 + d, d)
        layer = nn.TransformerEncoderLayer(d, config['heads'], d * 4, config.get('dropout', 0.1),
                                          batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config['layers'], enable_nested_tensor=False)
        self.query = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.output = nn.Linear(d * 2, config['out_dim'])

    def forward(self, x, ply, mask):
        x = self.input(torch.cat(((x-self.mean)/self.std, self.ply(ply)), -1))
        x = self.encoder(x, src_key_padding_mask=mask)
        weights = (x @ self.query / math.sqrt(x.shape[-1])).masked_fill(mask, -torch.inf)
        attention = (weights.softmax(-1).unsqueeze(-1)*x).sum(1)
        mean = x.masked_fill(mask.unsqueeze(-1), 0).sum(1) / (~mask).sum(1, keepdim=True)
        return F.normalize(self.output(torch.cat((attention, mean), -1)).float(), dim=-1)


@torch.no_grad()
def encode(model, games, maximum, device, batch=256):
    model.eval()
    return np.concatenate([model(*batch_moves(games[i:i+batch], maximum, device)).cpu().numpy()
                           for i in range(0, len(games), batch)])


def retrieval(model, games, groups, maximum, device, seed):
    rng = np.random.default_rng(seed)
    selected = [rng.permutation(g)[:8] for g in groups if len(g) >= 8]
    if len(selected) < 2:
        raise ValueError('validation requires >=2 players with >=8 games')
    e = encode(model, [games[i] for group in selected for i in group], maximum, device)
    e = torch.from_numpy(e.reshape(len(selected), 8, -1))
    ref = F.normalize(e[:, :5].mean(1), dim=-1)
    result = {}
    for k in (1, 3):
        score = (F.normalize(e[:, 5:5+k].mean(1), dim=-1) @ ref.T).numpy()
        r = ranks(score, np.arange(len(e)))
        result[str(k)] = dict(top1=float((r == 1).mean()), wtop5=float(weighted5(r).mean()))
    result['wtop5'] = float(np.mean([result[str(k)]['wtop5'] for k in (1, 3)]))
    return result


def read_players_file(path, digest, kind='player'):
    verify_hash(path, digest)
    players = set()
    with Path(path).open(encoding='utf-8', newline='\n') as f:
        for line in f:
            player = line[:-2] if line.endswith('\r\n') else line.removesuffix('\n')
            if not player or player != player.strip():
                raise ValueError(f'empty {kind} id or surrounding whitespace in {kind}s file')
            if player in players:
                raise ValueError(f'duplicate {kind} id in {kind}s file: {player}')
            players.add(player)
    if not players:
        raise ValueError(f'empty {kind}s file')
    return players


def train(train_dir, train_manifest_sha256, out, d_model=256, layers=4, heads=8,
          out_dim=256, max_moves=160, steps=20000, players=128, refs=5, lr=3e-4,
          weight_decay=0.05, warmup=500, temperature=0.1, val_fraction=0.05,
          eval_every=500, seed=42, device='cuda', bf16=False,
          dropout=0.1, move_drop=0.0, crop_prob=0.0, ema=0.0,
          rank_batch_prob=0.0, rank_window=1, lr_plateau_patience=0,
          players_file=None, players_file_sha256=None, games_file=None, games_file_sha256=None):
    if (players_file is None) != (players_file_sha256 is None):
        raise ValueError('players_file and players_file_sha256 must be supplied together')
    if (games_file is None) != (games_file_sha256 is None):
        raise ValueError('games_file and games_file_sha256 must be supplied together')
    out = Path(out)
    if out.exists() or out.with_suffix('.json').exists():
        raise FileExistsError(out)
    if (min(d_model, layers, heads, out_dim, max_moves, steps, refs, eval_every) < 1 or
            players < 2 or d_model % heads or warmup < 0 or
            not np.isfinite([lr, weight_decay, temperature]).all() or
            lr <= 0 or weight_decay < 0 or temperature <= 0 or
            not 0 <= dropout <= 0.9 or not 0 <= move_drop <= 0.9 or
            not 0 <= crop_prob <= 1 or not 0 <= ema < 1 or
            not 0 <= rank_batch_prob <= 1 or
            not isinstance(rank_window, (int, np.integer)) or rank_window < 0 or
            not isinstance(lr_plateau_patience, (int, np.integer)) or lr_plateau_patience < 0):
        raise ValueError('invalid training configuration')
    listed = read_players_file(players_file, players_file_sha256) if players_file is not None else None
    if games_file is not None:
        if not Path(games_file).is_file():
            raise ValueError(f'missing games file: {games_file}')
        listed_games = read_players_file(games_file, games_file_sha256, 'game')
    with_ranks = rank_batch_prob > 0
    loaded = load_train(train_dir, train_manifest_sha256, with_ranks=with_ranks,
                        **({'with_game_ids': True} if games_file is not None else {}))
    games, ids, provenance = loaded[:3]
    levels = loaded[3] if with_ranks else None
    player_filter = None
    if listed is not None:
        keep = np.isin(ids, sorted(listed))
        total = len(games)
        games = [game for game, kept in zip(games, keep) if kept]
        ids = ids[keep]
        if not games:
            raise ValueError('no listed player has valid games')
        if with_ranks:
            levels = levels[keep]
        present = len(set(ids))
        player_filter = dict(path=str(players_file), sha256=players_file_sha256,
                             listed=len(listed), present=present, absent=len(listed)-present,
                             games_kept=len(games), games_dropped=total-len(games))
    if games_file is not None:
        game_ids = loaded[-1]
        if listed is not None:
            game_ids = game_ids[keep]
        keep = np.isin(game_ids, sorted(listed_games))
        if not keep.any():
            raise ValueError('no listed game has valid moves after player filtering')
        present = len(set(game_ids[keep]))
        games = [game for game, kept in zip(games, keep) if kept]
        ids = ids[keep]
        if with_ranks:
            levels = levels[keep]
        game_filter = dict(path=str(games_file), sha256=games_file_sha256,
                           listed=len(listed_games), present=present,
                           absent=len(listed_games)-present, games_kept=len(games),
                           games_dropped=len(game_ids)-len(games))
    pt, pv = split_players(ids, val_fraction, seed)
    norm = normalization(games, np.flatnonzero(np.isin(ids, pt)))
    groups = {p: np.flatnonzero(ids == p) for p in pt + pv}
    eligible = [groups[p] for p in pt if len(groups[p]) >= refs+5]
    eligible_levels = [levels[g[0]] for g in eligible] if with_ranks else None
    if len(eligible) < players:
        raise ValueError('not enough eligible train players')
    config = dict(d_model=d_model, layers=layers, heads=heads, out_dim=out_dim,
                  max_moves=max_moves, dropout=dropout)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SequenceModel(config, norm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    evaluation_model = deepcopy(model).requires_grad_(False) if ema > 0 else model
    def evaluate():
        return retrieval(evaluation_model, games, [groups[p] for p in pv], max_moves, device, seed+1)
    best = evaluate()
    initial = best
    history = [dict(step=0, metrics=best)]
    best_step = 0
    state = {k: v.detach().cpu().clone() for k, v in evaluation_model.state_dict().items()}
    plateau = Plateau(lr_plateau_patience) if lr_plateau_patience > 0 else None
    for step in range(1, steps+1):
        model.train()
        k = int(rng.choice([1, 2, 3, 5]))
        chosen = [rng.choice(eligible[i], refs+k, replace=False)
                  for i in sample_players(rng, len(eligible), players, eligible_levels,
                                          rank_batch_prob, rank_window)]
        training_games = [augment_moves(games[i], rng, move_drop, crop_prob)
                          for group in chosen for i in group]
        batch = batch_moves(training_games, max_moves, device, rng)
        factor = (step/max(1, warmup) if step <= warmup else
                  plateau.factor if plateau is not None else
                  0.5*(1+math.cos(math.pi*(step-warmup)/max(1, steps-warmup))))
        for group in optimizer.param_groups:
            group['lr'] = lr*factor
        optimizer.zero_grad(set_to_none=True)
        context = torch.autocast('cuda', dtype=torch.bfloat16) if bf16 and torch.device(device).type == 'cuda' else nullcontext()
        with context:
            embeddings = model(*batch).reshape(players, refs+k, out_dim)
            loss = prototype_loss(embeddings, references=refs, temperature=temperature)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if ema > 0:
            with torch.no_grad():
                for average, parameter in zip(evaluation_model.parameters(), model.parameters()):
                    average.mul_(ema).add_(parameter, alpha=1 - ema)
                for average, buffer in zip(evaluation_model.buffers(), model.buffers()):
                    average.copy_(buffer)
        if step % eval_every == 0 or step == steps:
            metrics = evaluate()
            history.append(dict(step=step, metrics=metrics, loss=float(loss.detach())))
            if plateau is not None and step > warmup:
                halved = plateau.evaluate(metrics['wtop5'] > best['wtop5'])
                if halved is not None:
                    history[-1]['lr_plateau_factor'] = halved
            print(json.dumps(history[-1]), flush=True)
            if metrics['wtop5'] > best['wtop5']:
                best, best_step = metrics, step
                state = {k: v.detach().cpu().clone() for k, v in evaluation_model.state_dict().items()}
    metadata = dict(config=config, best_step=best_step, val_metrics=best, history=history,
                    initial_val_metrics=initial, train_manifest_sha256=train_manifest_sha256,
                    players_train=pt, players_val=pv, provenance=provenance, player_filter=player_filter,
                    hyperparameters=dict(steps=steps, players=players, refs=refs, lr=lr,
                                         weight_decay=weight_decay, warmup=warmup,
                                         temperature=temperature, val_fraction=val_fraction,
                                         eval_every=eval_every, seed=seed, device=str(device), bf16=bf16,
                                         dropout=dropout, move_drop=move_drop, crop_prob=crop_prob, ema=ema,
                                         rank_batch_prob=rank_batch_prob, rank_window=rank_window,
                                         lr_plateau_patience=lr_plateau_patience))
    serial_norm = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in norm.items()}
    if players_file is not None:
        verify_hash(players_file, players_file_sha256)
    if games_file is not None:
        verify_hash(games_file, games_file_sha256)
        metadata['game_filter'] = game_filter
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('xb') as f:
        torch.save(dict(type='hsl_seqmodel_v1', state_dict=state, norm=serial_norm, **metadata), f)
    write_json(out.with_suffix('.json'), dict(**metadata, norm=serial_norm, sha256=sha256(out)))
    return metadata


def embed(model, model_sha256, hsl_in, out, device='cuda', batch=256, max_ply=None):
    if max_ply is not None:
        if (isinstance(max_ply, (bool, np.bool_)) or
                not isinstance(max_ply, (int, np.integer)) or max_ply < 1):
            raise ValueError('max_ply must be a positive integer')
        max_ply = int(max_ply)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if batch < 1:
        raise ValueError('batch must be positive')
    verify_hash(model, model_sha256)
    checkpoint = torch.load(model, map_location='cpu', weights_only=True)
    verify_hash(model, model_sha256)
    if checkpoint['type'] != 'hsl_seqmodel_v1':
        raise ValueError('wrong model type')
    net = SequenceModel(checkpoint['config'], checkpoint['norm']).to(device)
    net.load_state_dict(checkpoint['state_dict'])
    net.eval()
    paths = sorted(Path(hsl_in).glob('hsl_*.npz'))
    if not paths:
        raise ValueError('no HSL inputs')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(model_sha256=model_sha256, max_ply=max_ply, files={})
    for path in paths:
        digest = sha256(path)
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if '_move_' not in k}
            counts = {}
            emptied_by_max_ply = 0
            for prefix in ('candidate', 'query'):
                valid = z[prefix+'_valid']
                if valid.dtype != np.bool_ or valid.shape != z[prefix+'_owner'].shape:
                    raise ValueError('invalid valid array')
                games = sequences(z, prefix+'_', len(valid))
                valid = valid & np.asarray([len(g[0]) > 0 for g in games], dtype=bool)
                if max_ply is not None:
                    truncated = []
                    for residual, scalar, ply in games:
                        end = len(ply)
                        if end and max_ply <= int(ply[-1]):
                            end = ply.searchsorted(max_ply)
                        truncated.append((residual[:end], scalar[:end], ply[:end]))
                    nonempty = np.asarray([len(g[0]) > 0 for g in truncated], dtype=bool)
                    emptied_by_max_ply += int(np.count_nonzero(valid & ~nonempty))
                    valid = valid & nonempty
                    games = truncated
                ix = np.flatnonzero(valid)
                vectors = np.zeros((len(valid), checkpoint['config']['out_dim']), np.float32)
                if len(ix):
                    if any(not all(np.isfinite(a).all() for a in games[i]) for i in ix):
                        raise ValueError('nonfinite valid moves')
                    vectors[ix] = encode(net, [games[i] for i in ix], checkpoint['config']['max_moves'], device, batch)
                arrays[prefix+'_residual'] = vectors
                arrays[prefix+'_valid'] = valid
                counts[prefix] = dict(games=len(valid), invalid=int((~valid).sum()))
        verify_hash(path, digest)
        with (out/path.name).open('xb') as f:
            np.savez_compressed(f, **arrays)
        report['files'][path.name] = dict(input_sha256=digest, emptied_by_max_ply=emptied_by_max_ply, **counts)
    write_json(out/'manifest.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    for name in ('train-dir', 'train-manifest-sha256', 'out'):
        t.add_argument('--'+name, required=True)
    for name, default in dict(d_model=256, layers=4, heads=8, out_dim=256, max_moves=160,
                              steps=20000, players=128, refs=5, warmup=500, eval_every=500, seed=42,
                              rank_window=1, lr_plateau_patience=0).items():
        t.add_argument('--'+name.replace('_', '-'), type=int, default=default)
    for name, default in dict(lr=3e-4, weight_decay=0.05, temperature=0.1, val_fraction=0.05,
                              dropout=0.1, move_drop=0.0, crop_prob=0.0, ema=0.0, rank_batch_prob=0.0).items():
        t.add_argument('--'+name.replace('_', '-'), type=float, default=default)
    t.add_argument('--bf16', action='store_true')
    t.add_argument('--players-file')
    t.add_argument('--players-file-sha256')
    t.add_argument('--games-file')
    t.add_argument('--games-file-sha256')
    e = sub.add_parser('embed')
    for name in ('model', 'model-sha256', 'hsl-in', 'out'):
        e.add_argument('--'+name, required=True)
    e.add_argument('--batch', type=int, default=256)
    e.add_argument('--max-ply', type=int)
    for p in (t, e):
        p.add_argument('--device', default='cuda')
    args = vars(parser.parse_args())
    command = args.pop('command')
    (train if command == 'train' else embed)(**args)


if __name__ == '__main__':
    main()
