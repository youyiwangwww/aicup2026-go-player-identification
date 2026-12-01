"""Train-only, no-replacement player episodes and cosine set loss."""
import numpy as np
import torch
import torch.nn.functional as F


class EpisodeSampler:
    def __init__(self, labels, game_ids, partitions, ranks=None, p=32, references=10, seed=42, hard_probability=0.0):
        labels, game_ids, partitions = map(np.asarray, (labels, game_ids, partitions))
        if set(partitions.tolist()) != {"train"} or len(set(game_ids.tolist())) != len(game_ids):
            raise ValueError("episodes require unique games from R1 train only")
        if not 0 <= hard_probability <= 1 or p < 2 or references < 1:
            raise ValueError("invalid episode configuration")
        self.indices = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
        self.indices = {c: ix for c, ix in self.indices.items() if len(ix) >= references + 5}
        self.players = sorted(self.indices)
        if len(self.players) < p:
            raise ValueError("not enough players with >= references+5 distinct games")
        self.p, self.references = p, references
        self.rng = np.random.default_rng(seed)
        self.hard_probability = hard_probability
        self.rank_groups = {}
        if ranks is not None:
            ranks = np.asarray(ranks)
            for c in self.players:
                rs = set(ranks[self.indices[c]].tolist())
                if len(rs) != 1:
                    raise ValueError("inconsistent rank for player")
                self.rank_groups.setdefault(next(iter(rs)), []).append(c)
        if hard_probability and not any(len(g) >= p for g in self.rank_groups.values()):
            raise ValueError("hard negatives require a rank with enough eligible train players")

    def sample(self):
        pool = self.players
        hard = self.rng.random() < self.hard_probability
        if hard:
            groups = [g for g in self.rank_groups.values() if len(g) >= self.p]
            pool = groups[int(self.rng.integers(len(groups)))]
        players = self.rng.choice(pool, self.p, replace=False)
        k = int(self.rng.choice([1, 2, 3, 5]))
        ids = np.stack([self.rng.choice(self.indices[int(c)], self.references+k, replace=False) for c in players])
        return {"indices": ids, "players": players, "K": k, "hard": hard}

    def state_dict(self):
        return self.rng.bit_generator.state

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state


def prototype_loss(embeddings, references=10, temperature=0.1):
    if temperature <= 0 or not 0 < references < embeddings.shape[1]:
        raise ValueError("positive temperature and disjoint support/query required")
    ref = F.normalize(embeddings[:, :references].float().mean(1), dim=-1)
    query = F.normalize(embeddings[:, references:].float().mean(1), dim=-1)
    logits = query @ ref.T / temperature
    return F.cross_entropy(logits, torch.arange(len(logits), device=logits.device))
