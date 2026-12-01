"""Train-only HumanSL projection and preregistered development comparison."""
import argparse
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import torch

from . import backend, matched_eval
from .contracts import (EPISODES, SELECTION, ranks, weighted5, sha256,
                        verify_hash, write_json)
from .episodic import prototype_loss
from .humansl_eval import hsl_scores, predictions, metric, BETAS, beta_grid
from .humansl_features import align
from .official_predict_hsl import Projection

DIAGNOSTIC = {"v2": ("v2_e3", "v2_e4"), "v1": ("v1_e2",)}
CAUTION = ("Betas are selected on selection development episodes; non-selection "
           "episodes are previously used development diagnostics, not independent confirmation.")


def load_train(directory, manifest_sha256):
    directory = Path(directory)
    verify_hash(directory/"manifest.json", manifest_sha256)
    manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") != "train":
        raise ValueError("train manifest required")
    selection_path = directory/"selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    xs, ids, hashes, fallback = [], [], {}, False
    for path in sorted(directory.glob("train_shard_*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        verify_hash(path, meta["sha256"])
        if "selection_sha256" in selection and meta.get("selection_sha256") != selection["selection_sha256"]:
            raise ValueError("shard selection mismatch")
        if "units" in manifest and manifest["units"].get(path.stem, {}).get("sha256") != meta["sha256"]:
            raise ValueError("manifest shard mismatch")
        with np.load(path, allow_pickle=False) as z:
            x, pid, valid = z["residual"], z["player_id"], z["valid"]
            if (x.shape != (len(pid), 384) or pid.ndim != 1 or
                    valid.shape != pid.shape or valid.dtype != np.bool_ or
                    not np.isfinite(x[valid]).all()):
                raise ValueError("invalid training arrays")
            if "partition" in z:
                if z["partition"].shape != pid.shape or not np.all(z["partition"] == "train"):
                    raise ValueError("non-train player in shard")
            else:
                fallback = True
            xs.append(x[valid].astype(np.float32)); ids.append(pid[valid].astype(str))
        verify_hash(path, meta["sha256"])
        hashes[path.name] = meta["sha256"]
    if not xs or not sum(map(len, xs)):
        raise ValueError("no valid training games")
    verify_hash(directory/"manifest.json", manifest_sha256)
    return np.concatenate(xs), np.concatenate(ids), {
        "shards_sha256": hashes, "selection_sha256": sha256(selection_path),
        "partition_verification": "selection.json present and manifest.mode=train" if fallback else "all shard partitions=train"}


def split_players(ids, fraction, seed):
    players = np.unique(ids)
    if not 0 < fraction < 1 or len(players) < 3:
        raise ValueError("need >=3 players and 0<val_fraction<1")
    players = np.random.default_rng(seed).permutation(players)
    n = max(1, int(np.ceil(len(players)*fraction)))
    if n >= len(players)-1:
        raise ValueError("need at least two train players")
    return sorted(players[n:].tolist()), sorted(players[:n].tolist())


def retrieval(model, x, groups, seed):
    rng = np.random.default_rng(seed)
    selected = [rng.permutation(g)[:8] for g in groups if len(g) >= 8]
    if not selected:
        raise ValueError("validation requires players with >=8 valid games")
    with torch.no_grad():
        e = model(x[torch.as_tensor(np.array(selected), device=x.device)]).cpu().numpy()
    ref = backend.l2(e[:, :5].mean(1))
    result = {}
    for k in (1, 3):
        r = ranks(backend.l2(e[:, 5:5+k].mean(1)) @ ref.T, np.arange(len(e)))
        result[str(k)] = {"top1": float((r == 1).mean()), "wtop5": float(weighted5(r).mean())}
    result["wtop5"] = float(np.mean([result[str(k)]["wtop5"] for k in (1, 3)]))
    result["players"] = len(selected)
    return result


def fold_linear(model, mean, std):
    w = model.weight.detach().cpu() / torch.as_tensor(std)
    b = model.bias.detach().cpu() - w @ torch.as_tensor(mean)
    return w, b


def train(train_dir, train_manifest_sha256, out, out_dim=256, steps=3000,
          players=256, lr=1e-3, weight_decay=1e-4, temperature=0.1,
          val_fraction=0.05, eval_every=250, seed=42, device="cuda"):
    out = Path(out)
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    if min(out_dim, steps, players, eval_every) < 1 or players < 2 or not np.isfinite([lr, weight_decay, temperature]).all() or lr <= 0 or weight_decay < 0 or temperature <= 0:
        raise ValueError("invalid training hyperparameters")
    x, ids, provenance = load_train(train_dir, train_manifest_sha256)
    pt, pv = split_players(ids, val_fraction, seed)
    mask = np.isin(ids, pt)
    mean = x[mask].mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x[mask].std(0, dtype=np.float64), 1e-6).astype(np.float32)
    groups = {p: np.flatnonzero(ids == p) for p in pt+pv}
    eligible = {k: [groups[p] for p in pt if len(groups[p]) >= 5+k] for k in (1, 2, 3, 5)}
    if any(len(g) < players for g in eligible.values()):
        raise ValueError("not enough train players with 5+K valid games for every K")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = torch.nn.Linear(384, out_dim).to(device)
    tensor = torch.as_tensor((x-mean)/std, device=device)
    val_groups = [groups[p] for p in pv]
    initial = retrieval(model, tensor, val_groups, seed+1)
    best, best_step, best_state = initial, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = [{"step": 0, "metrics": initial}]
    for step in range(1, steps+1):
        k = int(rng.choice([1, 2, 3, 5]))
        batch = [rng.choice(eligible[k][i], 5+k, replace=False)
                 for i in rng.choice(len(eligible[k]), players, replace=False)]
        optimizer.zero_grad()
        loss = prototype_loss(model(tensor[torch.as_tensor(np.array(batch), device=device)]), references=5, temperature=temperature)
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            scores = retrieval(model, tensor, val_groups, seed+1)
            history.append({"step": step, "metrics": scores})
            if scores["wtop5"] > best["wtop5"]:
                best, best_step = scores, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    w, b = fold_linear(model, mean, std)
    metadata = dict(train_manifest_sha256=train_manifest_sha256, best_step=best_step,
                    val_metrics=best, initial_val_metrics=initial, validation_history=history,
                    hyperparameters=dict(out_dim=out_dim, steps=steps, players=players, lr=lr,
                    weight_decay=weight_decay, temperature=temperature, val_fraction=val_fraction,
                    eval_every=eval_every, seed=seed, device=str(device)), players_train=pt,
                    players_val=pv, games_used=len(x), games_train=int(mask.sum()),
                    games_val=int((~mask).sum()), provenance=provenance)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        torch.save(dict(type="linear_l2", weight=w, bias=b, in_dim=384, out_dim=out_dim, **metadata), f)
    restored = Projection(out)
    sample = x[:min(256, len(x))]
    expected = (((sample.astype(np.float64)-mean.astype(np.float64))/std.astype(np.float64))
                @ model.weight.detach().cpu().numpy().astype(np.float64).T
                + model.bias.detach().cpu().numpy().astype(np.float64))
    np.testing.assert_allclose(restored.apply(sample), expected, rtol=2e-4, atol=2e-4)
    write_json(out.with_suffix(".json"), metadata | {"sha256": sha256(out), "fold_verified": True})
    return metadata


def kind_predictions(base, signal, beta, kind):
    if kind == "v2":
        return predictions(base, signal, beta)
    return {ep: p + beta*backend.z(signal[ep]) if ep.startswith("v1_") else p.copy()
            for ep, p in base.items()}


def choose_beta(data, base, signal, kind, betas=BETAS):
    betas = beta_grid(betas)
    values = {str(b): metric(data, kind_predictions(base, signal, b, kind), SELECTION[kind]) for b in betas}
    return max(betas, key=lambda b: (values[str(b)], -b)), values


def decision(raw, proj):
    # Decimal preserves the stated inclusive decimal boundary (e.g. .705-.700).
    use_proj = (Decimal(str(proj["v2_selection"]))-Decimal(str(raw["v2_selection"])) >= Decimal("0.005")
                and proj["v2_diag"] >= raw["v2_diag"])
    name, chosen = ("proj", proj) if use_proj else ("raw", raw)
    return dict(signal=name, beta_v2=chosen["beta_v2"],
                beta_v1=chosen["beta_v1"] if chosen["v1_diag"] > 0 else 0,
                numbers={"raw": dict(raw), "proj": dict(proj)}, caution=CAUTION)


def evaluate(sup, real, nn_scores, hsl_v2, hsl_v1, projection,
             projection_sha256, preregistration, preregistration_sha256, out, betas=BETAS):
    betas = beta_grid(betas)
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    verify_hash(projection, projection_sha256)
    verify_hash(preregistration, preregistration_sha256)
    prereg = Path(preregistration).read_bytes()
    json.loads(prereg)
    data = matched_eval.read_data(sup, real, nn_scores)
    recipe, base = matched_eval.original_recipe(data)
    projection_model = Projection(projection)
    signals = {"raw": {}, "proj": {}}
    hashes, invalid = {}, {"raw": {}, "proj": {}}
    for ep in EPISODES:
        path = Path(hsl_v2 if ep.startswith("v2_") else hsl_v1)/f"hsl_{ep}.npz"
        hashes[str(path)] = sha256(path)
        with np.load(path, allow_pickle=False) as z:
            align(z, data[ep])
            h = dict(z)
        for name in signals:
            arrays = dict(h)
            if name == "proj":
                for prefix in ("candidate", "query"):
                    arrays[prefix+"_residual"] = projection_model.apply(h[prefix+"_residual"])
            signals[name][ep], invalid[name][ep] = hsl_scores(arrays)
            if signals[name][ep].shape != base[ep].shape:
                raise ValueError("HSL score shape mismatch")
        verify_hash(path, hashes[str(path)])
    out.mkdir(parents=True, exist_ok=False)
    (out/"preregistration.json").write_bytes(prereg)
    write_json(out/"base_recipe.json", recipe)
    numbers = {}
    for name, signal in signals.items():
        pred = {ep: p.copy() for ep, p in base.items()}
        report, numbers[name] = {}, {}
        for kind in ("v2", "v1"):
            beta, values = choose_beta(data, base, signal, kind, betas)
            candidate = kind_predictions(base, signal, beta, kind)
            pred.update({ep: p for ep, p in candidate.items() if ep.startswith(kind+"_")})
            eps = DIAGNOSTIC[kind]
            def per_query(p):
                return np.concatenate([weighted5(ranks(p[e], data[e]["a"])) for e in eps])
            diagnostic = backend.paired_bootstrap(per_query(base), per_query(candidate),
                            np.concatenate([data[e]["group"] for e in eps]))
            selection = metric(data, candidate, SELECTION[kind])
            numbers[name].update({kind+"_selection": selection, kind+"_diag": diagnostic["delta"], "beta_"+kind: beta})
            report[kind] = dict(beta=beta, selection_by_beta=values, selection=selection,
                                base_selection=metric(data, base, SELECTION[kind]), diagnostic=diagnostic)
        matched_eval.paired_report(data, pred, data, base, out/f"{name}_paired.json")
        write_json(out/f"{name}_report.json", report | {"invalid": invalid[name], "caution": CAUTION, "beta_grid": betas})
    result = decision(numbers["raw"], numbers["proj"]) | {"beta_grid": betas}
    write_json(out/"decision.json", result)
    for path, digest in hashes.items():
        verify_hash(path, digest)
    verify_hash(projection, projection_sha256)
    verify_hash(preregistration, preregistration_sha256)
    write_json(out/"artifacts.json", dict(files={p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
               inputs_sha256=hashes | {str(projection): projection_sha256, str(preregistration): preregistration_sha256},
               program_sha256=sha256(__file__), self_exclusion="artifacts.json excluded to avoid circular self-hashing"))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("train")
    for name in ("train-dir", "train-manifest-sha256", "out"):
        p.add_argument("--"+name, required=True)
    for name, default in (("out-dim", 256), ("steps", 3000), ("players", 256), ("eval-every", 250), ("seed", 42)):
        p.add_argument("--"+name, type=int, default=default)
    for name, default in (("lr", 1e-3), ("weight-decay", 1e-4), ("temperature", .1), ("val-fraction", .05)):
        p.add_argument("--"+name, type=float, default=default)
    p.add_argument("--device", default="cuda")
    p = subs.add_parser("eval")
    p.add_argument("--betas", type=float, nargs="+", default=BETAS)
    for name in ("sup", "real", "nn-scores", "hsl-v2", "hsl-v1", "projection", "projection-sha256", "preregistration", "preregistration-sha256", "out"):
        p.add_argument("--"+name, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    return (train if command == "train" else evaluate)(**args)


if __name__ == "__main__":
    main()
