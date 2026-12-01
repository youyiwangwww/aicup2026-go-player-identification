# 原始檔：exp/t1/r1_methods_20261124/lane16/scripts/arc_grid.py。只改路徑參數。
"""Per-pool MLP+ArcFace head with configurable training parameters. Saves arcg_<TAG>_<pool>.npz."""
import argparse
from pathlib import Path
import numpy as np, time
import torch, torch.nn as nn, torch.nn.functional as F
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--emb-dir', required=True, type=Path, help='Directory containing A_off, C_off, etc.')
parser.add_argument('--fp2-dir', type=Path, help='SVD directory (defaults to --out)')
parser.add_argument('--seeds', required=True, help='Comma-separated random seeds')
parser.add_argument('--tag', required=True, help='Output filename tag')
parser.add_argument('--hid', type=int, default=1024)
parser.add_argument('--drop', type=float, default=0.3)
parser.add_argument('--marg', type=float, default=0.2)
parser.add_argument('--ep', type=int, default=40, help='Training epochs')
parser.add_argument('--fp2', type=float, default=0)
parser.add_argument('--outd', type=int, default=256)
parser.add_argument('--wd', type=float, default=1e-3)
parser.add_argument('--device', default='cuda')
parser.add_argument('--out', required=True, type=Path, help='Output directory')
parser.add_argument('pools', nargs='+', help='Pool names (e.g. pub2 priv2)')
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
FP2_DIR = args.fp2_dir or OUT
SEEDS = [int(s) for s in args.seeds.split(',')]
MODELS = ('A', 'C', 'C2', 'C3', 'C4', 'C5')
TAG, HID, DROP = args.tag, args.hid, args.drop
MARG, EP, FP2 = args.marg, args.ep, args.fp2
OUTD, WD = args.outd, args.wd
dev = torch.device(args.device)


def l2(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def means(X, own, valid, n):
    s = np.zeros((n, X.shape[1])); np.add.at(s, own[valid], X[valid]); c = np.bincount(own[valid], minlength=n)
    return s / np.maximum(c[:, None], 1)


def load(m, ep, kind):
    return dict(np.load(args.emb_dir / f'{m}_{kind}/hsl_{ep}.npz'))


def zf(s): return (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), 1e-12)


for ep in args.pools:
    kind = 'dev' if ep.startswith('v2_e') else 'off'
    hs = {m: load(m, ep, kind) for m in MODELS}; h = hs['C']
    oc, oq = h['candidate_owner'], h['query_owner']
    vc = np.all([hs[m]['candidate_valid'] for m in hs], 0); vq = np.all([hs[m]['query_valid'] for m in hs], 0)
    n = len(h['pids']); nq = len(h['qids']); has = np.bincount(oq[vq], minlength=nq) > 0
    bc = [l2(hs[m]['candidate_residual'].astype(np.float64)) for m in MODELS]
    bq = [l2(hs[m]['query_residual'].astype(np.float64)) for m in MODELS]
    if FP2 > 0:
        fp = dict(np.load(f'{FP2_DIR}/fp2svd_{ep}.npz'))
        assert (fp['qids'] == h['qids']).all() and (fp['pids'] == h['pids']).all()
        bc.append(FP2 * l2(fp['candidate'].astype(np.float64))); bq.append(FP2 * l2(fp['query'].astype(np.float64)))
    nb = len(bc); D = 256 * nb
    Xc = np.concatenate(bc, 1) / np.sqrt(nb); Xq = np.concatenate(bq, 1) / np.sqrt(nb)
    scale = np.array([1.0] * 6 + ([FP2] if FP2 > 0 else []))

    def blocknorm(X):
        return np.concatenate([scale[i] * l2(X[:, i * 256:(i + 1) * 256]) for i in range(nb)], 1) / np.sqrt(nb)
    games = [np.flatnonzero(vc & (oc == i)) for i in range(n)]
    acc_p = 0; acc_w = 0; t = time.time()
    for seed in SEEDS:
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        xs, ys = [], []
        for i, g in enumerate(games):
            for s in (2, 3, 5):
                if len(g) < s: continue
                for _ in range(8): xs.append(Xc[rng.choice(g, s, replace=False)].mean(0)); ys.append(i)
        Xa = blocknorm(np.array(xs)); ya = np.array(ys)
        Xt = torch.tensor(np.concatenate([Xc[vc], Xa]), dtype=torch.float32, device=dev)
        yt = torch.tensor(np.concatenate([oc[vc], ya]), device=dev)
        net = nn.Sequential(nn.Linear(D, HID), nn.BatchNorm1d(HID), nn.ReLU(), nn.Dropout(DROP), nn.Linear(HID, OUTD)).to(dev)
        W = nn.Parameter(torch.randn(n, OUTD, device=dev) * 0.01)
        opt = torch.optim.AdamW(list(net.parameters()) + [W], lr=1e-3, weight_decay=WD)
        s_ = 30.; sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP)
        for e in range(EP):
            net.train(); perm = torch.randperm(len(Xt), device=dev)
            for b in range(0, len(Xt), 256):
                idx = perm[b:b + 256]; z = F.normalize(net(Xt[idx]), dim=1); cosv = z @ F.normalize(W, dim=1).T
                onehot = F.one_hot(yt[idx], n).bool(); theta = torch.acos(cosv.clamp(-1 + 1e-6, 1 - 1e-6))
                logits = s_ * torch.where(onehot, torch.cos(theta + MARG), cosv); loss = F.cross_entropy(logits, yt[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            Zc = F.normalize(net(torch.tensor(Xc, dtype=torch.float32, device=dev)), dim=1).cpu().numpy().astype(np.float64)
            Zq = F.normalize(net(torch.tensor(Xq, dtype=torch.float32, device=dev)), dim=1).cpu().numpy().astype(np.float64)
            Wn = F.normalize(W, dim=1).detach().cpu().numpy().astype(np.float64)
        P = l2(means(Zc, oc, vc, n)); Q = l2(means(Zq, oq, vq, nq))
        acc_p = acc_p + zf(Q @ P.T); acc_w = acc_w + zf(Q @ Wn.T)
    acc_p[~has] = 0; acc_w[~has] = 0
    np.savez(f'{OUT}/arcg_{TAG}_{ep}.npz', qids=h['qids'], pids=h['pids'],
             arc_proto=(acc_p / len(SEEDS)).astype(np.float32), arc_W=(acc_w / len(SEEDS)).astype(np.float32))
    print(TAG, ep, 'done', round(time.time() - t), 's loss', round(float(loss.detach()), 3), flush=True)
