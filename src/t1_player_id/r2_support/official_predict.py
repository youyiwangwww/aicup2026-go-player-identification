"""Official R1 test (V1 pub/priv + V2 pub2/priv2) -> submission_player.csv candidate (NO upload).

Pipeline per pool kind, frozen from <run>/fusion.json (chosen on dev sims only):
  fingerprint (K=8 + response tokens; V2 shares B/W tokens) z-score  (1-a) + neural cosine z-score * a, a by N;
  optional CSLS (if it won on the selection episodes for that kind).
Usage: python -I official_predict.py <repo_root> <support_dir> <run_name> [--fp-only]
Writes <support_dir>/official/<run_name or fp_only>/submission_player.csv, rankings.npz, manifest.json
"""
import csv, hashlib, json, os, sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion as U  # noqa: E402
import prep_seq as P  # noqa: E402
import train_seq as TS  # noqa: E402

csv.field_size_limit(10**9)
POOLS = {"pub": ("player_identification_test_public.csv", "player_identification_candidates_public.csv", "v1"),
         "priv": ("player_identification_test_private.csv", "player_identification_candidates_private.csv", "v1"),
         "pub2": ("player_identification_test2_public.csv", "player_identification_candidates2_public.csv", "v2"),
         "priv2": ("player_identification_test2_private.csv", "player_identification_candidates2_private.csv", "v2")}


def main():
    root, sup, run = sys.argv[1:4]
    fp_only = "--fp-only" in sys.argv
    fpv = next((x.split("=")[1] for x in sys.argv if x.startswith("--fp=")), "fp2")
    tdir = os.path.join(root, "data/raw/player_identification_v2_tests_20261108/tests")
    rd = os.path.join(sup, "runs", run)
    fus = json.load(open(os.path.join(rd, f"fusion_{fpv}.json"))) if not fp_only else None
    out = os.path.join(sup, "official", f"{fpv}_only" if fp_only else f"{run}_{fpv}")
    os.makedirs(out, exist_ok=False)
    if not fp_only:
        ck = torch.load(os.path.join(rd, "ckpt_best.pt"), weights_only=False)
        cfg = ck["cfg"]
        model = TS.Enc(cfg["L"], cfg["d"], cfg["layers"]).cuda()
        model.load_state_dict(ck["model"]); model.eval()
        T = TS.sym_tables().cuda()
    rows, man = [], {"run": None if fp_only else run, "fingerprint": fpv, "pools": {}}
    for pool, (qf, cf, kind) in POOLS.items():
        # ---- fingerprint matrix (same function as on the sims; files share the official column layout)
        tmp = os.path.join(out, f"_{pool}")
        os.makedirs(tmp)
        os.symlink(os.path.abspath(os.path.join(tdir, cf)), os.path.join(tmp, "candidates.csv"))
        os.symlink(os.path.abspath(os.path.join(tdir, qf)), os.path.join(tmp, "questions.csv"))
        pids, qids, FP = U.fp_matrix(tmp, U.fp_kw(fpv, kind))
        Ns = []
        with open(os.path.join(tdir, qf), newline="", encoding="utf-8") as f:
            qrows = list(csv.DictReader(f))
        assert [r["question_id"] for r in qrows] == qids
        Ns = np.array([int(r["num_games"]) for r in qrows])
        if fp_only:
            S, rule = U.z(FP), "fp_only"
        else:
            L = cfg["L"]
            cand = {}
            with open(os.path.join(tdir, cf), newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    t, c = P.encode(r["sgf_content"], L)
                    cand.setdefault(r["player_id"], []).append((t, c, 0 if r["color"] == "B" else 1, min(P.hd_of(r["sgf_content"]), 1)))
            assert sorted(cand) == pids
            flat, owner = [], []
            for i, p in enumerate(pids):
                flat += cand[p]; owner += [i] * len(cand[p])
            canon = bool(cfg.get("canon"))
            tta = 1 if canon else 8
            if canon:
                flat = TS.canon_games(flat)
            E = TS.embed(model, flat, T, "cuda", tta)
            C = Fn.normalize(torch.zeros(len(pids), E.shape[1], device="cuda").index_add_(0, torch.tensor(owner, device="cuda"), E), dim=-1)
            qflat, qown = [], []
            for i, r in enumerate(qrows):
                for k in range(1, int(r["num_games"]) + 1):
                    t, c = P.encode(r[f"sgf_{k}"], L)
                    qflat.append((t, c, 0 if r[f"color_{k}"] == "B" else 1, min(P.hd_of(r[f"sgf_{k}"]), 1))); qown.append(i)
            QE = TS.embed(model, TS.canon_games(qflat) if canon else qflat, T, "cuda", tta)
            Q = Fn.normalize(torch.zeros(len(qrows), E.shape[1], device="cuda").index_add_(0, torch.tensor(qown, device="cuda"), QE), dim=-1)
            NN = (Q @ C.T).cpu().numpy()
            f = fus[kind]
            variant = max(("plain", "csls"), key=lambda v: f[v]["fused"]["sel_mean"])
            alpha = {int(k): v for k, v in f[variant]["alpha_by_N"].items()}
            tf = U.csls if variant == "csls" else (lambda S: S)
            a = np.array([alpha[int(n)] for n in Ns])[:, None]
            S = (1 - a) * U.z(tf(FP)) + a * U.z(tf(NN))
            rule = {"variant": variant, "alpha_by_N": alpha}
        top = np.argsort(-S, 1, kind="stable")[:, :5]
        for qi, q in enumerate(qids):
            rows.append([q] + [pids[j] for j in top[qi]])
        man["pools"][pool] = {"questions": len(qids), "candidates": len(pids), "rule": rule,
                              "margin_top1_top2_median": float(np.median(np.sort(S, 1)[:, -1] - np.sort(S, 1)[:, -2]))}
        for x in os.listdir(tmp):
            os.unlink(os.path.join(tmp, x))
        os.rmdir(tmp)
        print(pool, man["pools"][pool], flush=True)
    # ---- validation (official rules) -> write
    assert len(rows) == 1600 and len({r[0] for r in rows}) == 1600
    for r in rows:
        pre = r[0].split("_q_")[0]
        assert len(set(r[1:])) == 5 and all(x.startswith(pre + "_p_") for x in r[1:]), r
    path = os.path.join(out, "submission_player.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        w.writerows(rows)
    man["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    man["checks"] = "1600 unique question ids; 5 distinct ids per row; prefixes match; all ids are pool members"
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print("wrote", path, man["sha256"])


if __name__ == "__main__":
    main()
