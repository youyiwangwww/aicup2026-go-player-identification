"""Score all dev sims with a saved checkpoint (for fusion). Usage: python -I dump_scores.py <support_dir> <src_ckpt> <new_run_name>"""
import json, os, pickle, shutil, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_seq as TS
sup, src, name = sys.argv[1:4]
out = os.path.join(sup, "runs", name); os.makedirs(out, exist_ok=False)
shutil.copy(src, os.path.join(out, "ckpt_best.pt"))
ck = torch.load(src, weights_only=False); cfg = ck["cfg"]
model = TS.Enc(cfg["L"], cfg["d"], cfg["layers"]).cuda(); model.load_state_dict(ck["model"]); model.eval()
sims = pickle.load(open(os.path.join(sup, "seq", f"sims_L{cfg['L']}.pkl"), "rb"))
if cfg.get("canon"):
    for S in sims.values():
        S["cand"] = {p: TS.canon_games(g) for p, g in S["cand"].items()}
        S["questions"] = [(q, TS.canon_games(g)) for q, g in S["questions"]]
r = TS.eval_eps(model, sims, os.path.join(sup, "sims"), sorted(sims), TS.sym_tables().cuda(), "cuda", 1 if cfg.get("canon") else 8, save_dir=out)
json.dump({"source_ckpt": src, "epoch": ck["epoch"], "eval": r}, open(os.path.join(out, "eval.json"), "w"), indent=1)
for e, v in r.items():
    print(e, v["wtop5"], v["byN"])
