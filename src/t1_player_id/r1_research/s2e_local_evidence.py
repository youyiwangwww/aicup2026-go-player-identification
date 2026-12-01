"""Local S2e initialization/legacy-output evidence, never long training."""
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
from . import train_seq as TS
from .contracts import EPISODES, sha256, write_json, code_identity
from .s2e_h200 import initialization, tensor_hash, inspect_inputs, assets


def main():
    repo=Path(__file__).resolve().parents[3]
    archived=repo/"exp/t1/r1_s2e_20261114/reference_source/train_seq.py"
    expected="2ae5fea1fc4940b165d2eb21a54cddd63da6b9cead91f766bcfd896f42ae8879"
    if sha256(archived)!=expected: raise ValueError("wrong archived baseline source")
    spec=importlib.util.spec_from_file_location("s2e_original_source",archived)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    torch.manual_seed(42);enc=old.Enc(96,256,6);head=old.Arc(6461,256)
    original=tensor_hash(enc,head)
    del head,enc
    if original!=initialization("all") or original!=initialization("target"):
        raise ValueError("initialization mismatch")
    sup=repo/"exp/t1/r1_research";real=repo/"exp/t1/r1_real_20261114"
    reference={"initial_encoder_arcface_sha256":original,"seed":42,"torch":torch.__version__,
               "baseline_source_sha256":expected,"scope":"reconstructed seed initialization, not an original saved epoch0 checkpoint",
               "fp2_manifest_sha256":sha256(real/"fingerprint_scores/manifest.json"),
               "split_audit_sha256":sha256(real/"real_split_audit.json"),
               "sim_inputs":{ep:{n:sha256(sup/"sims"/ep/n) for n in ("candidates.csv","questions.csv","answer_key.jsonl","candidate_sources.jsonl","manifest.json")} for ep in EPISODES}}
    write_json(repo/"docs/r1_research_20261114/s2e_reference_manifest.json",reference)
    inspected=inspect_inputs(*assets(repo))
    cp=Path(inspected["baseline_checkpoint"]);ck=torch.load(cp,map_location="cpu",weights_only=False)
    # Read only sixteen R1 train games: no answers and no optimizer update.
    with np.load(sup/"seq/train_L96.npz") as z:
        col=z["col"][:16];tc=z["tcol"][:16];hd=z["hd"][:16]
        tok=TS.canon_np(z["tok"][:16],col,tc)
    x=[torch.tensor(a,dtype=torch.long) for a in (tok,col,tc,hd)]
    a=old.Enc(96,256,6).eval();b=TS.encoder_from_cfg(ck["cfg"]).eval()
    a.load_state_dict(ck["model"]);b.load_state_dict(ck["model"])
    parity={}
    with torch.no_grad():
        for dev in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
            a.to(dev);b.to(dev);xx=[v.to(dev) for v in x]
            with torch.autocast(dev,dtype=torch.bfloat16,enabled=dev=="cuda"):
                ya=a(*xx);yb=b(*xx)
            if not torch.equal(ya,yb): raise ValueError("legacy output changed")
            parity[dev]={"exact_equal":True,"max_abs_diff":float((ya-yb).abs().max()),"embedding_sha256":__import__("hashlib").sha256(ya.cpu().numpy().tobytes()).hexdigest()}
    result={"code":code_identity(),"initialization":reference,"inputs":inspected,
            "legacy_checkpoint_output_parity_16_train_games":parity,
            "gpu":torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "bf16":torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
            "h200_root_exists":Path("/mnt/aicup/r1-player-id").is_dir(),
            "h200_repository_exists":Path("/mnt/aicup/r1-player-id/aicup-go-2026-r1").is_dir(),
            "s2e_training":"NOT RUN","s2e_benchmark":"NOT RUN","s2e_metrics":"NOT RUN"}
    write_json(repo/"docs/r1_research_20261114/s2e_local_evidence.json",result)
    print(json.dumps({"status":"PASS","initialization_sha256":original,"parity":parity,
                      "gpu":result["gpu"],"h200_root_exists":result["h200_root_exists"]}))


if __name__=="__main__":main()
