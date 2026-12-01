#!/usr/bin/env bash
# Rebuild the R1 E2 pipeline from the official training set on a container that cannot read aicup-r1-data,
# then evaluate E8 = E2 + more C seeds + region signal Z (preregistration: rebuild_prereg_20261120.json).
#
# Required env:
#   REPO       checkout of branch r1/hsl-seq-20261117 (must contain data/splits/r1/assignments.csv, SHA 99410546...)
#   OUT        new work directory on shared storage (both containers must see the same OUT)
#   TRAINING   official training_v1.1 directory (train_*.csv)
#   TESTS      directory with the 8 R1 v2 test CSVs (player_identification_test*_*.csv, candidates*_*.csv)
#   KATAGO_PY  KataGo-1.18.2/python directory
#   HSL_CKPT   HumanSL checkpoint (b18c384nbt-humanv0; migrated copy if torch >= 2.6)   HSL_SHA its SHA-256
# Optional env:
#   STAGES       default "s0 s1 s2dev s2train s2merge s3 s4"; stages: s0 s1 s2dev s2train s2merge s3 s4
#   SHARD_INDEX / SHARD_COUNT  for s2train (default 0 / 1)
#   MODELS       models trained in s3 (default "P A C C2 C3 B"; B optional)
#   WORKERS      HumanSL extraction workers (default 14)    PY python (default python3)
#   WAIT_HOURS   max wait for files produced by the other container (default 12)
# Two containers (same OUT):
#   container 1: STAGES="s0 s1 s2dev s2train" SHARD_INDEX=0 SHARD_COUNT=2, then STAGES="s2merge s3" MODELS="P A B", then STAGES="s4"
#   container 2: STAGES="s2train" SHARD_INDEX=1 SHARD_COUNT=2, then STAGES="s3" MODELS="C C2 C3"
# Every step skips when its output already exists, so a crashed stage can simply be rerun. Never uploads, never commits.
# Exceptions: if S2a training (s1) crashed before writing best.json, delete OUT/sup/runs/S2a_rebuild first (about 15 min
# on H200); a crashed s3 model leaves no .pt, so rerunning s3 retrains only that model.
# Laptop checks 2026-11-20: fp2 cache builder reproduces the H200 cache (max |diff| 7e-16); s1 commands run end to end
# with 2 epochs on an RTX 5060 (train_seq -> best.json -> dump_scores -> fusion refit). Extraction and model training
# commands are the ones R1 ran on H200 on 2026-11-16/17 and were not rerun on the laptop.
set -euo pipefail
umask 002
: "${REPO:?}" "${OUT:?}" "${TRAINING:?}" "${TESTS:?}" "${KATAGO_PY:?}" "${HSL_CKPT:?}" "${HSL_SHA:?}"
STAGES=${STAGES:-"s0 s1 s2dev s2train s2merge s3 s4"}
SHARD_INDEX=${SHARD_INDEX:-0}; SHARD_COUNT=${SHARD_COUNT:-1}
MODELS=${MODELS:-"P A C C2 C3 B"}; WORKERS=${WORKERS:-14}; PY=${PY:-python3}; WAIT_HOURS=${WAIT_HOURS:-12}
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8
M=src.t1_player_id.r1_research
SUP=$OUT/sup; REAL=$OUT/real; NN=$OUT/S2a_scores; FU=$OUT/S2a_fusion.json
H=$OUT/hsl; DEV=$H/v2dev_moves; OFF=$H/v2official_moves; TRAIN=$H/train_moves
MD=$OUT/models; EMB=$OUT/emb; SIG=$OUT/sig; EV=$OUT/eval
PRE=$REPO/src/t1_player_id/r1_research/h200/rebuild_prereg_20261120.json
W7="0 0.5 1 1.5 2 3 4"
mkdir -p "$OUT/logs" "$H" "$MD" "$EMB" "$SIG" "$EV"
stage() { echo "=== $(date -u +%FT%TZ) $*"; }
sha() { sha256sum "$1" | cut -d' ' -f1; }
skip() { [ -e "$1" ] && { echo "skip (exists): $1"; return 0; }; return 1; }
has() { case " $STAGES " in *" $1 "*) return 0;; esac; return 1; }
want() { case " $MODELS " in *" $1 "*) return 0;; esac; return 1; }
wait_for() {  # wait_for <file> : produced by another container
  local t=0; until [ -e "$1" ]; do
    [ $t -ge $((WAIT_HOURS*60)) ] && { echo "timeout waiting for $1"; exit 4; }
    [ $((t % 30)) -eq 0 ] && echo "waiting for $1"; sleep 60; t=$((t+1)); done; }
EXT=(--katago-python "$KATAGO_PY" --checkpoint "$HSL_CKPT" --checkpoint-sha256 "$HSL_SHA"
     --points 0 --max-ply 1000 --store-moves --workers "$WORKERS")

stage "start STAGES=[$STAGES] MODELS=[$MODELS] shard $SHARD_INDEX/$SHARD_COUNT host $(hostname)"
git -C "$REPO" log -1 --format='code %H %s' 2>/dev/null || true
[ "$(sha "$REPO/data/splits/r1/assignments.csv")" = 9941054634840e77a49d5baa366c44d5f2f09b9e1e17104cda2946437d851883 ] \
  || { echo "R1 split mismatch: rebuild data/splits/r1 with docs/validation_protocol.md §3"; exit 3; }
[ "$(sha "$HSL_CKPT")" = "$HSL_SHA" ] || { echo "HSL_SHA mismatch"; exit 3; }
PRE_SHA=$(sha "$PRE"); echo "preregistration sha256 $PRE_SHA"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "no nvidia-smi"

if has s0; then
  stage "s0 inputs"
  skip "$SUP/seq/train_L96.npz" || "$PY" -u -m $M.prepare_train --root "$REPO" --training "$TRAINING" --out "$SUP/seq/train_L96.npz"
  skip "$SUP/sims" || "$PY" -u -m $M.prepare_development --root "$REPO" --training "$TRAINING" --sup "$SUP"
  "$PY" - "$SUP/seq/sims_L96.pkl.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ok = all(r["match"] for e in d["handover_comparison"].values() for r in e.values())
print("sims handover hashes", "MATCH" if ok else "MISMATCH"); sys.exit(0 if ok else 3)
PY
  skip "$REAL/fingerprint_scores/manifest.json" || "$PY" - "$SUP" "$REAL" <<'PY'
import json, sys, time
from pathlib import Path
import numpy as np
from src.t1_player_id.r1_research.contracts import EPISODES, sha256
from src.t1_player_id.r1_research.fingerprint import matrix
sup, root = Path(sys.argv[1]), Path(sys.argv[2])/"fingerprint_scores"
root.mkdir(parents=True, exist_ok=False); manifest = {}
for ep in EPISODES:
    d = sup/"sims"/ep; t = time.perf_counter()
    pids, qids, scores = matrix(d, ep[:2], False)
    path = root/f"scores_{ep}.npz"
    with path.open("xb") as f:
        np.savez(f, pids=np.asarray(pids), qids=np.asarray(qids), scores=scores)
    manifest[ep] = dict(sha256=sha256(path), questions_sha256=sha256(d/"questions.csv"),
                        candidates_sha256=sha256(d/"candidates.csv"), seconds=time.perf_counter()-t)
(root/"manifest.json").write_text(json.dumps(manifest, indent=2))
print("fp2 cache", {k: v["sha256"][:8] for k, v in manifest.items()})
PY
fi

if has s1; then
  stage "s1 S2a"
  RUN=$SUP/runs/S2a_rebuild
  skip "$RUN/best.json" || "$PY" -u -m $M.train_seq "$SUP" --name S2a_rebuild --L 96 --layers 6 --d 256 --epochs 24 --batch 512 \
      --lr 5e-4 --margin 0.2 --balance 0.5 --eval-every 2 --seed 42 --pooling all --canon --immutable-checkpoints
  CK=$RUN/$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['file'])" "$RUN/best.json")
  echo "S2a best checkpoint $CK sha256 $(sha "$CK")"
  skip "$NN/scores_manifest.json" || "$PY" -u -m $M.dump_scores --sup "$SUP" --checkpoint "$CK" --out "$NN"
  skip "$FU" || "$PY" - "$SUP" "$REAL" "$NN" "$FU" <<'PY'
import json, sys
from src.t1_player_id.r1_research import matched_eval
sup, real, nn, out = sys.argv[1:]
recipe, _ = matched_eval.original_recipe(matched_eval.read_data(sup, real, nn))
open(out, "x").write(json.dumps(recipe, indent=2))
print("S2a fused V2 selection", {k: v["fused"]["sel_mean"] for k, v in recipe["v2"].items()},
      "V1", {k: v["fused"]["sel_mean"] for k, v in recipe["v1"].items()})
PY
fi

if has s2dev; then
  stage "s2dev HumanSL per-move features: V2 dev and official V2"
  wait_for "$NN/scores_manifest.json"
  skip "$DEV/manifest.json" || "$PY" -u -m $M.humansl_extract_modes dev "${EXT[@]}" --sup "$SUP" --align-scores "$NN" \
      --episodes v2_e0 v2_e1 v2_e2 v2_e3 v2_e4 --out "$DEV"
  skip "$OFF/manifest.json" || "$PY" -u -m $M.humansl_extract_modes official "${EXT[@]}" --test-dir "$TESTS" --pools pub2 priv2 --out "$OFF"
fi

if has s2train; then
  stage "s2train shard $SHARD_INDEX/$SHARD_COUNT (resumable)"
  "$PY" -u -m $M.humansl_extract_modes train "${EXT[@]}" --root "$REPO" --training "$TRAINING" --shard-size 20000 \
      --expect-games 530230 --expect-players 6461 --shard-index "$SHARD_INDEX" --shard-count "$SHARD_COUNT" --out "$TRAIN"
  touch "$OUT/logs/s2train_done_${SHARD_INDEX}of${SHARD_COUNT}"
fi

if has s2merge; then
  stage "s2merge"
  for i in $(seq 0 $((SHARD_COUNT-1))); do wait_for "$OUT/logs/s2train_done_${i}of${SHARD_COUNT}"; done
  skip "$TRAIN/manifest.json" || "$PY" -u -m $M.humansl_extract_modes train-merge --out "$TRAIN" --checkpoint-sha256 "$HSL_SHA"
fi

if has s3; then
  stage "s3 models [$MODELS]"
  wait_for "$TRAIN/manifest.json"; MSHA=$(sha "$TRAIN/manifest.json")
  SEQ=(--out-dim 256 --max-moves 160 --steps 20000 --players 128 --refs 5 --lr 3e-4 --weight-decay 0.05 --warmup 500
       --temperature 0.1 --val-fraction 0.05 --eval-every 500 --device cuda --bf16)
  REG=(--dropout 0.1 --move-drop 0.2 --crop-prob 0.5 --ema 0.999)
  for m in $MODELS; do
    skip "$MD/$m.pt" && continue
    stage "train $m"
    case $m in
      P)  "$PY" -u -m $M.hsl_projection train --train-dir "$TRAIN" --train-manifest-sha256 "$MSHA" --out "$MD/P.pt" \
            --out-dim 256 --steps 3000 --players 256 --lr 1e-3 --weight-decay 1e-4 --temperature 0.1 --val-fraction 0.05 \
            --eval-every 250 --seed 42 --device cuda ;;
      A)  "$PY" -u -m $M.hsl_seqmodel train --train-dir "$TRAIN" --train-manifest-sha256 "$MSHA" --out "$MD/A.pt" \
            --d-model 256 --layers 4 --heads 8 --seed 42 "${SEQ[@]}" ;;
      B)  "$PY" -u -m $M.hsl_seqmodel train --train-dir "$TRAIN" --train-manifest-sha256 "$MSHA" --out "$MD/B.pt" \
            --d-model 384 --layers 6 --heads 8 --seed 42 "${SEQ[@]}" ;;
      C)  "$PY" -u -m $M.hsl_seqmodel train --train-dir "$TRAIN" --train-manifest-sha256 "$MSHA" --out "$MD/C.pt" \
            --d-model 256 --layers 4 --heads 8 --seed 43 "${SEQ[@]}" "${REG[@]}" ;;
      C2) "$PY" -u -m $M.hsl_seqmodel train --train-dir "$TRAIN" --train-manifest-sha256 "$MSHA" --out "$MD/C2.pt" \
            --d-model 256 --layers 4 --heads 8 --seed 44 "${SEQ[@]}" "${REG[@]}" ;;
      C3) "$PY" -u -m $M.hsl_seqmodel train --train-dir "$TRAIN" --train-manifest-sha256 "$MSHA" --out "$MD/C3.pt" \
            --d-model 256 --layers 4 --heads 8 --seed 45 "${SEQ[@]}" "${REG[@]}" ;;
      *) echo "unknown model $m"; exit 2 ;;
    esac
    "$PY" -c "import json,sys;d=json.load(open(sys.argv[1]));print('MODEL',sys.argv[2],'best_step',d['best_step'],'val',d['val_metrics'].get('wtop5'),'initial',d['initial_val_metrics'].get('wtop5'))" "$MD/$m.json" "$m"
  done
fi

if has s4; then
  stage "s4 embed, signals, evaluation, candidate"
  for f in "$NN/scores_manifest.json" "$FU" "$DEV/manifest.json" "$OFF/manifest.json" "$MD/P.pt" "$MD/A.pt" "$MD/C.pt" "$MD/C2.pt" "$MD/C3.pt"; do wait_for "$f"; done
  ENC="A C C2 C3"; [ -e "$MD/B.pt" ] && ENC="A B C C2 C3"
  for m in $ENC; do
    skip "$EMB/${m}_dev" || "$PY" -u -m $M.hsl_seqmodel embed --model "$MD/$m.pt" --model-sha256 "$(sha "$MD/$m.pt")" --hsl-in "$DEV" --out "$EMB/${m}_dev" --device cuda > /dev/null
    skip "$EMB/${m}_off" || "$PY" -u -m $M.hsl_seqmodel embed --model "$MD/$m.pt" --model-sha256 "$(sha "$MD/$m.pt")" --hsl-in "$OFF" --out "$EMB/${m}_off" --device cuda > /dev/null
  done
  for part in dev off; do
    skip "$SIG/Cmix_$part" || "$PY" -u -m $M.hsl_scoremix build --signal "$EMB/C_$part" --signal "$EMB/C2_$part" --signal "$EMB/C3_$part" --out "$SIG/Cmix_$part" > /dev/null
  done
  skip "$SIG/Z_dev" || "$PY" -u -m $M.region_signal build --mode dev --sims "$SUP/sims" --episodes v2_e0 v2_e1 v2_e2 v2_e3 v2_e4 --out "$SIG/Z_dev" > /dev/null
  skip "$SIG/Z_off" || "$PY" -u -m $M.region_signal build --mode official --test-dir "$TESTS" --pools pub2 priv2 --out "$SIG/Z_off" > /dev/null
  PSHA=$(sha "$MD/P.pt")
  EARGS=(--sup "$SUP" --real "$REAL" --nn-scores "$NN" --preregistration "$PRE" --preregistration-sha256 "$PRE_SHA" --weights $W7)
  show() { "$PY" - "$1" "$2" <<'PY'
import json, sys
label, d = sys.argv[1:]
dec = json.load(open(d + "/decision.json")); rep = json.load(open(d + "/ensemble_report.json"))
print(label, json.dumps({k: dec[k] for k in ("adopt", "weights", "selection", "selection_base", "diag_e3e4_delta")}))
print(label, "singles", json.dumps({k: (v["weight"], round(v["selection"], 5)) for k, v in rep["single_best"].items()}))
PY
  }
  BSIG=(); [ -e "$EMB/B_dev" ] && BSIG=(--signal "B=$EMB/B_dev")
  CENC=(--signal "C=$EMB/C_dev");
  skip "$EV/E2r" || CUDA_VISIBLE_DEVICES= "$PY" -u -m $M.hsl_ensemble eval "${EARGS[@]}" --out "$EV/E2r" \
      --signal "A=$EMB/A_dev" "${BSIG[@]}" "${CENC[@]}" --signal "P=$DEV" --projection "P=$MD/P.pt=$PSHA" \
      --reference A --min-selection 9 --min-diag 9 --save-pred "$EV/E2r_pred" > /dev/null
  show E2r "$EV/E2r"
  skip "$EV/E8" || CUDA_VISIBLE_DEVICES= "$PY" -u -m $M.hsl_ensemble eval "${EARGS[@]}" --out "$EV/E8" \
      --signal "A=$EMB/A_dev" "${BSIG[@]}" --signal "P=$DEV" --projection "P=$MD/P.pt=$PSHA" \
      --score-signal "Cmix=$SIG/Cmix_dev" --score-signal "Z=$SIG/Z_dev" \
      --reference A --min-selection 0.77201 --min-diag 0.35157 --save-pred "$EV/E8_pred" > /dev/null
  show E8 "$EV/E8"
  skip "$EV/assign_E8.json" || CUDA_VISIBLE_DEVICES= "$PY" -u -m $M.pool_assign eval --pred "$EV/E8_pred" --out "$EV/assign_E8.json" > /dev/null
  "$PY" -c "import json,sys;r=json.load(open(sys.argv[1]));print('ASSIGN',json.dumps(r['setting']),'e3e4',json.dumps(r['comparisons']['diagnostic_e3e4'])[:300],'boot_delta',r['bootstrap']['delta'])" "$EV/assign_E8.json"
  # Official V2 candidate from the E8 weights (written even when not eligible, flagged; R1 decides with the rule above).
  CK=$SUP/runs/S2a_rebuild/$("$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['file'])" "$SUP/runs/S2a_rebuild/best.json")
  skip "$OUT/spec_E8.json" || "$PY" - "$EV/E8/decision.json" "$OUT/spec_E8.json" "$EMB" "$OFF" "$MD/P.pt" "$PSHA" "$SIG" <<'PY'
import hashlib, json, sys
from pathlib import Path
dec, out, emb, off, proj, psha, sig = sys.argv[1:]
w = json.load(open(dec))["weights"]
msha = lambda d: hashlib.sha256((Path(d)/"manifest.json").read_bytes()).hexdigest()
dirs = dict(A=f"{emb}/A_off", B=f"{emb}/B_off", P=off, Cmix=f"{sig}/Cmix_off", Z=f"{sig}/Z_off")
entries = []
for name, weight in w.items():
    e = dict(name=name, dir=dirs[name], manifest_sha256=msha(dirs[name]), projection=None, projection_sha256=None, weight=float(weight))
    if name in ("Cmix", "Z"):
        e["type"] = "score"
    if name == "P":
        e.update(projection=proj, projection_sha256=psha)
    entries.append(e)
open(out, "x").write(json.dumps(dict(v1=[], v2=entries), indent=2))
print("spec_E8", {e["name"]: e["weight"] for e in entries})
PY
  skip "$OUT/candidate_E8" || "$PY" -u -m $M.hsl_ensemble predict --test-dir "$TESTS" --checkpoint "$CK" --checkpoint-sha256 "$(sha "$CK")" \
      --fusion "$FU" --fusion-sha256 "$(sha "$FU")" --out "$OUT/candidate_E8" --spec "$OUT/spec_E8.json" --spec-sha256 "$(sha "$OUT/spec_E8.json")" \
      --device cuda > /dev/null
  echo "candidate_E8 submission sha256 $(sha "$OUT/candidate_E8/submission_player.csv") (V1 rows are NOT the uploaded ones; R1 merges V1 from 29dfb7d0)"
  stage "RESULT: send back OUT/eval (*.json, E8/, E2r/), OUT/candidate_E8/, OUT/models/*.json, OUT/S2a_fusion.json, OUT/logs/"
fi
stage done
