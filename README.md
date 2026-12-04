# AI CUP 2026 R1 圍棋棋譜玩家辨識

本專案重現 AI CUP 2026 R1 圍棋棋譜玩家辨識最終提交 stack2。Public **0.8660227（第 24／136 名）**，Private **0.8788053（第 24 名）**。最終上傳 CSV 的 SHA-256 為 `665c93285636cb7f9d3322bc3b9e23fb46b28652c99d4364a8906137f69b2502`。

## 方法與目錄

E2 結合 S2a 序列編碼器、fp2 開局指紋、KataGo HumanSL 逐手特徵及其序列模型與投影頭。stack2 對 V2 的 `pub2`、`priv2` 各自融合 E2 與三個池內分類分數，再用 inverted softmax（方法一）修正熱門候選。V1 的 `pub`、`priv` 共 800 列沿用 E2 提交。

```text
S = Z(E2.S) + 1.0*Z(cat6.lr20) + 0.5*Z(joint.joint_w1.0) + 0.75*Z(arcg_fp2mix.arc_W)
new = transform(Z(S), t=0.25, w=0.5)
top5(new, pids)
```

`Z` 逐題沿候選軸標準化。方法一對每位候選扣除 `w * t * logsumexp(Z(S)[:, candidate] / t)`，再以穩定排序取前五名。`arcg_fp2mix.arc_W` 是兩個 ArcFace `arc_W` 矩陣各以 float64 逐列標準化後相加，最後轉成 float32。

| 路徑 | 內容 |
|---|---|
| `src/t1_player_id/r1_research/` | 資料準備、S2a、HumanSL、HSL 編碼器及集成，含 H200 重建腳本與預註冊設定 |
| `src/t1_player_id/r2_support/` | R1 的 11／13～14 交接程式，包括 fp2 變體與融合支援 |
| `tools/dataset_audit.py`、`tools/score_local.py`、`src/common/` | 團隊兩題共用的玩家切分工具，只收錄切分需要的模組 |
| `pipeline/final_stage/` | 池內分類器、分數混合與 CSV 重現 |
| `experiments/lane16/scripts/`、`experiments/lane1/` | 11／24 池內分類器與熱門候選修正的歷史研究 |
| `requirements/`、`docs/report_mapping.md` | 套件版本與報告章節對照 |

## 環境安裝

在 WSL2 Ubuntu 使用 Python 3.12。R1 筆電環境記錄為 Ubuntu 26.04.1 LTS、Python 3.12.15、RTX 5060 Laptop、PyTorch 2.7.1+cu128。CUDA 12.8 鎖檔保留該環境版本。最終階段另列 Windows CPU 驗收用的 NumPy、SciPy、scikit-learn 版本。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements/wsl_cu128.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements/final_stage.txt
pip check
```

第二條安裝指令會採用最終階段的 NumPy 版本。原 WSL 鎖檔只用於 WSL 安裝，Windows CPU 的整體驗收環境見 `requirements/windows_cpu_winvenv.txt`。L1 只需 NumPy。

學校 AI-Stack 選公用映像 `pytorch-26.03`，將資料與產物放入容器可讀的工作區，使用映像內的 CUDA PyTorch 與 `PY=python3` 執行下方 H200 腳本。雙容器分片共用同一個 `OUT`。紀錄環境為 Ubuntu 24.04.4、Python 3.12.3、NVIDIA H200、PyTorch 2.11.0a0+a6c236b9fd.nv26.03、CUDA build 13.2、cuDNN 9.20。若需在 H200 跑最終階段，可用上述 `final_stage.txt` 安裝數值套件。 此映像沒有 sgfmill，執行前先安裝：`pip install sgfmill==1.1.1`。

### KataGo HumanSL

下載 [KataGo v1.18.2 標籤原始碼](https://github.com/lightvector/KataGo/archive/refs/tags/v1.18.2.tar.gz)，存為 `KataGo-v1.18.2.tar.gz`。另下載 [HumanSL 原始權重](https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt)。以下假定下載檔放在 repo 根目錄的 `artifacts/katago/`。以凍結權重抽特徵，無搜尋。

```bash
cd artifacts/katago
printf '%s  %s\n' fefd554bfaf0daa00d97ac3a767c7aef8d303545b135b0fbf8bd6837772f8bf9 KataGo-v1.18.2.tar.gz \
  84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27 b18c384nbt-humanv0.ckpt | sha256sum -c -
tar -xzf KataGo-v1.18.2.tar.gz
export KATAGO_PY="$(pwd)/KataGo-1.18.2/python"
export HSL_CKPT="$(pwd)/b18c384nbt-humanv0.ckpt"
```

torch ≥ 2.6 時，先驗證原檔，再轉換副本。KataGo 遷移程式會另存 `.backup`。

```bash
cp "$HSL_CKPT" b18c384nbt-humanv0.migrated.ckpt
export HSL_CKPT="$(pwd)/b18c384nbt-humanv0.migrated.ckpt"
python "$KATAGO_PY/migrate_defaultdict_to_dict.py" -checkpoint "$HSL_CKPT"
```

使用支援原檔的 torch 版本可跳過轉換。選定檔案後，取其雜湊並回到 repo 根目錄。

```bash
export HSL_SHA="$(sha256sum "$HSL_CKPT" | cut -d' ' -f1)"
cd ../..
```

## 資料來源與放置位置

本 repo 只提供程式碼、設定與說明。資料、權重、嵌入、分數、預測、模擬開發題與標籤均須另行備妥或產生。

| 官方資料 | 解壓後目錄 | 下載檔 SHA-256 與來源 |
|---|---|---|
| `aicup2026_go_training.tar.xz`（v1.0） | `data/training_v1.0/`（`train_*.csv`） | `959ebc602b9638d665cb063a6269e0d5aef73956b77913e725763eb335ced94b` [官方 v1.0](https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.0) |
| `aicup2026_go_training_v1.1.tar.xz`（補 HD） | `data/training_v1.1/`（`train_*.csv`） | `e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e` [官方 v1.1](https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.1) |
| `aicup2026_player_identification_v2_tests_20261108_fix_readme.zip` | `data/official_v2/tests/`（四池各一對候選及查詢 CSV） | `11054312b9f24a175dbe2e6eebc86b56ba1442299e74bec38a3c14c15e593a58`，AI CUP 官方競賽平台 11／08 更新檔 |

候選 CSV 使用 `player_id`、`sgf_content`、`color`。V2 查詢 CSV 使用 `question_id`、`num_games`、`sgf_1 … sgf_N` 和對應的 `color_1 … color_N`。測試時用各池的候選參考棋局與候選 ID 擬合池內分類器，用池內棋局計算 TF-IDF 的 IDF，再依查詢分數分布修正熱門候選。最終管線從未使用官方測試答案。

## 重現層級

| 層級 | 重現方式 |
|---|---|
| L1 | 從主辦單位專用的產物包逐位元重現最終 CSV（產物包含官方測試題 ID，不公開，見「模型及中間產物」）。 |
| L2 | 從同一產物包的嵌入重跑池內分類器。GPU ArcFace 訓練具非決定性，分數及排名可能和原提交有差異。 |
| L3 | 從官方資料重建模型與推論得到 E2r，也可評估 E8。原始 11／17 E2 的 A、B、C、P 與 S2a 權重已遺失，原提交的逐位元驗證使用 L1。 |

### L1 從留存產物重現

從 repo 根目錄執行，`ART` 指向已解壓的主辦單位專用產物包，輸出 CSV 必須是新檔。

```bash
ART="$PWD/artifacts/r1_artifacts"
mkdir -p outputs
python pipeline/final_stage/reproduce_stack2.py --artifacts "$ART" --out outputs/stack2_reproduced.csv --check-terms
```

腳本以 `qids`、`pids` 對齊分數，以 `e2/submission_player.csv` 為範本，保留表頭、列順序與換行位元組，重寫 800 列 V2，輸出 1,600 列。`--check-terms` 重算封存的 ArcFace 混合並檢查各池最大絕對誤差。

### L2 重算最終階段

使用官方測試資料及主辦單位專用產物包裡的嵌入。`embeddings_off` 下有 A、C、C2、C3、C4、C5 的 `*_off/hsl_{pub2,priv2}.npz`。

```bash
ART="$PWD/artifacts/r1_artifacts"
mkdir -p outputs
bash pipeline/final_stage/run_final_stage.sh \
  "$PWD/data/official_v2/tests" "$ART/embeddings_off" "$ART" "$PWD/outputs/l2"
```

依序執行 `fp2_svd.py` → `save_lr.py` → `joint_lr.py` → `arc_grid.py` 兩次 → `make_fp2mix.py` → `reproduce_stack2.py`。兩組 ArcFace 均用種子 0–4 和 fp2 權重 0.7。fp2 用 1024 隱層、dropout 0.3、40 epochs，fp2big 用 2048、0.5、60，取自 lane16 的 `arc_grid_go.sh` 與 `arc_grid_go2.sh`。混合及最終雜湊會印出與封存值的比較。GPU 重訓有差異時仍會寫出 `outputs/l2/submission_player.csv`，最終 SHA 不同時重現程式會回傳 1。

### L3 資料處理、訓練與預測

11／20 的參數以 [H200 重建腳本](src/t1_player_id/r1_research/h200/rebuild_on_r2.sh) 與 [預註冊設定](src/t1_player_id/r1_research/h200/rebuild_prereg_20261120.json) 為準。以下在同一個 Bash 工作階段執行，沿用前文的 `KATAGO_PY`、`HSL_CKPT`、`HSL_SHA`。

```bash
export REPO="$PWD"
export OUT="$REPO/outputs/rebuild"
export TRAINING="$REPO/data/training_v1.1"
export TESTS="$REPO/data/official_v2/tests"
export PY=python3
REBUILD="$REPO/src/t1_player_id/r1_research/h200/rebuild_on_r2.sh"
```

#### 玩家切分與模擬開發題

切分工具 `tools/dataset_audit.py make-split` 是團隊兩題共用的程式（連同它用到的 `src/common/` 模組，已取得作者同意一併公開）。需在 Linux（例如 WSL）執行，因為它用到 `fcntl`；sgfmill 已列在 `requirements/wsl_cu128.txt`。依玩家隔離 train、pilot、validation 和保留集。模擬開發題取自 pilot 與 validation。

```bash
mkdir -p "$REPO/outputs" "$REPO/data/splits/r1"
python "$REPO/tools/dataset_audit.py" make-split --input "$REPO/data/training_v1.0" --data-kind real \
  --task r1 --seed 20261017 --fractions train=0.90,pilot=0.10 \
  --reserve validation=400,holdout=400 --reserve-min-black-games 120 \
  --out-dir "$REPO/outputs/split_r1"
cd "$REPO/outputs/split_r1"
printf '%s  %s\n' 9941054634840e77a49d5baa366c44d5f2f09b9e1e17104cda2946437d851883 assignments.csv | sha256sum -c - \
  && cp assignments.csv "$REPO/data/splits/r1/"
cd "$REPO"
```

2026-12-02 已在乾淨目錄用上面的指令實測：單程序約 30 分鐘，`assignments.csv` 的 SHA-256 與 `split_hash` 都和原始切分相同。

本 repo 已附 `data/splits/r1/split_manifest.json`（`split_hash` 為 `53f432cf4083259451251e1c477fc5ec1a9c60be32d34629485c914d820ea4ce`）與 `docs/r1_handover_20261114/sims_manifests/` 的八份模擬題雜湊 JSON。兩者只有計數與雜湊，不含玩家或棋局 ID，`s0` 會用它們核對重建結果。

```bash
STAGES=s0 bash "$REBUILD"
```

`s0` 透過 `prepare_train`、`prepare_development` 建立 L96 訓練序列與八個模擬回合，核對交接雜湊，再用 `fingerprint.matrix` 建立 fp2 分數。訓練序列使用 v1.1 資料，過濾 HD 大於 1 的棋局。

#### S2a、HumanSL 抽取、HSL 模型與投影 P

```bash
STAGES=s1 bash "$REBUILD"
STAGES=s2dev bash "$REBUILD"
STAGES=s2train SHARD_INDEX=0 SHARD_COUNT=2 bash "$REBUILD"
STAGES=s2train SHARD_INDEX=1 SHARD_COUNT=2 bash "$REBUILD"
STAGES=s2merge SHARD_COUNT=2 bash "$REBUILD"
STAGES=s3 MODELS="P A B C C2 C3" bash "$REBUILD"
```

`s1` 訓練 S2a（L96、6 層、維度 256、24 epochs、batch 512、seed 42），接著輸出模擬題分數並重擬 S2a／fp2 融合。`s2dev` 抽取 V2 模擬開發題與官方 V2 逐手特徵。兩個 `s2train` 可交由使用同一個 `OUT` 的兩容器各負責一片。`s2merge` 等兩片完成後建立 manifest。抽取用 `--points 0 --max-ply 1000 --store-moves`，訓練分片共 530,230 局、6,461 名玩家。`s3` 訓練 P 與 HSL 序列模型。A／B 用 seed 42，C／C2／C3 用 43／44／45，B 可依預註冊省略。

C4、C5 沿用 s3 的 C 設定，種子分別為 46、47（當時請隊友訓練時指定的設定；嵌入 manifest 只記錄模型 SHA-256：C4 `ed90df633f0d5dd5f113b88a8bf5485fbd7ca3e6aef0137ed7a583f79223aca6`、C5 `afc2403cc21c0f90ddded3f2c97e9872b33b7eb1a007713b61a55778825f8c88`）。嵌入沿用 s4 的命令。

```bash
M=src.t1_player_id.r1_research
TRAIN="$OUT/hsl/train_moves"
MD="$OUT/models"
EMB="$OUT/emb"
OFF="$OUT/hsl/v2official_moves"
sha() { sha256sum "$1" | cut -d' ' -f1; }
for pair in C4:46 C5:47; do
  model="${pair%:*}"
  seed="${pair#*:}"
  python -m "$M.hsl_seqmodel" train --train-dir "$TRAIN" --train-manifest-sha256 "$(sha "$TRAIN/manifest.json")" \
    --out "$MD/$model.pt" --d-model 256 --layers 4 --heads 8 --seed "$seed" \
    --out-dim 256 --max-moves 160 --steps 20000 --players 128 --refs 5 --lr 3e-4 --weight-decay 0.05 \
    --warmup 500 --temperature 0.1 --val-fraction 0.05 --eval-every 500 --device cuda --bf16 \
    --dropout 0.1 --move-drop 0.2 --crop-prob 0.5 --ema 0.999
  python -m "$M.hsl_seqmodel" embed --model "$MD/$model.pt" --model-sha256 "$(sha "$MD/$model.pt")" \
    --hsl-in "$OFF" --out "$EMB/${model}_off" --device cuda
done
```

#### 嵌入、E2／E2r 集成與官方預測

```bash
STAGES=s4 bash "$REBUILD"
```

`s4` 產生 A、C、C2、C3 與選用的 B 的開發及官方嵌入。`hsl_ensemble eval` 評估 E2r 的 A、B（若存在）、C、P，另建立 Cmix 及區域訊號 Z，評估 E8 並產生官方 E8 候選。原始 E2 以產物包的 `e2/scores_{pool}.npz` 和 `e2/submission_player.csv` 接入 L1／L2，原始集成設定見 `e2/spec.json`、`e2/recipe.json`。重建 E2r 的下例依 s4 的 spec 格式將診斷權重轉為官方 V2 預測設定。

```bash
python - "$OUT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
weights = json.loads((out / 'eval/E2r/decision.json').read_text())['weights']
projection = out / 'models/P.pt'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

entries = []
for name, weight in weights.items():
    directory = out / 'hsl/v2official_moves' if name == 'P' else out / 'emb' / f'{name}_off'
    entry = dict(name=name, dir=str(directory), manifest_sha256=digest(directory / 'manifest.json'),
                 projection=None, projection_sha256=None, weight=float(weight))
    if name == 'P':
        entry.update(projection=str(projection), projection_sha256=digest(projection))
    entries.append(entry)
with (out / 'spec_E2r.json').open('x') as stream:
    json.dump(dict(v1=[], v2=entries), stream)
PY
RUN="$OUT/sup/runs/S2a_rebuild"
CK="$RUN/$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["file"])' "$RUN/best.json")"
FU="$OUT/S2a_fusion.json"
SPEC="$OUT/spec_E2r.json"
python -m "$M.hsl_ensemble" predict --test-dir "$TESTS" --checkpoint "$CK" --checkpoint-sha256 "$(sha "$CK")" \
  --fusion "$FU" --fusion-sha256 "$(sha "$FU")" --out "$OUT/candidate_E2r" --spec "$SPEC" \
  --spec-sha256 "$(sha "$SPEC")" --device cuda
```

要將 E2r 接入 stack2，在新目錄放入 `candidate_E2r` 作為 `e2/`，及封存的 `terms/arcg_fp2mix_{pub2,priv2}.npz` 作為比對基準。向 L2 的 shell 腳本傳入 `$OUT/emb` 為第 2 個引數，該新目錄為第 3 個。輸出為 1,600 列 `submission_player.csv`，V1 取自傳入的 E2r 範本。要保留原提交 V1，須傳入原始 E2 範本。

## 各模組輸入輸出

除特別標明，模型與前處理模組在 `src/t1_player_id/r1_research/`，最終階段腳本在 `pipeline/final_stage/`。

| 模組／腳本 | 用途 | 輸入 | 輸出 |
|---|---|---|---|
| `tools/dataset_audit.py make-split`（使用 `src/common/split.py` 等） | 重建玩家切分 | v1.0 `train_*.csv`（玩家、棋局 ID、棋譜、執色） | `assignments.csv`（`partition`、`player_id`、`game_id`）與切分 JSON |
| `prepare_train.py`、`prep_seq.py` | HD 過濾與序列編碼 | v1.1 CSV、指派 CSV、切分 manifest | `train_L96.npz`（`tok`、`col`、`tcol`、`hd`、`y`、`players` 等）及來源雜湊 JSON |
| `prepare_development.py`、`gen_sim.py` | 模擬開發題與序列 | v1.1 CSV、指派 CSV、交接雜湊 JSON | 候選／查詢 CSV、開發標籤及 manifest、`sims_L96.pkl` 與 JSON |
| `fingerprint.py`、`src/t1_player_id/r2_support/fp_variants.py`、`src/t1_player_id/r2_support/fusion.py` | 開局指紋、加權與交接支援 | 候選／查詢 CSV | fp2 分數，開發快取含 `pids`、`qids`、`scores` |
| `train_seq.py`、`dump_scores.py`、`matched_eval.py` | S2a 訓練、打分及融合擬合 | L96 快取、開發標籤、fp2 分數 | checkpoint、`best.json`、各回合分數與 `S2a_fusion.json` |
| `humansl_extract_modes.py`、`humansl_features.py` | 逐手抽取及合併分片 | KataGo Python／權重、訓練或開發／官方 CSV | 分片或池別 NPZ、manifest，含逐局摘要、`move_offsets`、`move_residual`、`move_scalar`、`move_ply`，池別檔含 owner、ID |
| `hsl_seqmodel.py train`、`hsl_projection.py train` | 訓練 HSL 序列模型及投影 P | 訓練逐手特徵／摘要及 manifest | 模型 `.pt`、訓練紀錄 `.json` |
| `hsl_seqmodel.py embed` | 逐局嵌入 | 模型 checkpoint、各池 HumanSL NPZ／manifest | `hsl_{pool}.npz`（`candidate_residual`、`query_residual`、`candidate_owner`、`query_owner`、兩組 `*_valid`、`qids`、`pids`）及 manifest |
| `hsl_scoremix.py`、`region_signal.py`、`pool_assign.py` | E8 的 Cmix、區域訊號及池內分配評估 | HSL 嵌入、棋譜 CSV、開發預測與標籤 | 分數 NPZ、診斷及分配設定 JSON |
| `backend.py`、`episodic.py`、`contracts.py` | 嵌入比較、原型損失、融合與驗證 | 支援／查詢嵌入、分數矩陣、ID、雜湊與開發標籤 | 分數與排序、訓練損失、輸入驗證 |
| `hsl_ensemble.py eval/predict`、`official_predict.py`、`official_predict_hsl.py` | 集成診斷及官方預測 | S2a checkpoint／融合 JSON、各池 CSV、HSL 嵌入與 P 摘要／投影、spec JSON | 診斷／權重 JSON，或 `scores_{pool}.npz`（`S`、`qids`、`pids` 等）、提交 CSV 及 manifest |
| `fp2_svd.py`、`opp_probe.py` | 池內 fp2 TF-IDF 及 256 維 SVD | 官方候選／查詢 CSV、C 嵌入的 ID 和 owner | `fp2svd_{pool}.npz`（`candidate`、`query`、`qids`、`pids`、`kept`） |
| `save_lr.py` | 串接六份嵌入並擬合 LR | A、C、C2～C5 嵌入及 ID、owner、有效局遮罩 | `cat6_{pool}.npz`（`lr5`、`lr10`、`lr20`、`cos`、ID、迭代及無效局計數） |
| `joint_lr.py` | 擬合 HSL＋fp2 聯合 LR | 六份嵌入與 fp2 SVD | `joint_{pool}.npz`（`joint_w0.5`、`joint_w1.0`、`fp2_lr20`、`fp2_cos`、ID） |
| `arc_grid.py` | 訓練池內 MLP＋ArcFace | 六份嵌入、fp2 SVD、訓練參數與種子 | `arcg_{tag}_{pool}.npz`（`arc_W`、`arc_proto`、`qids`、`pids`） |
| `make_fp2mix.py` | 對齊並混合 ArcFace 分數 | `fp2`、`fp2big` 兩份 `arc_W` 和封存混合參考 | `arcg_fp2mix_{pool}.npz`（`arc_W`、`qids`、`pids`）與誤差 |
| `reproduce_stack2.py` | 融合、inverted softmax、穩定 Top-5 | E2 的 `S`、`lr20`、`joint_w1.0`、`arc_W` 及各自 ID、E2 CSV 範本 | 1,600 列 CSV，題號與前五名候選，印出 SHA-256 |
| `run_final_stage.sh`、`h200/rebuild_on_r2.sh` | 串接 L2／L3 | 路徑參數或環境變數、資料及產物 | 階段輸出與提交 CSV |

## 模型及中間產物

模型與中間產物分成兩包。

### 公開：GitHub Release 的模型權重

[Release `models-20261202`](https://github.com/youyiwangwww/aicup2026-go-player-identification/releases/tag/models-20261202) 附有 `r1_public_models_20261202.zip`（約 52 MB，SHA-256 `e1d832c6810cb65aec8637bfe7de27a25545f4162227e5b9ff6251083ddfd784`）。內容如下：

- 方案 B 重訓的 HSL 序列模型 A、C、C2、C3 與投影頭 P（`.pt`），以及各自的訓練紀錄（`.json`）。
- 11/17 原始 E2 的集成設定（`spec.json`、`recipe.json`、`manifest.json`）。

原始 checkpoint 附有訓練玩家 ID 清單（`players_train`、`players_val`），公開版已刪除這兩份清單，張量與原檔逐位元相同，程式的載入函式實測可用。檔案 SHA-256 因此和原始檔不同，對照見包內 `sha_mapping.json`。依官方資料集的使用範圍，這些權重僅供 2026 AI CUP 競賽評審與重現使用。

```bash
mkdir -p artifacts/public_models && cd artifacts/public_models
curl -LO https://github.com/youyiwangwww/aicup2026-go-player-identification/releases/download/models-20261202/r1_public_models_20261202.zip
printf '%s  %s\n' e1d832c6810cb65aec8637bfe7de27a25545f4162227e5b9ff6251083ddfd784 r1_public_models_20261202.zip | sha256sum -c -
python -m zipfile -e r1_public_models_20261202.zip . && sha256sum -c MANIFEST.sha256
cd ../..
```

有了官方測試資料與 HumanSL 逐手特徵（L3 的 `s2dev`），可以用這些權重跑 `hsl_seqmodel embed` 產生 A、C、C2、C3 的嵌入，`--model-sha256` 填公開版的 SHA。C4、C5 的權重沒有保存，要完整重算池內分類器，需依 L3 的指令以種子 46、47 重訓 C4、C5。

### 不公開：主辦單位專用的產物包

`r1_artifacts_20261201.zip`（SHA-256 `9c4d6d967aae22f6f0cd67bc44ac6ba8c289277d56d7ed9a07acd54d03802e89`）隨報告另外提供給主辦單位，不放在公開 repo 或 Release。原因是其中的分數矩陣、嵌入與 CSV 都含官方測試題號與候選玩家代號，模型檔也含訓練玩家 ID 清單。L1 逐位元重現與 L2 需要這一包。方案 B 重訓的權重最初由隊友透過團隊私有 repo 的 Release `r1-rebuild-e8-20261123` 交付；C4、C5 只交付嵌入；原始 11／17 E2 權重已遺失，從頭重建得到 E2r。

以下為產物包的逐檔 SHA-256。包內的 `MANIFEST.sha256` 涵蓋其餘所有檔案，其 SHA-256 為 `f40a2a977c36f9e4cc2a73e8752ed331df12949ab79d4fa3bc2989dcddea52ea`。在解壓後的包根目錄執行 `sha256sum -c MANIFEST.sha256`。

```text
c7f9e8815e3c882cd09e3b67a3dcd729b62bf282e4d07d36c55d011dee0f79b3  e2/manifest.json
00c589eaaf1f81f24d5c6fec490da13efa4c764e965af0fd98fe658f1993a726  e2/recipe.json
e20a8d5a6b9256f9d3f879503b0cc7c99433062968427ea9edb855f799cf44d8  e2/scores_priv2.npz
7f27c80f91d07ee6b5d4fe3a502eb78a79128ced55ec56ffb82f16e13f4af0b7  e2/scores_pub2.npz
652364c21b44454e7e721dc3bcb3d3754cdf9827640d26495d15ea214533aa06  e2/spec.json
29dfb7d0a04c69c2547378079aec6a178dd44042b40c75281dc677e02ec8efdf  e2/submission_player.csv
41c9c8d92005418859f9d1b537142a6136128b0fda2193f0dbcc04424234295b  embeddings_off/A_off/hsl_priv2.npz
4ab7e762d0f3bda6ecfff4fe7e7fc33e7d9702f94872644160fbe8bab1865541  embeddings_off/A_off/hsl_pub2.npz
298687d327123f757087b18e6ba5d50ecd574557e69e5ab83f87504c44404c2b  embeddings_off/A_off/manifest.json
689c577a828bfcd54f158cbfd6c2e5903b7a41982d72f91381ff49fbd31a42a3  embeddings_off/C2_off/hsl_priv2.npz
b53142b5e875a88fdd36360bd172f40b61b39bf4bd6cf8cb27be0df52f258576  embeddings_off/C2_off/hsl_pub2.npz
adf66535ef3eb3254307f139f66f64e92c035529c74ad6fe9ff0b104f55a4e6d  embeddings_off/C2_off/manifest.json
3b17fb64a1319e7211c3071c38f768ed73a43c8895876c5ecc91a0a8a763a12c  embeddings_off/C3_off/hsl_priv2.npz
c6efb21dd1160c0a54a66565383605b71272be93348bac6e0c19ec9082b0748f  embeddings_off/C3_off/hsl_pub2.npz
9c60d9f5ee63504a4e6fd4672996c72c00fa6a2dcff65399693c546f7b2b8f40  embeddings_off/C3_off/manifest.json
072f7db7865600df19e77999ecf1a1ac5411963c3ddac395089df9395b489ff5  embeddings_off/C4_off/hsl_priv2.npz
628281d95ed5c619cc7b018c84b4d5e916336c2e292359dbf93356aa16ac6e90  embeddings_off/C4_off/hsl_pub2.npz
9b4061b4c412800e4a330c8abd5332f5ee08fb6135707fa2f0647261ad5d4408  embeddings_off/C4_off/manifest.json
213767441d1fc74ee9cb3b818dca78ceb3afe3a84a207de7d20a6384013be046  embeddings_off/C5_off/hsl_priv2.npz
a1d4419d1c1197fb12cea200d3b0915234138bf7b6dd6236884e6579dac515e6  embeddings_off/C5_off/hsl_pub2.npz
7574b8640a4523780ea354eaeb1f2795b712daa922989453f69a019d98f2c02c  embeddings_off/C5_off/manifest.json
f8c3008b5378d5e2f0aa116f3d8132b6d242d8e592c0bfb245b6082cec155564  embeddings_off/C_off/hsl_priv2.npz
8913eaaa07dba1f70bcf60181577cd87550fd409c8ba294a94ffc8a83b6cb431  embeddings_off/C_off/hsl_pub2.npz
281899902ab6ea43ad9c658342043a74f6bae1d81646ab5d85b7ae019a556ec1  embeddings_off/C_off/manifest.json
665c93285636cb7f9d3322bc3b9e23fb46b28652c99d4364a8906137f69b2502  final/submission_player.csv
d15e6f6dbbd9171f7737ae7ffe78d9b899752420d14cfbf82d15a8f0dc49c04a  models/A.json
b1aa1fbf83aaaebc358fdb0fab54dbfb3b4d48d818c6f6d6c1d03cf9c8057a06  models/A.pt
9ba37d26a891b53c9c9a929eb5c2bed9bc8a73ac96505f95d9d9c483ffb98fac  models/C.json
56e7eca476ed4ace4620e4be6f9454df9e60b34f60130edff7a7e08efb9222ab  models/C.pt
d8bb7c77cee49d19594ef1c73ae29f85f49cef28496805c8e8ab60b599fab08b  models/C2.json
5a06c4ef9147b6d57c353e4ab976cf0d7f6bf49afb97e5955865ae39010fd570  models/C2.pt
89e771c1bf9b9124d9ce608ada182287bf0ddf437e7734960155413797f11cb4  models/C3.json
c400189b3c8fad19ae43072427ef9af2821bb1afcf055ced4751bec214d19e39  models/C3.pt
d203d4086cc9df467bc5a568f0b5a6311f3c6014606e9460aaff4a6bb2ee1e25  models/P.json
d0e36dc3586b37515e75b6ec7ad265dc2822285c8dedf31a5c5ed7318ac51dcd  models/P.pt
71f9c9cc57d0a4dba555d4072df41dbd4b985a5ed2988a3aa4917b72c0059227  terms/arcg_fp2_priv2.npz
b0fd91f60bfe4cf4dd0cfaf3df79077a952fb78cc913372b93edc4410b380da5  terms/arcg_fp2_pub2.npz
792d13fec32181656c5989a83e34659ff500fcc414df6eb24b9821beebbf78d3  terms/arcg_fp2big_priv2.npz
c5b65c516f3c05554c3a66738b0e23ae2e79fdf96ed9ca38ef34f08e2254e6b8  terms/arcg_fp2big_pub2.npz
6e80b86179d1fcaebaacb5f8e05b8441a35ffe5af479cb5aa4c33eba12c11e86  terms/arcg_fp2mix_priv2.npz
11d04c9bd2782c2834a327bde620c32aabb35a8af23528177b3338e65749aaf0  terms/arcg_fp2mix_pub2.npz
b4990a6e62a7e9c8c902283bcddffd0b3dee1241fb1db6f1285837e925f7c8bb  terms/cat6_priv2.npz
d614ed9bfe16c2a82a774f95ff5656215e582c081406e221def9416584ed6af1  terms/cat6_pub2.npz
eb56266db14c842a7c6599cd05e69272654292d4274f575ee1fb579f2c8ac0fc  terms/fp2svd_priv2.npz
2ae2203bfca888026c8493a5a3336251f4fe44d0186e08c47c32fbfd91bf6f89  terms/fp2svd_pub2.npz
ec36adaa7ecf19fb00a741beb9d599696ef3c7ea77d2565fb87b26841504dc8f  terms/joint_priv2.npz
9f90b24bee477ab43fcdd438cc54550264036d7c7c4f490ac9db483d6c9cab2f  terms/joint_pub2.npz
```

## 作者與貢獻

- **R1 作者**負責玩家辨識研究、最終融合與提交。隊友 [Qin030](https://github.com/Qin030) 撰寫 `r2_support/`、11／13～14 的 R1 交接程式，以及兩題共用的切分工具（`tools/`、`src/common/`），並執行方案 B 重建，已同意公開這些程式。
- **外部資源**為 KataGo v1.18.2（MIT）與 HumanSL 預訓練權重。 [THIRD_PARTY.md](THIRD_PARTY.md)
- **生成式 AI**使用 ChatGPT GPT-6、Codex gpt-6.1-sol／gpt-6.2-sol、Claude Code Claude Opus 5.5 協助程式撰寫，所有修改由作者檢查。
