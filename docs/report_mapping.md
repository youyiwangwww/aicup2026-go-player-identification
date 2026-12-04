# 報告與程式對照

## 報告名詞對照

| 報告名詞 | 程式與文件中的名稱 |
|---|---|
| 開局指紋 | fp2 |
| 熱門候選修正 | 方法一／inverted softmax |
| HumanSL殘差序列模型 | HSL序列模型（A、B、C～C5） |
| S2a棋步序列編碼器 | S2a |
| 開發題 | 模擬開發題（sims） |
| 保留玩家 | `val-fraction 0.05` 保留的玩家 |
| 方案B | R2 重建（`rebuild_on_r2.sh`） |

## 報告章節與程式檔

| 報告章節（官方要求項目） | 程式檔 | 說明 |
|---|---|---|
| (2) 模型演算法說明 | `src/t1_player_id/r1_research/fingerprint.py`、`src/t1_player_id/r1_research/backend.py`、`src/t1_player_id/r1_research/fusion.py`、`src/t1_player_id/r1_research/episodic.py`、`src/t1_player_id/r1_research/hsl_seqmodel.py`、`src/t1_player_id/r1_research/hsl_projection.py`、`src/t1_player_id/r1_research/hsl_ensemble.py` | 開局指紋、序列與投影模型、分數融合 |
| (2) 模型演算法說明 | `pipeline/final_stage/fp2_svd.py`、`pipeline/final_stage/save_lr.py`、`pipeline/final_stage/joint_lr.py`、`pipeline/final_stage/arc_grid.py`、`pipeline/final_stage/make_fp2mix.py`、`pipeline/final_stage/reproduce_stack2.py` | 池內 TF-IDF／SVD、LR、ArcFace、stack2 與方法一 |
| (3) 資料前處理原始程式碼說明 | `src/t1_player_id/r1_research/prepare_train.py`、`src/t1_player_id/r1_research/prepare_development.py`、`src/t1_player_id/r1_research/prep_seq.py`、`src/t1_player_id/r1_research/gen_sim.py`、`src/t1_player_id/r1_research/humansl_extract_modes.py`、`src/t1_player_id/r1_research/humansl_features.py`、`src/t1_player_id/r1_research/opp_probe.py`、`src/t1_player_id/r1_research/contracts.py` | 訓練序列、模擬題、逐手特徵、池內 fp2 與資料驗證 |
| (3) 資料前處理原始程式碼說明 | `src/t1_player_id/r2_support/stats.py`、`src/t1_player_id/r2_support/gen_sim.py`、`src/t1_player_id/r2_support/prep_seq.py`、`src/t1_player_id/r2_support/fp_variants.py`、`src/t1_player_id/r2_support/fusion.py`、`src/t1_player_id/r2_support/fp_eval.py` | 11／13～14 R1 交接的棋局表、模擬題與指紋變體 |
| (3) 資料前處理原始程式碼說明 | `tools/dataset_audit.py`（`make-split`）、`src/common/split.py`、`src/common/sgf_parser.py`、`src/common/schema.py`、`src/common/data_audit.py` | 以玩家為單位的 train／pilot／validation／holdout 切分（seed 20261017） |
| (3) 資料前處理原始程式碼說明 | `data/splits/r1/split_manifest.json`、`docs/r1_handover_20261114/sims_manifests/*.json` | 玩家切分與八個模擬回合的計數與雜湊（不含 ID），重建時核對用 |
| (4) 模型訓練原始程式碼與說明 | `src/t1_player_id/r1_research/train_seq.py`、`src/t1_player_id/r1_research/dump_scores.py`、`src/t1_player_id/r1_research/matched_eval.py`、`src/t1_player_id/r1_research/hsl_seqmodel.py`、`src/t1_player_id/r1_research/hsl_projection.py`、`src/t1_player_id/r1_research/h200/rebuild_on_r2.sh` | 重訓 S2a、回推融合權重、訓練 HSL 及投影 |
| (4) 模型訓練原始程式碼與說明 | `pipeline/final_stage/save_lr.py`、`pipeline/final_stage/joint_lr.py`、`pipeline/final_stage/arc_grid.py` | 每個官方 V2 池獨立擬合分類器 |
| (5) 各項參數之設定（包括訓練權重） | `src/t1_player_id/r1_research/h200/rebuild_prereg_20261120.json`、`src/t1_player_id/r1_research/h200/rebuild_on_r2.sh` | E2r／E8 預註冊、抽取、模型與融合設定。權重雜湊另見 README |
| (5) 各項參數之設定（包括訓練權重） | GitHub Release `models-20261202` 的 `r1_public_models_20261202.zip`（`models/*.pt`、`models/*.json`、`e2_config/*.json`） | 方案 B 重訓的 A、C、C2、C3、P 權重（已移除訓練玩家 ID 清單）與訓練紀錄，以及原始 E2 集成設定 |
| (5) 各項參數之設定（包括訓練權重） | `experiments/lane16/scripts/arc_grid_go.sh`、`experiments/lane16/scripts/arc_grid_go2.sh` | fp2／fp2big 的原始訓練參數與種子 |
| (6) 程式執行環境 | `requirements/wsl_cu128.txt`、`requirements/windows_cpu_winvenv.txt`、`requirements/final_stage.txt` | WSL 訓練環境與 Windows CPU 驗收套件 |
| (7) 額外資源 | `THIRD_PARTY.md` | KataGo v1.18.2、HumanSL 與 R1 交接程式來源 |
| 實驗結果與消融 | `experiments/lane16/scripts/README.md`、`experiments/lane16/scripts/build2.py`、`experiments/lane16/scripts/fp2_svd.py`、`experiments/lane16/scripts/save_lr.py`、`experiments/lane16/scripts/joint_lr.py`、`experiments/lane16/scripts/arc_grid.py` | 11／24 池內分類及 stack2 的研究腳本 |
| 實驗結果與消融 | `experiments/lane1/README.md`、`experiments/lane1/study.py`、`experiments/lane1/round2.py`、`experiments/lane1/apply_inverted_softmax.py` | 方法一的參數、評估及官方分數修正 |
| 實驗結果與消融 | `src/t1_player_id/r1_research/hsl_scoremix.py`、`src/t1_player_id/r1_research/region_signal.py`、`src/t1_player_id/r1_research/region_probe.py`、`src/t1_player_id/r1_research/pool_assign.py` | E8 重建實驗的 Cmix、區域訊號及分配評估 |
| 最終預測與提交 | `src/t1_player_id/r1_research/official_predict.py`、`src/t1_player_id/r1_research/official_predict_hsl.py`、`src/t1_player_id/r2_support/train_seq.py`、`src/t1_player_id/r1_research/humansl_eval.py`、`src/t1_player_id/r1_research/hsl_seqmodel.py`、`src/t1_player_id/r1_research/hsl_ensemble.py` | S2a／fp2 基礎預測、HSL 嵌入及集成 |
| 最終預測與提交 | `pipeline/final_stage/run_final_stage.sh`、`pipeline/final_stage/fp2_svd.py`、`pipeline/final_stage/save_lr.py`、`pipeline/final_stage/joint_lr.py`、`pipeline/final_stage/arc_grid.py`、`pipeline/final_stage/make_fp2mix.py`、`pipeline/final_stage/reproduce_stack2.py` | 可攜的分數重算與 1,600 列 CSV 輸出，逐位元重現走封存分數 |
