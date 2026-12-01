# R1 支援腳本（R2 端 2026-11-13～14 代做，交接給 R1 作者）

探索性工具，**不是 R1 Registry 的 Run**，也沒有改動 R1 既有程式。實驗設計、結果與下一步在 [`docs/r1_handover_20261114/HANDOVER.md`](../../../docs/r1_handover_20261114/HANDOVER.md)。

所有腳本都用參數指定位置，不寫死路徑。下面用兩個變數：

```bash
S=src/t1_player_id/r2_support        # 本資料夾（腳本）
SUP=exp/t1/r2_support                # 工作目錄（任選，會放 results/ sims/ seq/ runs/ official/；exp/ 不進 Git）
PY=.venv/bin/python
export OMP_NUM_THREADS=4
```

| 腳本 | 用途 | 指令 |
|---|---|---|
| `overlap.py` | 訓練集 100 萬盤 ↔ 四個測試池的整盤手順比對（結果 0） | `$PY -I $S/overlap.py . $SUP/results` |
| `stats.py` | 逐局表 `game_table.pkl`（玩家、切分、執色、HD、手數）與分布統計 | `$PY -I $S/stats.py . $SUP/results` |
| `gen_sim.py` | 照官方格式產生開發模擬題（pilot ∪ validation；V2 5 回合、V1 3 回合）；**輸出目錄要是新的** | `$PY -I $S/gen_sim.py . $SUP/results $SUP/sims` |
| `fp_eval.py`、`fp_variants.py`、`fp_joseki.py` | 開局指紋基準與變體 | `$PY -I $S/fp_eval.py $SUP/sims 8` |
| `prep_seq.py` | 序列 token 快取（R1 train 切分、HD≤1、前 L 手） | `$PY -I $S/prep_seq.py . $SUP 96` |
| `train_seq.py` | 序列編碼器：Transformer＋ArcFace，`--canon` 固定方向；每 epoch 存 `state.pt`，`--resume` 只用於中斷後接續同一設定 | `$PY -I -u $S/train_seq.py $SUP --name run03 --canon --epochs 12` |
| `dump_scores.py` | 指定 checkpoint 重算全部模擬題分數 | `$PY -I $S/dump_scores.py $SUP <ckpt> <新run名>` |
| `fusion.py` | 指紋 fp2 ＋ 編碼器融合，寫 `runs/<run>/fusion_fp2.json` | `$PY -I $S/fusion.py $SUP <run> fp2` |
| `official_predict.py` | 官方 1,600 列檔（只產檔、驗格式，不上傳） | `$PY -I $S/official_predict.py . $SUP <run> --fp=fp2` |

需要的輸入（都不進 Git）：`training/`（v1.0）、`training_v1.1/`（取 HD）、`data/splits/r1/assignments.csv`（R1 正式切分）、官方新版測試集解壓到 `data/raw/player_identification_v2_tests_20261108/tests/`（壓縮檔 SHA-256 `11054312…593a58`）。
重建模擬題後，請比對 `docs/r1_handover_20261114/sims_manifests/*.json` 的檔案 SHA。

已知要改的地方（Codex 審查結論，詳見 HANDOVER §5 S0 與 §7）：`train_seq.py` 的 best 判定目前看全部 V2 回合、最後 epoch 才存分數；`fusion.py` 的選擇回合名單寫死、「CSLS」實為 `S − r_C`；`prep_seq.py` 寫死只取 train；`official_predict.py` 只吃一個模型。
