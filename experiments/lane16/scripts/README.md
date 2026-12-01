# 11／24 池內分類研究

這裡保留 lane16 的全部歷史腳本。重跑時請使用 [可攜版最終階段](../../../pipeline/final_stage)。歷史腳本內使用者目錄片段以 `<local-user>` 表示，其他內容依原始檔保留。

最終 stack2 使用 `fp2_svd.py` 的 SVD 特徵、`save_lr.py` 的 `lr20`、`joint_lr.py` 的 `joint_w1.0`，以及 `arc_grid.py` 以 `arc_grid_go.sh` 的 fp2 和 `arc_grid_go2.sh` 的 fp2big 設定產生的 `arc_W`。兩份 ArcFace 分數在 `make_fp2mix.py` 標準化後相加，`build2.py` 記錄融合實驗。
