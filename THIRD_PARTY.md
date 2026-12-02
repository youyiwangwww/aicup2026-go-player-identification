# 第三方程式與權重

- **KataGo v1.18.2 Python 程式碼**採 MIT 授權。R1 使用該版的 `python/` 特徵程式，作為重建時另外取得的依賴。 [KataGo v1.18.2 原始碼](https://github.com/lightvector/KataGo/tree/v1.18.2) · [MIT 授權全文](https://github.com/lightvector/KataGo/blob/v1.18.2/LICENSE)
- **KataGo HumanSL 預訓練權重** `b18c384nbt-humanv0.ckpt` 的 SHA-256 為 `84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27`，與原 repo 的 `exp/t1/katago/ckpt/` 本機檔案與 H200 備份的 s8 preregistration 紀錄相符。R1 凍結權重抽取特徵，未執行搜尋。 [HumanSL 官方網路列表](https://katagotraining.org/extra_networks/) · [原始 checkpoint](https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt)

torch ≥ 2.6 時，先把原始 checkpoint 複製到新路徑，用 KataGo 的 `migrate_defaultdict_to_dict.py` 轉換副本。保留原始檔，並把轉換後檔案的 SHA-256 填入 `HSL_SHA`。記錄顯示 H200 的轉換保留 `model` 與 `swa_model` 張量及模型 config。

## R1 交接程式

隊友 [Qin030](https://github.com/Qin030) 撰寫 `src/t1_player_id/r2_support/` 與 `src/t1_player_id/r1_research/` 中 11／13～14 的交接相關程式，並執行方案 B 重建。交接程式已取得作者同意公開。

`tools/dataset_audit.py`、`tools/score_local.py` 與 `src/common/` 是團隊兩題共用的工具，同樣由隊友撰寫並同意公開。本 repo 只收錄玩家切分（`make-split`）需要的模組，內容與團隊 repo 的版本相同。
