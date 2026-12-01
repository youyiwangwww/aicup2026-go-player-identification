# 方法一的來源

`study.py` 記錄 11／24 的分數分布與熱門候選研究，`round2.py` 實作並比較 inverted softmax 的溫度與懲罰權重，`apply_inverted_softmax.py` 將方法一套用到官方測試分數。最終版在 [reproduce_stack2.py](../../pipeline/final_stage/reproduce_stack2.py) 先融合，再用溫度 0.25、權重 0.5 修正。歷史腳本中的使用者目錄片段已遮蔽。
