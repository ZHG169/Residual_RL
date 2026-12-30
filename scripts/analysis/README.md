# 測試 37 的補充分析

在 repo 根目錄以 `PYTHONPATH=.:scripts .venv/bin/python scripts/analysis/<腳本>` 執行（錄影要 `MUJOCO_GL=egl`），需要 `runs/tune/` 底下測試 37 的模型。

| 腳本 | 問題 |
|---|---|
| `pih_vs_ptheta.py` | π_H 與殘差 π_θ 的大小比例 |
| `traj_video.py`、`all_seeds.py`、`compose.py` | 每個 seed 的軌跡與影片 |
| `jam_cause.py` | π_H 為什麼會壓到藍色方塊 |
| `jam37.py`、`force_probe.py` | 卡住後為什麼不往回走（critic 評分、指令平坦區） |
| `stop_q.py` | Only RL 為什麼停在間隙內 |
| `freq_test.py`、`lag_test.py` | 是否因為控制頻率太低 |
