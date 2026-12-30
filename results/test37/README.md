# 測試 37 的結果

設定見 `scripts/run_test37.sh`，結果摘要與分析見上層 `README.md` 的「測試 37」一節。

| 路徑 | 內容 |
|---|---|
| `runs/{residual,rl}/seed_0..9/` | 每個 seed 的 `config.json`、`progress.csv`、`train.log`（模型權重不放在 repo） |
| `diagnostics/checkpoints_..._tn0.1.csv` | 每個 checkpoint × 100 個固定起點的評估；不含 `_tn0.1` 的同名檔是測試 36（對照） |
| `diagnostics/robot_pih_v5_gap2_gain0.3.csv` | π_H 單獨的評估 |
| `diagnostics/paired_starts_test37.csv` | 逐起點配對 |
| `videos/` | 三方法並排影片；每個 seed 的 MuJoCo 影片＋同步側視軌跡 |

圖在 `figures/`：`fig2_paper_style_sawyer_v5_r0_gap2_n0.1_lam0.1_gain0.3_tn0.1.png`、`report_*.png`。

| 200K，10 seeds × 100 起點 | 成功率 | 回報 |
|---|---|---|
| Residual RL | 0.995 | −1.41 |
| π_H | 0.910 | −2.15 |
| Only RL | 0.500 | −5.77 |
