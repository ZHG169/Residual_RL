#!/bin/bash
# Short test 7: wait for the training runs, then evaluate the checkpoints, draw the Fig. 2 style figure, record the video.
#   nohup scripts/finish_sawyer.sh > runs/finish_sawyer.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RUNS=runs/tune/sawyer_r0.3_l2_1.0_lr3e-4_v0.5/rot_0.3
CSV=runs/diagnostics/checkpoints_sawyer_r0.3.csv
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
while pgrep -f "scripts/train.py .*--out $RUNS" > /dev/null; do sleep 30; done
n=$(ls $RUNS/*/seed_*/model.zip | wc -l)
[ "$n" -eq 20 ] || { echo "FAILED: only $n of 20 runs finished"; exit 1; }
set -e
.venv/bin/python scripts/eval_checkpoints.py --runs $RUNS --out $CSV
.venv/bin/python scripts/plot_fig2_paper.py --steps 200000 --smooth 1 --out figures/fig2_paper_style_sawyer.png \
    --panel $CSV:success "Ours: Sawyer, \$r = 0.3\$" --panel $CSV:clean "Ours: clean success only"
MUJOCO_GL=egl .venv/bin/python scripts/record_compare.py --runs $RUNS --checkpoints $CSV --out videos/sawyer_r0.3_compare.mp4
echo "ALL DONE $(date)"
