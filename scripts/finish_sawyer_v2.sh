#!/bin/bash
# Short test 8 (scene v2): wait for the training runs, then evaluate the checkpoints, draw the Fig. 2 style figure, record the video.
#   nohup scripts/finish_sawyer_v2.sh > runs/finish_sawyer_v2.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RUNS=${RUNS:-runs/tune/sawyer_v2_r0.3_l2_1.0_lr3e-4_v0.5/rot_0.3}
TAG=${TAG:-sawyer_v2_r0.3}
STEPS=${STEPS:-200000}
N=${N:-20}
ROT=${ROT:-0.3}
CSV=runs/diagnostics/checkpoints_$TAG.csv
HAND=${HAND:-runs/diagnostics/robot_pih_v2.csv}
HAND_ARGS=${HAND_ARGS:-}  # extra pi_H settings for eval_robot.py
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
while pgrep -f "scripts/train.py .*--out $RUNS" > /dev/null; do sleep 30; done
n=$(ls $RUNS/*/seed_*/model.zip | wc -l)
[ "$n" -eq "$N" ] || { echo "FAILED: only $n of $N runs finished"; exit 1; }
set -e
.venv/bin/python scripts/eval_robot.py --robots sawyer --scene v2 --speeds 0.5 --episodes 100 $HAND_ARGS --out $HAND
.venv/bin/python scripts/eval_checkpoints.py --runs $RUNS --out $CSV
.venv/bin/python scripts/plot_fig2_paper.py --steps $STEPS --smooth 1 --hand $HAND --hand-rot $ROT --out figures/fig2_paper_style_$TAG.png \
    --panel $CSV:success "Ours: Sawyer, scene v2, \$r = $ROT\$" --panel $CSV:clean "Ours: clean success only"
MUJOCO_GL=egl .venv/bin/python scripts/record_compare.py --runs $RUNS --checkpoints $CSV --out videos/${TAG}_compare.mp4
echo "ALL DONE $(date)"
