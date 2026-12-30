#!/bin/bash
# Test 33: test 32 with one change: P gain of pi_H 0.5 -> 1.0.  Only RL does not use pi_H, so its runs are taken from test 32.
#   WAIT_PID=<pid of test 32> nohup scripts/run_test33.sh > runs/test33.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
if [ -n "$WAIT_PID" ]; then
    echo "waiting for process $WAIT_PID, $(date)"
    tail --pid="$WAIT_PID" -f /dev/null
fi
echo "START $(date)"
STEPS=${STEPS:-500000}
SEEDS=${SEEDS:-10}
GAIN=${GAIN:-1.0}
BASE=${BASE:-sawyer_v5_r0_gap1_n0_lam0.3_500k}
TAG=${TAG:-${BASE}_gain$GAIN}
R=runs/tune/$TAG/rot_0.0
HAND=runs/diagnostics/robot_pih_v5_gap1_gain$GAIN.csv
CSV=runs/diagnostics/checkpoints_$TAG.csv
BASE_CSV=runs/diagnostics/checkpoints_$BASE.csv
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
[ -e "$BASE_CSV" ] || { echo "$BASE_CSV is missing: test 32 did not finish"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for s in $(seq 0 $((SEEDS - 1))); do
    .venv/bin/python scripts/train.py --method residual --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
        --tilt-penalty 0.3 --expl-noise 0 --lr 3e-4 --action-l2 1.0 --hand-max-speed 0.5 --hand-gain $GAIN --block-gap 0.001 \
        --robot sawyer --scene v5 --checkpoint-every 10000 --out "$R" > "$R/logs/residual_$s.log" 2>&1 &
done
wait
n=$(ls $R/residual/seed_*/model.zip | wc -l)
[ "$n" -eq "$SEEDS" ] || { echo "FAILED: only $n of $SEEDS runs finished"; exit 1; }
set -e
.venv/bin/python scripts/eval_robot.py --robots sawyer --scene v5 --speeds 0.5 --rotations 0.0 --episodes 100 --gap 0.001 --gain $GAIN --out $HAND
.venv/bin/python scripts/eval_checkpoints.py --runs $R --out $CSV
ln -s "$PWD/runs/tune/$BASE/rot_0.0/rl" "$R/rl"
.venv/bin/python -c "
import pandas as pd
a, b = pd.read_csv('$CSV'), pd.read_csv('$BASE_CSV')
pd.concat([a, b[b.method == 'rl'].assign(group='$R')]).to_csv('$CSV', index=False)"
.venv/bin/python scripts/plot_fig2_paper.py --steps $STEPS --smooth 1 --hand $HAND --hand-rot 0.0 --out figures/fig2_paper_style_$TAG.png \
    --panel $CSV:success "Inserted, blocks not toppled" --panel $CSV:still "Inserted, blocks tilted \$<\$ 1 deg"
echo "ALL DONE $(date)"
