#!/bin/bash
# Short test 14: bad pi_H (aims up to 12 mm off, loose alignment) and a residual limited to 0.3 (pi_H: 0.5).
# r = 0, lambda 0.3, exploration noise std from {0.1, 0.3, 0.5} per episode, 50K steps.
#   nohup scripts/run_test14.sh > runs/test14.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=${STEPS:-50000}
SEEDS=${SEEDS:-10}
L2=${L2:-1.0}
RES=${RES:-0.3}  # residual cap; 1.0 = no cap, as in Eq. 5
TAG=${TAG:-sawyer_v2_r0_badpih12_res0.3}
R=runs/tune/$TAG/rot_0.0
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for m in residual rl; do for s in $(seq 0 $((SEEDS - 1))); do
    .venv/bin/python scripts/train.py --method $m --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
        --tilt-penalty 0.3 --expl-noise-mix 0.1 0.3 0.5 --lr 3e-4 --action-l2 $L2 --hand-max-speed 0.5 \
        --hand-aim-error 0.012 --hand-xy-tol 0.01 --residual-scale $RES \
        --robot sawyer --scene v2 --checkpoint-every 10000 --out "$R" > "$R/logs/${m}_$s.log" 2>&1 &
done; done
wait
.venv/bin/python scripts/failure_modes.py --runs "$R" --workers 20 --out runs/diagnostics/failure_$TAG.csv
.venv/bin/python scripts/eval_takeover.py --runs "$R" --out runs/diagnostics/takeover_$TAG.csv
RUNS=$R TAG=$TAG ROT=0.0 STEPS=$STEPS N=$((2 * SEEDS)) HAND=runs/diagnostics/pih_$TAG.csv HAND_ARGS="--aim-error 0.012 --xy-tol 0.01" \
    scripts/finish_sawyer_v2.sh
