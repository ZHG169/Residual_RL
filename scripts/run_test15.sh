#!/bin/bash
# Short test 15: test 14 with the residual's action L2 at 0.09 = 1.0 * 0.3^2, i.e. the same penalty per executed push as before the cap.
# Only Residual RL is trained; Only RL (scale 1, L2 1.0) is reused from the 500K run, cut at STEPS.
#   nohup scripts/run_test15.sh > runs/test15.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=${STEPS:-200000}
SEEDS=${SEEDS:-10}
L2=${L2:-0.09}
RSCALE=${RSCALE:-1}  # training reward x RSCALE (test 16)
TAG=${TAG:-sawyer_v2_r0_badpih12_res0.3_l2_$L2}
RES=${RES:-0.3}  # residual cap; 1.0 = no cap
EXTRA=${EXTRA:-}  # extra train.py arguments (test 18)
RL=${RL:-runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl}
R=runs/tune/$TAG/rot_0.0
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for s in $(seq 0 $((SEEDS - 1))); do
    d=$R/rl/seed_$s
    mkdir -p "$d/checkpoints"
    cp "$RL/seed_$s/config.json" "$d/"
    awk -F, -v n="$STEPS" 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "timesteps") c = i; print; next } $c <= n' "$RL/seed_$s/progress.csv" > "$d/progress.csv"
    for f in "$RL/seed_$s"/checkpoints/*.zip; do
        k=$(basename "$f" .zip | grep -oE '[0-9]+' | tail -n 1)
        [ "$((10#$k))" -le "$STEPS" ] && cp "$f" "$d/checkpoints/"
        [ "$((10#$k))" -eq "$STEPS" ] && cp "$f" "$d/model.zip"
    done
    [ -e "$d/model.zip" ] || { echo "no Only RL checkpoint at $STEPS for seed $s"; exit 1; }
done
for s in $(seq 0 $((SEEDS - 1))); do
    .venv/bin/python scripts/train.py --method residual --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
        --tilt-penalty 0.3 --expl-noise-mix 0.1 0.3 0.5 --lr 3e-4 --action-l2 $L2 --reward-scale $RSCALE --hand-max-speed 0.5 \
        --hand-aim-error 0.012 --hand-xy-tol 0.01 --residual-scale $RES $EXTRA \
        --robot sawyer --scene v2 --checkpoint-every 10000 --out "$R" > "$R/logs/residual_$s.log" 2>&1 &
done
wait
.venv/bin/python scripts/failure_modes.py --runs "$R" --workers 20 --out runs/diagnostics/failure_$TAG.csv
.venv/bin/python scripts/eval_takeover.py --runs "$R" --out runs/diagnostics/takeover_$TAG.csv
RUNS=$R TAG=$TAG ROT=0.0 STEPS=$STEPS N=$((2 * SEEDS)) HAND=runs/diagnostics/pih_$TAG.csv HAND_ARGS="--aim-error 0.012 --xy-tol 0.01" \
    scripts/finish_sawyer_v2.sh
