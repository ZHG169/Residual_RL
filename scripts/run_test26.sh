#!/bin/bash
# Test 26: Only RL with the settings of test 25 (critic target limited, policy_delay 4, L2 1.0); 500K steps.
# Only Only RL is trained; Residual RL is linked from test 25, so the figure compares both methods with the same settings.
#   nohup scripts/run_test26.sh > runs/test26.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=${STEPS:-500000}
SEEDS=${SEEDS:-10}
TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_500k_rl}
RESIDUAL=$PWD/runs/tune/sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_500k/rot_0.0/residual
R=runs/tune/$TAG/rot_0.0
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
[ -d "$RESIDUAL" ] || { echo "$RESIDUAL is missing"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
ln -s "$RESIDUAL" "$R/residual"
for s in $(seq 0 $((SEEDS - 1))); do
    .venv/bin/python scripts/train.py --method rl --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
        --tilt-penalty 0.3 --expl-noise-mix 0.1 0.3 0.5 --lr 3e-4 --action-l2 1.0 --target-clip -120 0 --policy-delay 4 \
        --hand-max-speed 0.5 --hand-aim-error 0.012 --hand-xy-tol 0.01 --residual-scale 1.0 \
        --robot sawyer --scene v2 --checkpoint-every 10000 --out "$R" > "$R/logs/rl_$s.log" 2>&1 &
done
wait
RUNS=$R TAG=$TAG ROT=0.0 STEPS=$STEPS N=$((2 * SEEDS)) HAND=runs/diagnostics/pih_$TAG.csv HAND_ARGS="--aim-error 0.012 --xy-tol 0.01" \
    scripts/finish_sawyer_v2.sh
