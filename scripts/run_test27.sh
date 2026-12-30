#!/bin/bash
# Test 27: test 26 (Only RL) with one change: exploration noise 0.1 instead of the mix {0.1, 0.3, 0.5}; 200K steps.
# Residual RL is not linked: test 25 trained with the mixed noise, so the two would not have the same settings.
#   nohup scripts/run_test27.sh > runs/test27.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=${STEPS:-200000}
SEEDS=${SEEDS:-10}
TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_n0.1_rl}
R=runs/tune/$TAG/rot_0.0
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for s in $(seq 0 $((SEEDS - 1))); do
    .venv/bin/python scripts/train.py --method rl --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
        --tilt-penalty 0.3 --expl-noise 0.1 --lr 3e-4 --action-l2 1.0 --target-clip -120 0 --policy-delay 4 \
        --hand-max-speed 0.5 --hand-aim-error 0.012 --hand-xy-tol 0.01 --residual-scale 1.0 \
        --robot sawyer --scene v2 --checkpoint-every 10000 --out "$R" > "$R/logs/rl_$s.log" 2>&1 &
done
wait
n=$(ls $R/rl/seed_*/model.zip | wc -l)
[ "$n" -eq "$SEEDS" ] || { echo "FAILED: only $n of $SEEDS runs finished"; exit 1; }
.venv/bin/python scripts/eval_checkpoints.py --runs $R --out runs/diagnostics/checkpoints_$TAG.csv || { echo "FAILED: evaluation"; exit 1; }
echo "ALL DONE $(date)"
