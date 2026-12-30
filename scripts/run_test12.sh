#!/bin/bash
# Short test 12: exploration noise std drawn from {0.1, 0.3, 0.5} per episode, lambda 0.95, r = 0, 50K steps.
#   nohup scripts/run_test12.sh > runs/test12.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
R=runs/tune/sawyer_v2_r0_l2_1.0_lr3e-4_v0.5_rinit_nmix_lam0.95/rot_0.0
TAG=sawyer_v2_r0_nmix_lam0.95
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for m in residual rl; do for s in $(seq 0 9); do
    .venv/bin/python scripts/train.py --method $m --seed $s --steps 50000 --block-rotation 0.0 --no-zero-init \
        --tilt-penalty 0.95 --expl-noise-mix 0.1 0.3 0.5 --lr 3e-4 --action-l2 1.0 --hand-max-speed 0.5 \
        --robot sawyer --scene v2 --checkpoint-every 10000 --out "$R" > "$R/logs/${m}_$s.log" 2>&1 &
done; done
wait
.venv/bin/python scripts/failure_modes.py --runs "$R" --workers 20 --out runs/diagnostics/failure_$TAG.csv
RUNS=$R TAG=$TAG ROT=0.0 STEPS=50000 scripts/finish_sawyer_v2.sh
