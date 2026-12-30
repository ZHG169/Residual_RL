#!/bin/bash
# Comparison video (pi_H, Residual RL, Only RL; median seeds) of a finished test; WAIT_PID waits for a running one first.
#   [WAIT_PID=<pid>] scripts/record_test.sh <tag under runs/tune>  ->  videos/<tag>_compare.mp4
cd "$(dirname "$0")/.." || exit 1
[ -n "$WAIT_PID" ] && tail --pid="$WAIT_PID" -f /dev/null
CSV=runs/diagnostics/checkpoints_$1.csv
[ -e "$CSV" ] || { echo "$CSV is missing: the test did not finish"; exit 1; }
MUJOCO_GL=egl OMP_NUM_THREADS=1 PYTHONPATH=.:scripts .venv/bin/python scripts/record_compare.py \
    --runs "runs/tune/$1/rot_0.0" --checkpoints "$CSV" --out "videos/$1_compare.mp4"
