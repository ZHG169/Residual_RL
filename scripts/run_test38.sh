#!/bin/bash
# Test 38: test 37 with the commanded target taken from the current hand position (--target-mode hand, no wind-up,
#   so the contact force follows small residual changes) and P gain 0.3 -> 0.25 (pi_H alone: 0.91, 9 jams, same as test 37).
#   nohup scripts/run_test38.sh > runs/test38.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
if [ -n "$WAIT_PID" ]; then
    echo "waiting for process $WAIT_PID, $(date)"
    tail --pid="$WAIT_PID" -f /dev/null
fi
echo "START $(date)"
STEPS=${STEPS:-200000}
SEEDS=${SEEDS:-10}
GAIN=${GAIN:-0.25}
GAP=${GAP:-2}  # mm per side
NOISE=${NOISE:-0.1}
TN=${TN:-0.1}  # target policy smoothing
GAP_M=$(awk "BEGIN{print $GAP/1000}")
TAG=${TAG:-sawyer_v5_r0_gap${GAP}_n${NOISE}_lam0.1_gain${GAIN}_tn${TN}_hand}
R=runs/tune/$TAG/rot_0.0
HAND=runs/diagnostics/robot_pih_v5_gap${GAP}_gain${GAIN}_hand.csv
CSV=runs/diagnostics/checkpoints_$TAG.csv
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for m in residual rl; do
    for s in $(seq 0 $((SEEDS - 1))); do
        .venv/bin/python scripts/train.py --method $m --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
            --tilt-penalty 0.1 --expl-noise $NOISE --target-noise $TN --lr 3e-4 --action-l2 1.0 --hand-max-speed 0.5 --hand-gain $GAIN --block-gap $GAP_M \
            --target-mode hand --robot sawyer --scene v5 --checkpoint-every 10000 --out "$R" > "$R/logs/${m}_$s.log" 2>&1 &
    done
done
wait
n=$(ls $R/*/seed_*/model.zip | wc -l)
[ "$n" -eq $((2 * SEEDS)) ] || { echo "FAILED: only $n of $((2 * SEEDS)) runs finished"; exit 1; }
set -e
.venv/bin/python scripts/eval_robot.py --robots sawyer --scene v5 --speeds 0.5 --rotations 0.0 --episodes 100 --gap $GAP_M --gain $GAIN --target-mode hand --out $HAND
.venv/bin/python scripts/eval_checkpoints.py --runs $R --out $CSV
.venv/bin/python scripts/plot_fig2_paper.py --steps $STEPS --smooth 1 --hand $HAND --hand-rot 0.0 --out figures/fig2_paper_style_$TAG.png \
    --panel $CSV:success "Inserted, blocks not toppled" --panel $CSV:still "Inserted, blocks tilted \$<\$ 1 deg"
scripts/record_test.sh $TAG
echo "ALL DONE $(date)"
