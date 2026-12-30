#!/bin/bash
# Test 30: test 29 with two changes: scene v4 (standing blocks cannot slide, only tilt) and lambda 1 instead of 0.1.
# Main measure: noslide_1 = success and the base of each standing block never slid more than 1 mm (tilting is allowed).
#   nohup scripts/run_test30.sh > runs/test30.log 2>&1 &      WAIT_PID=<pid> starts it when that process has ended
cd "$(dirname "$0")/.." || exit 1
if [ -n "$WAIT_PID" ]; then
    echo "waiting for process $WAIT_PID, $(date)"
    tail --pid="$WAIT_PID" -f /dev/null
fi
echo "START $(date)"
STEPS=${STEPS:-200000}
SEEDS=${SEEDS:-10}
NOISE=${NOISE:-0}
SCENE=${SCENE:-v4}
GAP=${GAP:-1}  # mm per side
LAMBDA=${LAMBDA:-1}
GAP_M=$(awk "BEGIN{print $GAP/1000}")
TAG=${TAG:-sawyer_${SCENE}_r0_gap${GAP}_n${NOISE}_lam$LAMBDA}
R=runs/tune/$TAG/rot_0.0
HAND=runs/diagnostics/robot_pih_${SCENE}_gap$GAP.csv
CSV=runs/diagnostics/checkpoints_$TAG.csv
[ -e "$R" ] && { echo "$R already exists"; exit 1; }
pgrep -f "scripts/train.py" > /dev/null && { echo "another training is still running"; exit 1; }
export OMP_NUM_THREADS=1 PYTHONPATH=.:scripts
mkdir -p "$R/logs"
for m in residual rl; do
    for s in $(seq 0 $((SEEDS - 1))); do
        .venv/bin/python scripts/train.py --method $m --seed $s --steps $STEPS --block-rotation 0.0 --no-zero-init \
            --tilt-penalty $LAMBDA --expl-noise $NOISE --lr 3e-4 --action-l2 1.0 --hand-max-speed 0.5 --block-gap $GAP_M \
            --robot sawyer --scene $SCENE --checkpoint-every 10000 --out "$R" > "$R/logs/${m}_$s.log" 2>&1 &
    done
done
wait
n=$(ls $R/*/seed_*/model.zip | wc -l)
[ "$n" -eq $((2 * SEEDS)) ] || { echo "FAILED: only $n of $((2 * SEEDS)) runs finished"; exit 1; }
set -e
.venv/bin/python scripts/eval_robot.py --robots sawyer --scene $SCENE --speeds 0.5 --rotations 0.0 --episodes 100 --gap $GAP_M --out $HAND
.venv/bin/python scripts/eval_checkpoints.py --runs $R --out $CSV
.venv/bin/python scripts/plot_fig2_paper.py --steps $STEPS --smooth 1 --hand $HAND --hand-rot 0.0 --out figures/fig2_paper_style_$TAG.png \
    --panel $CSV:noslide_1 "Blocks did not slide (\$<\$ 1 mm), tilting allowed" --panel $CSV:success "Old rule: blocks moved \$<\$ 2 cm"
echo "ALL DONE $(date)"
