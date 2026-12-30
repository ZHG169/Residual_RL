#!/bin/bash
# Test 28: test 10 (r = 0, accurate pi_H, random init) with two changes: gap 1 mm per side instead of 3 mm, exploration noise 0 instead of 0.1.
# Evaluated with the old success rule and the strict one ("still": standing blocks never moved > 1 mm or tilted > 1 deg).
#   nohup scripts/run_test28.sh > runs/test28.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=${STEPS:-200000}
SEEDS=${SEEDS:-10}
NOISE=${NOISE:-0}
SCENE=${SCENE:-v2}
GAP=${GAP:-1}  # mm per side
GAP_M=$(awk "BEGIN{print $GAP/1000}")
TAG=${TAG:-sawyer_${SCENE}_r0_gap${GAP}_n$NOISE}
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
            --tilt-penalty 0.1 --expl-noise $NOISE --lr 3e-4 --action-l2 1.0 --hand-max-speed 0.5 --block-gap $GAP_M \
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
    --panel $CSV:still "Strict: blocks moved \$<\$ 1 mm, tilted \$<\$ 1 deg" --panel $CSV:success "Old rule: blocks moved \$<\$ 2 cm"
echo "ALL DONE $(date)"
