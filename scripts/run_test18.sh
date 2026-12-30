#!/bin/bash
# Test 18: test 17 (no residual cap, no action L2) with the critic target limited to [-120, 0]; 300K steps.
# The reward is never positive, so Q <= 0; the worst reward is about -(0.245 m + 0.3 * pi) = -1.19 per step (far workspace corner,
# both blocks flat), so Q >= -1.19 / (1 - 0.99) = -119.  Same rule as HER's [-1 / (1 - gamma), 0].
# Only Residual RL is trained; Only RL is the copy from test 17 (target not limited), cut at STEPS.
#   nohup scripts/run_test18.sh > runs/test18.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=0 EXTRA="--target-clip -120 0" STEPS=${STEPS:-300000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_nol2_qclip} \
    RL=runs/tune/sawyer_v2_r0_badpih12_nocap_nol2_500k/rot_0.0/rl exec scripts/run_test15.sh
