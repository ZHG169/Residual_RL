#!/bin/bash
# Test 19: test 18 (no residual cap, critic target limited to [-120, 0]) with action L2 1.0; 300K steps.
# Without the cap, L2 1.0 costs the same per executed push as test 15 (cap 0.3, L2 0.09 = 1.0 * 0.3^2), so the two differ in the cap
# and the target limit only.
# Only Residual RL is trained; Only RL is the L2 1.0 run of test 14 (target not limited), cut at STEPS.
#   nohup scripts/run_test19.sh > runs/test19.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 EXTRA="--target-clip -120 0" STEPS=${STEPS:-300000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
