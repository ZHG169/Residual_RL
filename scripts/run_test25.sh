#!/bin/bash
# Test 25: test 19 (reward x1, L2 1.0, no residual cap, critic target limited, no LayerNorm) with policy_delay 4 instead of 2; 500K steps.
#   nohup scripts/run_test25.sh > runs/test25.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 EXTRA="--target-clip -120 0 --policy-delay 4" STEPS=${STEPS:-500000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_pd4_500k} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
