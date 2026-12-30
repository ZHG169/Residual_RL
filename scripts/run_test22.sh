#!/bin/bash
# Test 22: test 19 with LayerNorm in the critic only (Linear -> LayerNorm -> ReLU); 300K steps.  Reward, L2, limits and actor as in test 19.
#   nohup scripts/run_test22.sh > runs/test22.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 EXTRA="--target-clip -120 0 --critic-layernorm" STEPS=${STEPS:-300000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_ln} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
