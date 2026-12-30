#!/bin/bash
# Test 24: test 23 (reward x10, critic LayerNorm) with policy_delay 4 instead of 2; 300K steps.
# As in TD3, the target networks are updated together with the actor, so they also move half as often.
#   nohup scripts/run_test24.sh > runs/test24.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 RSCALE=10 EXTRA="--target-clip -1200 0 --critic-layernorm --policy-delay 4" STEPS=${STEPS:-300000} \
    TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_x10_ln_pd4} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
