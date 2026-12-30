#!/bin/bash
# Test 20: test 19 with the training reward in centimetres (x100, the whole Eq. 6, so distance against tilt keeps its ratio); 300K steps.
# Action L2 stays 1.0, i.e. 100 times cheaper against the reward than in test 19 (test 16 scaled both and changed nothing).
# The critic target limit is in reward units, so it is x100 too: [-12000, 0].  Evaluation returns stay in metres.
# Only Residual RL is trained; Only RL is the same copy as in test 19 (reward in metres).
#   nohup scripts/run_test20.sh > runs/test20.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 RSCALE=100 EXTRA="--target-clip -12000 0" STEPS=${STEPS:-300000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_cm} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
