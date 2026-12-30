#!/bin/bash
# Test 21: test 19 with the training reward x10 (the whole Eq. 6); 300K steps.  Between test 19 (x1) and test 20 (x100).
# The step reward at the start is then about -1.2, close to the -1 per step for which RPL / HER use an action L2 of 1.0.
# The critic target limit is in reward units, so it is x10 too: [-1200, 0].  Evaluation returns stay in metres.
#   nohup scripts/run_test21.sh > runs/test21.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 RSCALE=10 EXTRA="--target-clip -1200 0" STEPS=${STEPS:-300000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_x10} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
