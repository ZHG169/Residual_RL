#!/bin/bash
# Test 23: test 21 (training reward x10, critic target limit [-1200, 0]) with LayerNorm in the critic only; 300K steps.
# Test 22 showed that action L2 1.0 at reward x1 leaves room for a y residual of about 0.02 only; x10 leaves about 0.23.
#   nohup scripts/run_test23.sh > runs/test23.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=1.0 RSCALE=10 EXTRA="--target-clip -1200 0 --critic-layernorm" STEPS=${STEPS:-300000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_l2_1.0_qclip_x10_ln} \
    RL=runs/tune/sawyer_v2_r0_badpih12_res0.3_500k/rot_0.0/rl exec scripts/run_test15.sh
