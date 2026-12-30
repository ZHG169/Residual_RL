#!/bin/bash
# Test 17: back to the paper - no residual cap (scale 1.0, Eq. 5: u = pi_H + pi_theta) and no action L2, for both methods, 500K steps.
# Everything else as in test 14 (bad pi_H, mixed exploration noise, lr 3e-4, lambda 0.3), reward not scaled.
#   nohup scripts/run_test17.sh > runs/test17.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RES=1.0 L2=0 STEPS=${STEPS:-500000} TAG=${TAG:-sawyer_v2_r0_badpih12_nocap_nol2_500k} exec scripts/run_test14.sh
