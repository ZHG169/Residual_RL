#!/bin/bash
# Test 32: test 31 with lambda 0.1 -> 0.3 and 200K -> 500K steps.  The first 200K compare directly with test 31.
#   nohup scripts/run_test32.sh > runs/test32.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=500000 LAMBDA=0.3 TAG=sawyer_v5_r0_gap1_n0_lam0.3_500k exec scripts/run_test31.sh
