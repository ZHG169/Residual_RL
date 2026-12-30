#!/bin/bash
# Test 34: test 31 with exploration noise 0 -> 0.1 (Algorithm 1 has N_t; 0.1 is rlkit's TD3 example) and 200K -> 500K steps.
# The first 200K compare directly with test 31.
#   nohup scripts/run_test34.sh > runs/test34.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=500000 NOISE=0.1 LAMBDA=0.1 TAG=sawyer_v5_r0_gap1_n0.1_lam0.1_500k exec scripts/run_test31.sh
