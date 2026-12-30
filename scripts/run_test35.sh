#!/bin/bash
# Test 35: test 34 with one change: gap 1 -> 3 mm per side (exploration noise 0.1 is about 1 mm per step).  200K steps;
# compare with the first 200K of test 34.
#   nohup scripts/run_test35.sh > runs/test35.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=200000 NOISE=0.1 LAMBDA=0.1 GAP=3 exec scripts/run_test31.sh
