#!/bin/bash
# Short test 16: test 15 with the training reward x100 (metres -> centimetres).  The action L2 goes x100 too (0.09 -> 9),
# so the reward / L2 ratio is unchanged and only the size of the numbers the critic has to fit differs.
# Only RL is again the copy from the 500K run (reward not scaled).
#   nohup scripts/run_test16.sh > runs/test16.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
RSCALE=100 L2=9 TAG=${TAG:-sawyer_v2_r0_badpih12_res0.3_rs100_l2_9} exec scripts/run_test15.sh
