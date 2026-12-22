#!/bin/bash
# After queue3: rerun PTB-XL evals that share the GPU with consistent (fold-9-selected) heads.
cd "$(dirname "$0")/src"; L=../runs/logs
until [ -f $L/QUEUE3_DONE ]; do sleep 30; done
python3 q_eval.py > $L/q_eval_v2.log 2>&1
python3 robust.py tiny --sup sup_scratch_tiny_f1.0_s0 > $L/robust_tiny_v2.log 2>&1
echo DONE > $L/QUEUE4_DONE
