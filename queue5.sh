#!/bin/bash
# Re-run every probe and PTB-XL eval with one head-selection protocol (fold-9, C in 0.01..100).
cd "$(dirname "$0")/src"; L=../runs/logs
for v in tiny random small abl_full_half abl_no_mbm abl_no_vic abl_patch abl_no_leaddrop; do
  python3 probe.py $v > $L/probe5_$v.log 2>&1
done
python3 q_eval.py > $L/q_eval5.log 2>&1
python3 robust.py tiny --sup sup_scratch_tiny_f1.0_s0 > $L/robust5.log 2>&1
echo DONE > $L/QUEUE5_DONE
