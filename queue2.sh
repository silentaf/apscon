#!/bin/bash
# Second queue: after the ablations, swap the old-recipe Small run for the v2 recipe
# (VICReg views share the lead subset, milder gain) at Tiny and Small size.
cd "$(dirname "$0")/src"; L=../runs/logs
until [ -f ../runs/emb_abl_full_half.pkl ]; do sleep 30; done
for i in $(seq 120); do pkill -f "pretrain.py --size small --epochs" && break; sleep 5; done
sleep 10
python3 pretrain.py --size tiny --epochs 80 --name tiny_v2 --same_leads --gain 0.05 --resume > $L/pretrain_tiny_v2.log 2>&1
python3 embed.py tiny_v2 > $L/embed_tiny_v2.log 2>&1 && python3 probe.py tiny_v2 > $L/probe_tiny_v2.log 2>&1
python3 robust.py tiny_v2 --sup sup_scratch_tiny_f1.0_s0 > $L/robust_tiny_v2.log 2>&1 &
for fr in 0.1 0.01; do for s in 0 1 2; do
  python3 supervised.py --frac $fr --seed $s --init tiny_v2 > $L/sup_ft_v2_${fr}_$s.log 2>&1
done; done
python3 pretrain.py --size small --epochs 60 --name small_v2 --same_leads --gain 0.05 --resume > $L/pretrain_small_v2.log 2>&1
python3 embed.py small_v2 > $L/embed_small_v2.log 2>&1 && python3 probe.py small_v2 > $L/probe_small_v2.log 2>&1
wait; echo DONE > $L/QUEUE2_DONE
