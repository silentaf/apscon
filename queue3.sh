#!/bin/bash
# Queue 3 (22 Dec): finish what the reboot killed. Ablations (40 ep, same as plan), matched 40-ep control,
# Small at the same 80-ep schedule as Tiny, and seeds 1-2 for all label fractions.
cd "$(dirname "$0")/src"; L=../runs/logs
ev () { python3 embed.py $1 > $L/embed_$1.log 2>&1 && (python3 probe.py $1 > $L/probe_$1.log 2>&1 &) ; }
python3 pretrain.py --size tiny --epochs 40 --name abl_no_mbm --no_mbm --resume >> $L/pretrain_abl_no_mbm.log 2>&1; ev abl_no_mbm
for ab in no_vic patch no_leaddrop; do
  python3 pretrain.py --size tiny --epochs 40 --name abl_$ab --$ab --resume > $L/pretrain_abl_$ab.log 2>&1; ev abl_$ab
done
python3 pretrain.py --size tiny --epochs 40 --name abl_full_half --resume > $L/pretrain_abl_full_half.log 2>&1; ev abl_full_half
for s in 1 2; do for fr in 1.0 0.1 0.01; do
  python3 supervised.py --frac $fr --seed $s > $L/sup_scratch_${fr}_$s.log 2>&1
  python3 supervised.py --frac $fr --seed $s --init tiny > $L/sup_ft_${fr}_$s.log 2>&1
done; done
python3 pretrain.py --size small --epochs 80 --name small --resume > $L/pretrain_small.log 2>&1; ev small
wait; echo DONE > $L/QUEUE3_DONE
