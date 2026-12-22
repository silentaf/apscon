#!/bin/bash
# Phase 2a: VICReg weight on the K=4 design (current corpus), 40 epochs, validation-selected.
cd "$(dirname "$0")/src"; L=../runs/logs
for w in 0.01 0.15; do
  n=p2_k4_vic$w
  python3 pretrain.py --size tiny --epochs 40 --save_every 10 --name $n --resume --lead_heads 4 --w_vic $w > $L/pretrain_$n.log 2>&1
  (python3 val_eval.py $n > $L/val_$n.log 2>&1 &)
done
until [ $(grep -c '"ep"' ../runs/p2_k4_vic0.15/val.json 2>/dev/null || echo 0) -ge 4 ]; do sleep 30; done
echo DONE > $L/QUEUE7_DONE
