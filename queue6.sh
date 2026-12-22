#!/bin/bash
# Phase 1: architecture comparison on the current corpus, validation-selected epochs.
cd "$(dirname "$0")/src"; L=../runs/logs
run () {  # name, args...
  n=$1; shift
  python3 pretrain.py --size tiny --epochs 60 --save_every 10 --name $n --resume "$@" > $L/pretrain_$n.log 2>&1
  (python3 val_eval.py $n > $L/val_$n.log 2>&1 &)
}
run p1_k1 --lead_heads 1
run p1_k4 --lead_heads 4
until [ -f ../runs/p1_k4/val.json ] && [ $(grep -c '"ep"' ../runs/p1_k4/val.json) -ge 6 ]; do sleep 30; done
echo DONE > $L/QUEUE6_DONE
