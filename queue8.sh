#!/bin/bash
# Phase 3: K=4 lead fusion + extra CinC-2021 pretraining data, validation-selected.
cd "$(dirname "$0")/src"; L=../runs/logs
n=p3_k4_extra
python3 pretrain.py --size tiny --epochs 40 --save_every 10 --name $n --resume --lead_heads 4 --extra > $L/pretrain_$n.log 2>&1
python3 val_eval.py $n > $L/val_$n.log 2>&1
echo DONE > $L/QUEUE8_DONE
