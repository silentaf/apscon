#!/bin/bash
# FINAL: K=4 lead fusion + full extra data, VICReg 0.04, 40 epochs, 3 seeds, checkpoint chosen on validation.
# Seed 0 is the pre-designated hardware model. Test sets are touched only by embed/probe/robust below.
cd "$(dirname "$0")/src"; L=../runs/logs
for s in 0 1 2; do
  n=fin_s$s
  python3 pretrain.py --size tiny --epochs 40 --save_every 10 --name $n --resume --lead_heads 4 --extra --seed $s > $L/pretrain_$n.log 2>&1
  ( python3 val_eval.py $n > $L/val_$n.log 2>&1 && python3 select_ckpt.py $n final_s$s > $L/select_$s.log 2>&1 \
    && python3 embed.py final_s$s > $L/embed_final_s$s.log 2>&1 && python3 probe.py final_s$s > $L/probe_final_s$s.log 2>&1 ) &
done
wait
python3 embed.py x --random --lead_heads 4 > $L/embed_random_k4.log 2>&1 && python3 probe.py random_k4 > $L/probe_random_k4.log 2>&1
for s in 0 1 2; do for fr in 1.0 0.1 0.01; do
  python3 supervised.py --frac $fr --seed $s --lead_heads 4 > $L/supk4_scratch_${fr}_$s.log 2>&1
  python3 supervised.py --frac $fr --seed $s --lead_heads 4 --init final_s$s > $L/supk4_ft_${fr}_$s.log 2>&1
done; done
python3 q_eval.py final_s0 > $L/q_eval_final.log 2>&1
python3 robust.py final_s0 --sup sup_scratch_tiny_k4_f1.0_s0 > $L/robust_final.log 2>&1
python3 vocab.py final_s0 > $L/vocab_final.log 2>&1
echo DONE > $L/QUEUE_FINAL_DONE
