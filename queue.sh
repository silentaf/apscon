#!/bin/bash
# Overnight GPU job queue. GPU jobs run back to back; CPU probes run in the background in parallel.
# Run under systemd-inhibit so the laptop does not suspend.
cd "$(dirname "$0")/src"
L=../runs/logs; mkdir -p $L
EP=${EP:-60}

eval_run () {   # embed on GPU (fast), then probes on CPU in background
  python3 embed.py $1 > $L/embed_$1.log 2>&1 && (python3 probe.py $1 > $L/probe_$1.log 2>&1 &)
}

# 1. main model
python3 pretrain.py --size tiny --epochs $EP --name tiny --resume > $L/pretrain_tiny.log 2>&1
eval_run tiny
# 2. supervised baselines (same architecture, from scratch) + fine-tuning
for fr in 1.0 0.1 0.01; do
  python3 supervised.py --frac $fr --seed 0 > $L/sup_scratch_$fr.log 2>&1
  python3 supervised.py --frac $fr --seed 0 --init tiny > $L/sup_ft_$fr.log 2>&1
done
python3 robust.py tiny --sup sup_scratch_tiny_f1.0_s0 > $L/robust_tiny.log 2>&1 &
# 3. random-init lower bound
python3 embed.py random --random > $L/embed_random.log 2>&1 && (python3 probe.py random > $L/probe_random.log 2>&1 &)
# 4. ablations (shorter schedule)
for ab in no_mbm no_vic patch no_leaddrop; do
  python3 pretrain.py --size tiny --epochs $((EP/2)) --name abl_$ab --$ab --resume > $L/pretrain_abl_$ab.log 2>&1
  eval_run abl_$ab
done
python3 pretrain.py --size tiny --epochs $((EP/2)) --name abl_full_half --resume > $L/pretrain_abl_full_half.log 2>&1
eval_run abl_full_half
# 5. larger model
python3 pretrain.py --size small --epochs $EP --name small --resume > $L/pretrain_small.log 2>&1
eval_run small
# 6. extra seeds of the small-label regimes
for s in 1 2; do for fr in 0.1 0.01; do
  python3 supervised.py --frac $fr --seed $s > $L/sup_scratch_${fr}_$s.log 2>&1
  python3 supervised.py --frac $fr --seed $s --init tiny > $L/sup_ft_${fr}_$s.log 2>&1
done; done
wait
echo QUEUE_DONE > $L/QUEUE_DONE
