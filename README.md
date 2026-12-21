# PulseLex: heartbeats as tokens

PulseLex is a lead-agnostic ECG encoder designed to run at the edge. It was built for the IEEE APSCON 2027 Big Idea Pitch, Problem Statement 2 ("AI for Sensing").

## Pipeline

1. **Beat tokenizer** (`src/tokenizer.py`). It detects R-peaks (the main spike of each heartbeat) at 100 Hz and turns each heartbeat into a token. Each token is a 0.7 s window around the beat, plus features describing the time to the previous and next beat (RR intervals).
2. **Encoder** (`src/model.py`):
   - A beat CNN shared by all leads.
   - A lead embedding, so the model knows which lead each beat came from.
   - Attention that fuses whichever 1–12 leads are present.
   - A transformer that adds context from neighbouring beats and their timing.

   It outputs an embedding for each beat and one 128-number embedding for the whole recording.
3. **Self-supervised pretraining** (`src/pretrain.py`). The model learns without labels in two ways. It rebuilds the clean waveforms of masked beats, and it learns to give the same embedding to two noisy versions of a recording (VICReg).
4. **Lightweight task heads on the frozen encoder** (`src/probe.py`):
   - PTB-XL diagnosis.
   - MIT-BIH beat classes.
   - Single-lead AF detection (CinC 2017).
   - Cross-database tests on INCART and SVDB.
   - Patient-specific anomaly detection.
5. **Robustness tests** (`src/robust.py`): noise, fewer leads and gain changes.
6. **Edge deployment** (`src/export_c.py`, `firmware/`):
   - Portable C code with int8 weights.
   - A check that the C output matches PyTorch.
   - A benchmark sketch for the ESP32-WROOM-32E.

## Reproduce

```bash
./download.sh                                   # public PhysioNet datasets
cd src && python3 prep_small.py && python3 prep_big.py ptbxl chapman
cd .. && EP=80 ./queue.sh                       # pretraining, baselines, ablations and evaluation
```
