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

## Results (final model, frozen encoder, mean ± sd over 3 pretraining seeds)

| Task | Metric | Untrained copy | PulseLex |
|---|---|---|---|
| PTB-XL 5-class diagnosis | macro-AUROC | 0.711 | 0.886 ± 0.001 |
| PTB-XL, 1% of labels | macro-AUROC | 0.581 | 0.802 ± 0.010 |
| MIT-BIH beat classes, inter-patient | macro-F1 | 0.376 | 0.550 ± 0.013 |
| INCART beat classes, cross-database | macro-F1 | 0.311 | 0.655 ± 0.047 |
| SVDB beat classes, cross-database | macro-F1 | 0.557 | 0.556 ± 0.019 |
| CinC 2017 AF, single lead | F1 (N/AF/O) | 0.513 | 0.703 ± 0.037 |
| MIT-BIH anomaly, no labels | AUROC | 0.783 | 0.840 ± 0.003 |

On an ESP32-WROOM-32E (measured, `results/esp32_final_s0.txt`): 281k parameters, 303 KB int8 weights, 46.9 ms per new beat plus a 103.4 ms context update (about 19% of one core at 75 bpm), and an on-device embedding with 0.99998 cosine similarity to PyTorch. All numbers in the paper are generated from `results/` by `src/make_numbers.py` and `src/make_tex.py`.

## Reproduce

```bash
./download.sh                                   # public PhysioNet datasets
./download2021.sh                               # extra pretraining data (PhysioNet Challenge 2021; INCART excluded)
cd src && python3 prep_small.py && python3 prep_big.py ptbxl chapman && python3 prep_2021.py && cd ..
./queue_final.sh                                # 3 seeds: pretrain, select checkpoint on validation, probes, baselines, robustness
cd src && python3 make_numbers.py && python3 make_tex.py && cd ../paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`queue.sh` to `queue8.sh` are the earlier development runs (initial model, ablations, lead-fusion and loss-weight tests); the final model is selected using validation data only.

Paper: `paper/main.pdf`. Pitch deck: `deck/PulseLex_pitch.pdf`.
