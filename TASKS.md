# Implementation plan and task file: APSCON 2027 PS2, ECG encoder "PulseLex" (working name)

## Goal and deadline
- Submissions close Thu 24 Dec 2026, and it is now Mon 21 Dec, 16:40. Target: final PDFs ready by 24 Dec, 12:00.
- Run real proof-of-concept experiments on this laptop. Their results feed a 4-page IEEE proposal (plus 1 references page) and a pitch deck of at most 10 slides.
- Every number we report comes from an actual run. Microcontroller latency and energy are labelled as estimates, because we are not testing on hardware.

## What this laptop has (checked today)
- CPU: i7-14650HX, 16 cores / 24 threads. RAM: 22 GB, about 14 GB free (3.3 GB of swap already in use).
- GPU: RTX 5060 Laptop with 8 GB. bf16 and CUDA work with the installed torch 2.11, and triton is installed.
- Disk: only 14 GB free (98% full). This is the main limit.
- Already installed: pdflatex with the IEEEtran template, LibreOffice, wfdb, onnx and onnxruntime. Missing: python-pptx.

## The idea in one paragraph
- Heartbeats are the "words". A detector finds each heartbeat's peak (the R-peak) and cuts every lead into ~0.7 s beat windows (P-QRS-T). The time between beats (RR interval) is added, so the encoder learns an "ECG vocabulary".
- Encoder:
  - A tiny beat CNN is shared across all leads, and a lead-ID embedding tells it which lead it is looking at.
  - Cross-lead attention lets it accept any 1 to 12 leads.
  - A small transformer adds context, with positions given by real beat times and RR intervals.
  - Outputs: one embedding per beat ("words") and one 128-number embedding per recording ("sentence").
- Training without labels:
  - Masked-beat reconstruction: hide some beats and predict them.
  - VICReg invariance: make the embedding stay the same across two distorted views of a recording (real noise from the MIT-BIH Noise Stress Test DB, baseline drift, gain change, different lead subsets, crops).
- On the device: the Tiny model has at most 250k parameters, which is at most 256 KB at 8-bit. It processes one beat at a time as beats arrive and sends a 128-byte embedding instead of the raw ECG.
- Tasks: small heads on frozen embeddings for PTB-XL diagnosis, MIT-BIH beat classes, single-lead AF (CinC 2017), cross-database tests (INCART and SVDB) and per-patient anomaly alerts.

## Datasets (download sizes checked on PhysioNet today)
- Pretraining, labels not used: PTB-XL folds 1–8 (1.84 GB) and Chapman-Ningbo, 45k recordings (2.50 GB).
- Testing on devices never seen in pretraining: MIT-BIH (77 MB), SVDB (55 MB), INCART (591 MB), CinC 2017 AliveCor handheld (99 MB), plus the noise stress test DB (71 MB).
- About 5.2 GB to download. We read directly from the zips, resample everything to 100 Hz in float16 (about 2.2 GB), then delete the zips.

## Using the laptop to the fullest
- GPU:
  - Train in bf16 with torch.compile, falling back to normal mode if compile fails.
  - Keep the whole pretraining set (about 1.6 GB) in GPU memory and do the beat cutting and distortions on the GPU.
  - A job queue runs training jobs back to back, so the GPU never sits idle overnight.
- CPU: use 22 processes for preprocessing and beat detection. Fit the small classifiers on all cores while the GPU trains. Benchmark ONNX Runtime on 1 core as a stand-in for an edge device.
- System: switch the power profile to "performance", stay on AC power and block suspend overnight. Close heavy apps and free up 10 GB or more of disk if you can.

## Task file (saved as /home/aman/Desktop/APSCON/TASKS.md when you say start)
Day 1, Mon 21 Dec (evening):
- [ ] T1 Create the project folders (src, data, runs, results, figures, paper, deck), requirements.txt and README; install python-pptx.
- [ ] T2 Start background downloads first, since they take the longest: small sets, then PTB-XL, then Chapman-Ningbo and INCART.
- [ ] T3 Preprocessing: read from zips, resample to 100 Hz, save arrays and metadata. Labels: PTB-XL classes and folds, AAMI beat classes, CinC 2017 classes.
- [ ] T4 Beat detector: check it against MIT-BIH's annotated beats (target: at least 99% of beats found, with at least 99% of detections correct). If no beats are found, fall back to a fixed 0.8 s window.
- [ ] T5 Encoder in Tiny and Small sizes, training losses and GPU distortions; 5-minute smoke test.
- [ ] T6 By about 23:00, start the overnight queue:
  - Tiny pretraining.
  - Ablations: no masking, no VICReg, fixed-length patches instead of beats, no lead dropout.
  - Small pretraining.
  - Supervised-from-scratch baselines.

Day 2, Tue 22 Dec:
- [ ] T7 Extract beat-level and recording-level embeddings for every downstream set.
- [ ] T8 Small classifiers (logistic regression or an MLP of at most 10k parameters), 3 seeds each:
  - PTB-XL macro-AUROC.
  - MIT-BIH beat classes N/S/V/F, trained and tested on different patients (DS1 → DS2).
  - CinC 2017 F1.
  - INCART and SVDB cross-database tests.
  - Accuracy with 1%, 10% and 100% of the labels, compared with training from scratch.
- [ ] T9 Per-patient anomaly detection: fit a Gaussian to each patient's first 5 minutes of beat embeddings, then measure AUROC on the rest.
- [ ] T10 Robustness:
  - Noise from 24 dB down to 0 dB.
  - Fewer leads: 12, 6, 3 and 1.
  - Gain and drift changes, and a mismatched sampling rate.
  - How stable the embeddings stay (cosine similarity).
- [ ] T11 Edge numbers: parameter and operation counts, ONNX export and 8-bit quantization, accuracy before and after, 1-core latency, peak memory, microcontroller estimates and bandwidth saved.
- [ ] T11b Real test on your ESP32:
  - Convert the Tiny model from PyTorch to an 8-bit TFLite model (via ONNX and onnx2tf).
  - Flash it with TFLite Micro, using esp-tflite-micro (ESP-IDF or Arduino).
  - Measure time per beat and per 10 s window, the RAM and flash it uses, and current draw if you have a USB power meter.
  - Stream a sample of MIT-BIH beats over serial and check the device's embeddings match the PC's.
  - This is not finished until the encoder runs on the board itself.
- [ ] T12 Vocabulary: group the beat embeddings into 64 clusters (k-means), plot a typical beat for each cluster, and check how well the clusters match the beat labels. Add a t-SNE plot.
- [ ] T13 While T8–T11 run, write the paper's introduction, related work and method in IEEEtran.
- [ ] Night 2: extra seeds and a longer Small run on the GPU. Stretch goal: train Tiny to imitate Small (distillation).

Day 3, Wed 23 Dec:
- [ ] T14 Figures: architecture, results by task, robustness curves, accuracy vs. labels, model size vs. AUROC, and the vocabulary beats.
- [ ] T15 Finish the proposal and check every reference online. Two-tier dataset plan:
  - Used in this proof of concept: the 7 databases above.
  - For scale-up: Icentia11k, CODE-15% and MIMIC-IV-ECG.
- [ ] T16 Build the 10-slide deck with speaker notes and export it to PDF with LibreOffice.
- [ ] T17 Check both documents against the 5 judging criteria, and check that every number matches the results files.

Day 4, Thu 24 Dec (morning):
- [ ] T18 Final polish and limit checks (pages, slides). You submit both PDFs through the APSCON Google Form; I can't submit it for you.

## Document outlines
- Proposal sections: Introduction and contributions; Related work (ST-MEM, HeartLang, ECG-FM, ECGFounder, CLOCS, 3KG); Method; Datasets and training; Proof-of-concept results; Deployment, significance and roadmap.
- Deck slides: title; problem and significance; why it is hard; heartbeats as tokens; architecture; training and data; results across tasks; robustness and device transfer; on-device budget; impact, roadmap and ask.

## Risks and fallbacks
- Disk fills up: drop INCART and use only part of Chapman-Ningbo.
- Beat tokens lose to fixed patches in the ablation: report it honestly and switch to a hybrid design.
- Running out of time: the minimum is PTB-XL, MIT-BIH and CinC 2017 results plus 8-bit size and latency. Anything else is marked "planned".

## Needed from you
- Solo entry (confirmed). Still need: your name and affiliation for the author block.
- OK to delete the raw zips after preprocessing? They can be downloaded again.
- Board: ESP32-WROOM-32E. It has 2 cores at 240 MHz, 520 KB of SRAM (about 300 KB free for programs), 4 MB of flash and no PSRAM.
- Toolchain is ready: arduino-cli with the esp32 core 4.0.0 and the Chirale_TensorFlowLite library is already installed, and you are in the dialout group. The board is not plugged in right now, so connect it before T11b.
- Size limit for the Tiny model:
  - At most 250 KB of 8-bit weights, stored in flash.
  - At most about 120 KB of working memory in SRAM.
  - Only operators that TFLite Micro supports: Conv1D (implemented as Conv2D), depthwise conv, fully connected, softmax, add, mul and mean.
  - Small enough that a 12-beat single-lead window runs in under 1 s.
- Code: github.com/silentaf/apscon. It is public and currently empty, and your SSH key can push to it as silentaf.
  - I'll commit after each day's milestone (code, configs, results JSON and figures), not data or checkpoints, and push only when you say so.
  - The link goes in the proposal and on the last slide.
- Results become measured values rather than estimates. Many wearables use ESP32-class chips, which strengthens the on-device criterion.
- Fallback if the board work runs late: report the 1-core PC latency and estimates, and show the ESP32 demo at the March pitch.
- Answered: use the ESP32 for on-board measurement, and use github.com/silentaf/apscon for the code.
