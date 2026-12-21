#!/bin/bash
# Downloads public PhysioNet datasets (resumable). Small ones first.
cd "$(dirname "$0")/data/raw"
B=https://physionet.org/static/published-projects
dl(){ curl -sSL -C - --retry 5 -o "$1" "$2" && echo "OK $1" || echo "FAIL $1"; }
dl mitdb.zip   $B/mitdb/mit-bih-arrhythmia-database-1.0.0.zip &
dl nstdb.zip   $B/nstdb/mit-bih-noise-stress-test-database-1.0.0.zip &
dl svdb.zip    $B/svdb/mit-bih-supraventricular-arrhythmia-database-1.0.0.zip &
dl cinc2017.zip https://physionet.org/files/challenge-2017/1.0.0/training2017.zip &

dl ptbxl.zip   $B/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip &
dl chapman.zip $B/ecg-arrhythmia/a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0.zip &
dl incart.zip  $B/incartdb/st-petersburg-incart-12-lead-arrhythmia-database-1.0.0.zip &

wait; echo ALL_DONE
