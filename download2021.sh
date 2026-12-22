#!/bin/bash
# PhysioNet Challenge 2021 extra 12-lead sources for pretraining (INCART excluded: it is a test set;
# PTB-XL and Chapman/Ningbo already present).
mkdir -p "$(dirname "$0")/data/raw/cinc2021" && cd "$(dirname "$0")/data/raw/cinc2021"
B=https://physionet.org/files/challenge-2021/1.0.3/training
for s in cpsc_2018 cpsc_2018_extra georgia ptb; do
  wget -q -r -N -c -np -nH --cut-dirs=4 -R "index.html*" -e robots=off "$B/$s/" && echo "OK $s" || echo "FAIL $s"
done
echo ALL_DONE
