#!/bin/bash
# First run of gru_loop_eigen.py on the pilot checkpoints (written 2026-11-26).
# Run from the repo root:   bash scripts/run_gru_loop_eigen_pilot.sh
#
# The five stateful checkpoints and windowed h80, on one dev-clean file, at
# mu-law 2 and 3 bits and Jayant 2 bits: 18 runs. Each run prints its summary
# and writes it to results/logs/gru_loop_eigen_<checkpoint>_<quantizer><bits>.log;
# the figures go to results/gru_loop_eigen/<checkpoint>/.
# Needs scripts/src/gru_jacobian.py and codec_settings.py 69cd9ff2dba7 or later
# (the one with V for "gru").
set -u
WAV=data/wav8k/dev-clean/84/121123/84-121123-0000.wav
mkdir -p results/logs
for CK in pilot_stateful_dirty_h16 pilot_stateful_dirty_h32 pilot_stateful_dirty_h48 pilot_stateful_dirty_h64 pilot_stateful_dirty_h80 pilot_windowed_dirty_h80; do
    for SETTING in "mulaw 2" "mulaw 3" "jayant 2"; do
        set -- $SETTING
        echo "=================== $CK $1 $2 bits"
        python3 scripts/src/gru_loop_eigen.py --model results/gru/$CK/best.pt --wav $WAV --quantizer $1 --bits $2 2>&1 | tee results/logs/gru_loop_eigen_${CK}_$1$2.log
    done
done
