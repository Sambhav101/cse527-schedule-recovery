#!/usr/bin/env bash
# Bundle everything worth taking home into one file: final weights, answer keys, loss curves,
# calibration outputs, logs. Leaves out train_state.pt (optimizer state, ~4x bigger, only for resuming).
# Usage: lab/pack_results.sh   -> lab_results_<date>.tar.gz in the repo root
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="lab_results_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "$OUT" \
  --exclude='train_state.pt' \
  $(ls -d models/cifar10_* logs/lab figures/exp8_* 2>/dev/null)
ls -lh "$OUT"
echo "copy it home:  scp <lab-host>:$(pwd)/$OUT ."
