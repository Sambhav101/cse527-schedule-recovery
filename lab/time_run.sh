#!/usr/bin/env bash
# 300 training steps into a throwaway folder, then hours-per-model for several step counts.
# Usage: lab/time_run.sh        (CUDA_VISIBLE_DEVICES=1 lab/time_run.sh to pick a GPU)
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT="$(mktemp -d)/timing"
python train.py linear --dataset "$DATASET" --steps 300 --checkpoint-every 300 --out "$OUT" 2>&1 | tee "$OUT.log" | tail -3
S=$(grep -E '^step 300/' "$OUT.log" | sed -E 's/.* ([0-9.]+)s\/step.*/\1/')
echo "measured $S s/step (includes start-up, so slightly pessimistic)"
python - "$S" <<'PY'
import sys
s = float(sys.argv[1])
print("steps     one model   five models in a row")
for n in (30_000, 50_000, 100_000, 200_000):
    print(f"{n:>7}   {n*s/3600:5.1f} h     {5*n*s/3600:5.1f} h")
PY
rm -rf "$(dirname "$OUT")"
