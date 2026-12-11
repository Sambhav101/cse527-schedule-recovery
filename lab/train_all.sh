#!/usr/bin/env bash
# Train the five CIFAR-10 models. Safe to re-run: every model resumes from its last checkpoint.
#
#   STEPS=50000 lab/train_all.sh                 all five, one after another, default GPU
#   STEPS=50000 lab/train_all.sh 1 3             only models 1 and 3
#   STEPS=50000 GPUS="0 1 2 3" lab/train_all.sh  one model per listed GPU, in parallel
#   STEPS=50000 GPUS="0 0 0 0 0" lab/train_all.sh  processes sharing GPU 0 (measured on an A100: no faster than serial)
#
# Run it inside tmux or `nohup`, so closing the terminal does not kill it.
# Same STEPS for all five models (they are compared with each other).
set -uo pipefail
source "$(dirname "$0")/common.sh"
: "${STEPS:?set STEPS, e.g. STEPS=50000 (decide it from lab/time_run.sh)}"
MODELS="${*:-1 2 3 4 5}"
OUT_ROOT="${OUT_ROOT:-models}"
mkdir -p logs/lab "$OUT_ROOT"

train_one() {  # $1 = model number
  local args name out
  args="$(model_args "$1")" || return 1
  name="$(model_name "$1")"
  out="$OUT_ROOT/$name"
  echo "[$(date +%H:%M:%S)] model $1 -> $out ($args, $STEPS steps)"
  # shellcheck disable=SC2086
  python train.py $args --dataset "$DATASET" --steps "$STEPS" --checkpoint-every 1000 --out "$out" \
    >> "logs/lab/$name.log" 2>&1
  local rc=$?
  echo "[$(date +%H:%M:%S)] model $1 exit code $rc"
  return $rc
}

if [ -z "${GPUS:-}" ]; then
  failed=0
  for m in $MODELS; do train_one "$m" || failed=1; done
  exit $failed
fi

# One worker per listed GPU; model k goes to worker k mod (number of GPUs), each worker runs its models in turn.
read -r -a gpu_list <<< "$GPUS"
read -r -a model_list <<< "$MODELS"
n=${#gpu_list[@]}
pids=()
for ((w = 0; w < n; w++)); do
  (
    rc=0
    for ((k = w; k < ${#model_list[@]}; k += n)); do
      CUDA_VISIBLE_DEVICES="${gpu_list[$w]}" train_one "${model_list[$k]}" || rc=1
    done
    exit $rc
  ) &
  pids+=($!)
done
failed=0
for p in "${pids[@]}"; do wait "$p" || failed=1; done
exit $failed
