#!/usr/bin/env bash
# Latest progress line of every model's log, plus GPU use.
cd "$(dirname "$0")/.."
for f in logs/lab/*.log; do
  [ -f "$f" ] || continue
  echo "$(basename "$f" .log): $(grep -E '^(step|done|resuming)' "$f" | tail -1)"
done
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
