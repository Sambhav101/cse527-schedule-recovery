#!/usr/bin/env bash
# One-time setup on the lab machine: venv, packages, dataset, tests.
# Usage: lab/setup.sh        (PYTHON=python3.11 lab/setup.sh to pick an interpreter)
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${VENV:-.venv-lab}"
PYTHON="${PYTHON:-python3}"

"$PYTHON" -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q -r requirements.txt

echo "--- GPU check ---"
python - <<'PY'
import torch
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA NOT AVAILABLE: torch cannot see the GPU. Fix this before training "
                     "(wrong torch wheel for the driver? see nvidia-smi 'CUDA Version').")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"gpu {i}: {p.name}, {p.total_memory / 2**30:.0f} GiB")
PY

echo "--- datasets (needs internet once; cached in data/) ---"
python -c "
from data import load_cifar10
for split in ('train', 'test'):
    x, y = load_cifar10(split); print('cifar10', split, tuple(x.shape))
"

echo "--- tests ---"
python -m pytest -q 2>&1 | tail -3
echo "setup OK"
