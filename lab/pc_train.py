"""Cross-platform (Windows/Linux/Mac) runner for the five CIFAR-10 models. No bash needed.

    python lab/pc_train.py time                       # 300 steps, prints s/step and hours per model
    python lab/pc_train.py train --steps 30000        # all five, one after another, resumable
    python lab/pc_train.py train --steps 30000 --models 3 4
    python lab/pc_train.py pack                       # one .tar.gz of weights, answer keys, loss, figures, logs

Run the same command again after any interruption: each model resumes from its last checkpoint.
Logs: logs/lab/<model>.log. Models: models/<model>/ (both under --work-dir, default the repo root).
"""

import argparse
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {  # number -> (folder suffix, train.py arguments)
    1: ("linear", ["linear"]),
    2: ("cosine", ["cosine"]),
    3: ("linear_v", ["linear", "--prediction", "v"]),
    4: ("linear_unit", ["linear", "--time", "unit"]),
    5: ("flow_velocity", ["flow", "--prediction", "velocity"]),
}


def run_train(args, dataset, steps, out, checkpoint_every, log_path=None):
    cmd = [sys.executable, "-u", "train.py", *args, "--dataset", dataset, "--steps", str(steps),
           "--checkpoint-every", str(checkpoint_every), "--out", str(out)]
    if log_path is None:
        return subprocess.run(cmd, cwd=ROOT).returncode
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as log:
        return subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode


def timing(dataset):
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "timing.log"
        rc = run_train(["linear"], dataset, 300, Path(tmp) / "m", 300, log)
        text = log.read_text()
    print("\n".join(text.splitlines()[-3:]))
    match = re.findall(r"step 300/300.* ([0-9.]+)s/step", text)
    if rc != 0 or not match:
        sys.exit("timing run failed, see the output above")
    s = float(match[-1])
    print(f"\nmeasured {s} s/step (includes start-up, slightly pessimistic)\nsteps     one model   five in a row")
    for n in (10_000, 30_000, 50_000, 100_000):
        print(f"{n:>7}   {n * s / 3600:5.1f} h     {5 * n * s / 3600:5.1f} h")


def train(dataset, steps, models, work_dir):
    failed = []
    for m in models:
        suffix, args = MODELS[m]
        name = f"{dataset}_{suffix}"
        print(f"[{time.strftime('%H:%M:%S')}] model {m}: {name}, {steps} steps", flush=True)
        rc = run_train(args, dataset, steps, work_dir / "models" / name, 1000,
                       work_dir / "logs" / "lab" / f"{name}.log")
        print(f"[{time.strftime('%H:%M:%S')}] model {m} exit code {rc}", flush=True)
        if rc != 0:
            failed.append(m)
    if failed:
        sys.exit(f"models failed: {failed} (see logs/lab/); re-run the same command to resume")


def pack(work_dir):
    """Everything worth taking home; leaves out train_state.pt (optimizer state, only for resuming)."""
    out = ROOT / time.strftime("lab_results_%Y%m%d_%H%M.tar.gz")
    paths = [*sorted((work_dir / "models").glob("cifar10_*")), work_dir / "logs" / "lab",
             *sorted((ROOT / "figures").glob("exp8_*"))]
    with tarfile.open(out, "w:gz") as tar:
        for path in paths:
            if path.exists():
                tar.add(path, arcname=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.name,
                        filter=lambda i: None if i.name.endswith("train_state.pt") else i)
    print(f"{out}  ({out.stat().st_size / 2**20:.0f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["time", "train", "pack"])
    p.add_argument("--steps", type=int)
    p.add_argument("--models", type=int, nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist"])
    p.add_argument("--work-dir", type=Path, default=ROOT, help="where models/ and logs/ go (default: repo root)")
    a = p.parse_args()
    if a.command == "time":
        timing(a.dataset)
    elif a.command == "pack":
        pack(a.work_dir.resolve())
    else:
        if not a.steps:
            sys.exit("--steps is required")
        train(a.dataset, a.steps, a.models, a.work_dir.resolve())
