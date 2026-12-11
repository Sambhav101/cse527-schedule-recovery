"""Experiment 8: calibrate the five CIFAR-10 models we trained (the 'thief' pipeline, no answer key).

Every model gets the full setup search (mixing + label range), then calibration with the empty label.
The label-range-0..1 model also gets the plain test (classic mixing, labels 0..1000), to show how it
fails without the search. Results go to figures/exp8_*.

Usage: python lab/calibrate_all.py [model_dir ...]   (default: the five in models/)
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import experiment2_calibration  # noqa: E402
from train import empty_label  # noqa: E402

DEFAULT_MODELS = ["cifar10_linear", "cifar10_cosine", "cifar10_linear_v", "cifar10_linear_unit",
                  "cifar10_flow_velocity"]


def main(model_dirs):
    for path in model_dirs:
        name = Path(path).name
        runs = [(f"exp8_{name}", True)]
        if name.endswith("_unit"):
            runs.append((f"exp8_{name}_plain", False))
        for prefix, search in runs:
            print(f"=== {prefix} ({'setup search' if search else 'plain test'}) ===", flush=True)
            tic = time.time()
            experiment2_calibration.main(model=str(path), dataset="cifar10", class_label=empty_label(),
                                         prefix=prefix, search_setup=search)
            print(f"{prefix}: {time.time() - tic:.0f}s total", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or [f"models/{n}" for n in DEFAULT_MODELS])
