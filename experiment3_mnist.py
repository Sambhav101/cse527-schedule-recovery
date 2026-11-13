"""Experiment 3 (MNIST models we trained with known schedules).

Part A: sample grids, each model with its own and with the other's schedule.
Part B: calibrate both models (probes = MNIST test images, empty label).
"""

import time
from pathlib import Path

import torch

import experiment2_calibration
from plotting import save_side_by_side_grids
from sampler import make_noise, sample
from schedules import cosine_alpha_bar, linear_alpha_bar
from stolen import load_stolen_unet
from train import empty_label

MODELS = {"linear": "models/mnist_linear", "cosine": "models/mnist_cosine"}


def sample_grids(per_label=8, num_steps=1000, seed=0, out_path="figures/exp3_mnist_samples.png"):
    """Rows = labels 0..9 then the empty label; same noise in every panel."""
    schedules = {"linear": linear_alpha_bar(num_steps), "cosine": cosine_alpha_bar(num_steps)}
    labels = torch.arange(11).repeat_interleave(per_label)
    start, steps = make_noise(len(labels), num_steps, seed, image_shape=(1, 28, 28))
    t_labels = torch.arange(num_steps, dtype=torch.float32)

    panels = {}
    for model_name, path in MODELS.items():
        unet = load_stolen_unet(path)
        for sched_name, ab in schedules.items():
            tic = time.time()
            title = f"{model_name} model, {sched_name} schedule" + ("" if model_name == sched_name else " (WRONG)")
            panels[title] = sample(unet, ab, t_labels, start, steps, class_labels=labels)
            print(f"{title}: {time.time() - tic:.0f}s", flush=True)

    order = [k for k in panels if "WRONG" not in k] + [k for k in panels if "WRONG" in k]
    save_side_by_side_grids({k: panels[k] for k in order}, out_path, nrow=per_label)
    torch.save(panels, Path(out_path).with_suffix(".pt"))


def calibrate_both():
    for name, path in MODELS.items():
        print(f"--- calibrating {name} model ---", flush=True)
        experiment2_calibration.main(model=path, dataset="mnist", class_label=empty_label(),
                                     prefix=f"exp3_calib_{name}")


if __name__ == "__main__":
    sample_grids()
    calibrate_both()
