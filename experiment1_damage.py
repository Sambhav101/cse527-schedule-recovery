"""Experiment 1 (damage): same noise, true vs. wrong vs. constant-t schedules."""

import time
from pathlib import Path

import torch

from plotting import save_side_by_side_grids
from sampler import make_noise, sample
from schedules import cosine_alpha_bar, linear_alpha_bar
from stolen import load_stolen_unet


def build_runs(num_steps):
    """Each run = (alpha_bar the sampler uses, t label the model is told)."""
    step_index = torch.arange(num_steps, dtype=torch.float32)
    linear = linear_alpha_bar(num_steps)
    runs = {
        "true (linear)": (linear, step_index),
        "wrong (cosine)": (cosine_alpha_bar(num_steps), step_index),
    }
    for c in (250, 500, 750):
        runs[f"constant t={c}"] = (linear, torch.full((num_steps,), float(c)))
    return runs


def main(num_images=16, num_steps=1000, seed=0, out_dir="figures"):
    unet = load_stolen_unet()
    start_noise, step_noise = make_noise(num_images, num_steps, seed)

    results = {}
    for name, (alpha_bar, t_labels) in build_runs(num_steps).items():
        tic = time.time()
        results[name] = sample(unet, alpha_bar, t_labels, start_noise, step_noise)
        print(f"{name}: {time.time() - tic:.0f}s")

    Path(out_dir).mkdir(exist_ok=True)
    torch.save(results, Path(out_dir) / "exp1_samples.pt")
    save_side_by_side_grids(results, Path(out_dir) / "exp1_damage.png")


if __name__ == "__main__":
    main()
