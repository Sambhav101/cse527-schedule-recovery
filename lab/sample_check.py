"""Quick look at a model we trained: one grid of its samples next to real images of the same classes.

    python lab/sample_check.py models/cifar10_linear [--per-label 4] [--out figures/sample_cifar10_linear.png]

Rows = class labels 0..9 and then the empty label (unconditional). Same starting noise for every run (seed 0).
Uses the model's own answer key for the schedule, so this is an evaluation tool, not probing.
Works for every output type (epsilon, v, velocity) and both mixings (classic, flow): the sampler turns the
model's output into a clean-image guess using the model's own mixing weights (tested with a perfect model).
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_cifar10, load_mnist  # noqa: E402
from plotting import save_side_by_side_grids  # noqa: E402
from sampler import make_noise, sample  # noqa: E402
from schedules import equivalent_alpha_bar, schedule_coefficients  # noqa: E402
from stolen import load_answer_key, load_stolen_unet  # noqa: E402


def real_images(dataset, per_label):
    images, labels = {"cifar10": load_cifar10, "mnist": load_mnist}[dataset]("test")
    return torch.cat([images[labels == c][:per_label] for c in range(10)])


def main(model, per_label=4, out=None, seed=0):
    key = load_answer_key(model)
    prediction, mixing = key.get("prediction_type", "epsilon"), key.get("mixing", "classic")  # older keys lack these
    unet = load_stolen_unet(model)
    shape = (unet.config.in_channels, unet.config.sample_size, unet.config.sample_size)
    num_steps = key["num_train_timesteps"]
    labels = torch.arange(11).repeat_interleave(per_label)  # 10 classes, then the empty label (10)
    start, steps = make_noise(len(labels), num_steps, seed, image_shape=shape)
    t_labels = torch.arange(num_steps, dtype=torch.float32) * key.get("time_label_scale", 1.0)

    coeffs = None
    if prediction != "epsilon" or mixing != "classic":
        coeffs = schedule_coefficients(key["schedule"], num_steps)
        if not torch.allclose(equivalent_alpha_bar(*coeffs), key["alpha_bar"], atol=1e-6):
            sys.exit("answer key alpha_bar does not match its named schedule; cannot rebuild the mixing weights")

    tic = time.time()
    images = sample(unet, key["alpha_bar"], t_labels, start, steps, class_labels=labels,
                    prediction_type=prediction, coeffs=coeffs)
    print(f"{len(labels)} images, {num_steps} steps: {time.time() - tic:.0f}s; "
          f"pixel range {images.min():.2f} to {images.max():.2f}, RMS {images.pow(2).mean().sqrt():.3f}")

    name = Path(model).name
    dataset = key.get("dataset", "mnist" if shape[0] == 1 else "cifar10")
    out = out or f"figures/sample_{name}.png"
    save_side_by_side_grids({f"{name}: samples\n(rows: classes 0-9, then empty label)": images,
                             f"real {dataset} test images\n(rows: classes 0-9)": real_images(dataset, per_label)},
                            out, nrow=per_label)
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--per-label", type=int, default=4)
    p.add_argument("--out")
    a = p.parse_args()
    main(a.model, a.per_label, a.out)
