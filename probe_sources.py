"""Clean probe images from places other than the CIFAR-10 test set (Q4: does the probe's content matter?).

Every source returns (N, 3, 32, 32) floats in [-1, 1], the shape and range the CIFAR models were trained on.
The model's own samples need a trained model, so they are made in lab/q4_probes.py, not here.
"""

import torch
import torch.nn.functional as F

from data import load_cifar10, load_mnist, load_parquet_images, random_subset

SOURCES = ("cifar10", "cifar100", "mnist", "noise", "gradient")


def to_cifar_shape(images):
    """(N, C, H, W) in [-1, 1] -> (N, 3, 32, 32): grey copied to RGB, resized to 32x32 (bilinear)."""
    if images.shape[1] == 1:
        images = images.expand(-1, 3, -1, -1)
    if images.shape[-2:] != (32, 32):
        images = F.interpolate(images, size=(32, 32), mode="bilinear", align_corners=False)
    return images.clamp(-1, 1)


def noise_images(n, seed=0):
    """Every pixel an independent uniform value: no structure at all."""
    gen = torch.Generator().manual_seed(seed)
    return torch.rand(n, 3, 32, 32, generator=gen) * 2 - 1


def gradient_images(n, seed=0):
    """Smooth colour ramps: per channel a random plane a*x + b*y + c over the image, clipped to [-1, 1]."""
    gen = torch.Generator().manual_seed(seed)
    ramp = torch.linspace(-1, 1, 32)
    y, x = torch.meshgrid(ramp, ramp, indexing="ij")
    a, b = (torch.rand(2, n, 3, 1, 1, generator=gen) * 2 - 1) * 1.5
    c = (torch.rand(n, 3, 1, 1, generator=gen) * 2 - 1) * 0.5
    return (a * x + b * y + c).clamp(-1, 1)


def load_probe_source(source, num_images=64, seed=0):
    """Clean probe images from a named source (see SOURCES)."""
    if source == "cifar10":
        images, labels = load_cifar10("test")
    elif source == "cifar100":
        images, labels = load_parquet_images("uoft-cs/cifar100", "cifar100/test-00000-of-00001.parquet", "img",
                                             label_column="fine_label")
    elif source == "mnist":
        images, labels = load_mnist("test")
    elif source == "noise":
        return noise_images(num_images, seed)
    elif source == "gradient":
        return gradient_images(num_images, seed)
    else:
        raise ValueError(f"unknown probe source {source!r}; choose from {SOURCES}")
    return to_cifar_shape(random_subset(images, labels, num_images, seed=seed)[0])
