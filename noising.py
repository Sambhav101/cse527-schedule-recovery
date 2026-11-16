"""The forward process, shared by training and calibration."""

import torch


def as_per_image(value, like):
    """`value` as a tensor that broadcasts against an image batch.

    One number for the whole batch (calibration) or one value per image
    (training, where each image gets its own random t).
    """
    value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    return value.view(-1, 1, 1, 1) if value.ndim == 1 else value


def mix(x0, eps, a, b):
    """a * picture + b * noise. Every schedule (classic or flow) is a choice of a and b."""
    return as_per_image(a, x0) * x0 + as_per_image(b, x0) * eps


def add_noise(x0, eps, ab):
    """Classic mixing: sqrt(ab) * x0 + sqrt(1 - ab) * eps."""
    ab = as_per_image(ab, x0)
    return mix(x0, eps, ab.sqrt(), (1 - ab).sqrt())


def training_target(x0, eps, a, b, prediction_type="epsilon"):
    """What the network is trained to output, given the mixing weights a (picture), b (noise).

    epsilon:  the noise that was added.
    v:        a * eps - b * x0 (Salimans & Ho, 2022; for classic mixing a = sqrt(ab), b = sqrt(1 - ab)).
    velocity: eps - x0, the direction the flow mix moves as s grows (rectified flow).
    """
    if prediction_type == "epsilon":
        return eps
    if prediction_type == "v":
        return as_per_image(a, x0) * eps - as_per_image(b, x0) * x0
    if prediction_type == "velocity":
        return eps - x0
    raise ValueError(prediction_type)
