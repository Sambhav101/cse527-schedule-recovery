"""The forward process, shared by training and calibration."""

import torch


def as_per_image(ab, like):
    """`ab` as a tensor that broadcasts against an image batch.

    `ab` is one number for the whole batch (calibration) or one value per
    image (training, where each image gets its own random t).
    """
    ab = torch.as_tensor(ab, dtype=like.dtype, device=like.device)
    return ab.view(-1, 1, 1, 1) if ab.ndim == 1 else ab


def add_noise(x0, eps, ab):
    """sqrt(ab) * x0 + sqrt(1 - ab) * eps."""
    ab = as_per_image(ab, x0)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps


def training_target(x0, eps, ab, prediction_type="epsilon"):
    """What the network is trained to output.

    epsilon: the noise that was added.
    v:       sqrt(ab) * eps - sqrt(1 - ab) * x0  (Salimans & Ho, 2022).
    The v target is a mix: mostly noise when the image is nearly clean,
    mostly (minus) the image when it is nearly all noise.
    """
    if prediction_type == "epsilon":
        return eps
    if prediction_type == "v":
        ab = as_per_image(ab, x0)
        return ab.sqrt() * eps - (1 - ab).sqrt() * x0
    raise ValueError(prediction_type)
