"""The forward process, shared by training and calibration."""

import torch


def add_noise(x0, eps, ab):
    """sqrt(ab) * x0 + sqrt(1 - ab) * eps.

    `ab` is one number for the whole batch (calibration) or one value per
    image (training, where each image gets its own random t).
    """
    ab = torch.as_tensor(ab, dtype=x0.dtype, device=x0.device)
    if ab.ndim == 1:
        ab = ab.view(-1, 1, 1, 1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * eps
