"""Noise schedules, all expressed as alpha_bar per step (index 0 = least noise)."""

import math

import torch


def linear_alpha_bar(num_steps=1000, beta_start=1e-4, beta_end=0.02):
    """DDPM linear schedule: beta goes from 1/10000 to 1/50 in equal steps."""
    betas = torch.linspace(beta_start, beta_end, num_steps, dtype=torch.float64)
    return torch.cumprod(1 - betas, dim=0).float()


def cosine_alpha_bar(num_steps=1000, s=0.008, max_beta=0.999):
    """Nichol & Dhariwal 2021 cosine schedule (offset s = 1/125, beta capped)."""

    def f(u):
        return math.cos((u + s) / (1 + s) * math.pi / 2) ** 2

    betas = [
        min(1 - f((i + 1) / num_steps) / f(i / num_steps), max_beta)
        for i in range(num_steps)
    ]
    betas = torch.tensor(betas, dtype=torch.float64)
    return torch.cumprod(1 - betas, dim=0).float()


def classic_coefficients(alpha_bar):
    """Classic (variance-preserving) mixing: picture weight sqrt(ab), noise weight sqrt(1 - ab)."""
    alpha_bar = alpha_bar.double()
    return alpha_bar.sqrt().float(), (1 - alpha_bar).sqrt().float()


def flow_coefficients(num_steps=1000, shift=1.0):
    """Rectified-flow mixing: picture weight 1 - s, noise weight s.

    s goes evenly from 1/num_steps (step 0) to 1 (last step, pure noise).
    `shift` > 1 spends more steps at high noise (the SD3-style shift
    s -> shift*s / (1 + (shift - 1)*s)); shift = 1 leaves s unchanged.
    """
    s = torch.arange(1, num_steps + 1, dtype=torch.float64) / num_steps
    s = shift * s / (1 + (shift - 1) * s)
    return (1 - s).float(), s.float()


def equivalent_alpha_bar(a, b):
    """The classic alpha_bar with the same picture-to-noise ratio: a^2 / (a^2 + b^2).

    Dividing a*x0 + b*eps by sqrt(a^2 + b^2) gives exactly a classic mix with this alpha_bar.
    """
    a, b = a.double(), b.double()
    return (a ** 2 / (a ** 2 + b ** 2)).float()


def coefficients_from_alpha_bar(alpha_bar, mixing="classic"):
    """(picture weight, noise weight) per step for a given classic-equivalent alpha_bar table, in a known mixing.

    Inverse of equivalent_alpha_bar. Classic: sqrt(ab), sqrt(1 - ab). Flow: a + b = 1 with a / b = sqrt(ab / (1 - ab)).
    This is how a recovered (or deliberately wrong) table is handed to a model that is not plain classic.
    """
    if mixing == "classic":
        return classic_coefficients(alpha_bar)
    if mixing != "flow":
        raise ValueError(f"unknown mixing {mixing!r}")
    ab = alpha_bar.double()
    b = 1 / (1 + (ab / (1 - ab)).sqrt())  # ab = 1 -> b = 0, ab = 0 -> b = 1
    return (1 - b).float(), b.float()


CLASSIC_SCHEDULES = {"linear": linear_alpha_bar, "cosine": cosine_alpha_bar}


def schedule_coefficients(name, num_steps=1000):
    """(picture weight, noise weight) per step for a named schedule."""
    if name == "flow":
        return flow_coefficients(num_steps)
    return classic_coefficients(CLASSIC_SCHEDULES[name](num_steps))
