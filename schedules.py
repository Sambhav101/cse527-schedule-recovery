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
