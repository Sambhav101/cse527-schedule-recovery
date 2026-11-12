"""Schedule-agnostic DDPM sampler.

The schedule enters in two separate places, passed in separately:
  - alpha_bar_per_step: how much noise the SAMPLER believes is present (arithmetic)
  - t_label_per_step:   which time value the MODEL is told (its input)
"""

import torch

from stolen import run_model


def ddpm_step(x_t, eps_hat, ab_t, ab_prev, z, clip=True):
    """One reverse step. Pure math, no model, so it can be unit-tested.

    ab_t / ab_prev are alpha_bar at this step and the next-less-noisy step.
    z is fresh Gaussian noise (pass zeros on the final step).
    """
    alpha_t = ab_t / ab_prev
    beta_t = 1 - alpha_t

    # 2. guess the clean image, clip to valid range
    x0_hat = (x_t - (1 - ab_t) ** 0.5 * eps_hat) / ab_t**0.5
    if clip:
        x0_hat = x0_hat.clamp(-1, 1)

    # 3. weighted blend of the clean guess and the current image
    w_x0 = ab_prev**0.5 * beta_t / (1 - ab_t)
    w_xt = alpha_t**0.5 * (1 - ab_prev) / (1 - ab_t)
    mean = w_x0 * x0_hat + w_xt * x_t

    # 4. add back a little fresh noise ("fixed_large" variance = beta_t)
    return mean + beta_t**0.5 * z


def make_noise(num_images, num_steps, seed, image_shape=(3, 32, 32)):
    """Starting noise plus all per-step noise, drawn once on CPU.

    Drawing everything up front means every run in an experiment sees the
    exact same randomness, so differences come only from the schedule.
    """
    gen = torch.Generator().manual_seed(seed)
    start = torch.randn(num_images, *image_shape, generator=gen)
    per_step = torch.randn(num_steps, num_images, *image_shape, generator=gen)
    return start, per_step


@torch.no_grad()
def sample(unet, alpha_bar_per_step, t_label_per_step, start_noise, step_noise, clip=True,
           on_step=None, class_labels=None):
    """Run the full reverse process from pure noise down to an image.

    on_step (optional): called as on_step(i, x_t, eps_hat) at every step,
    for diagnostics. Does not change the result.
    class_labels (optional): one label per image, for conditional models.
    """
    device = unet.device
    num_steps = len(alpha_bar_per_step)
    alpha_bar = alpha_bar_per_step.double()  # float64 for the arithmetic
    x = start_noise.to(device)

    for i in reversed(range(num_steps)):
        ab_t = alpha_bar[i].item()
        ab_prev = alpha_bar[i - 1].item() if i > 0 else 1.0
        eps_hat = run_model(unet, x, t_label_per_step[i], class_labels)
        if on_step is not None:
            on_step(i, x, eps_hat)
        z = step_noise[i].to(device) if i > 0 else torch.zeros_like(x)
        x = ddpm_step(x, eps_hat, ab_t, ab_prev, z, clip=clip)

    return x.cpu()
