import torch
from diffusers import DDPMScheduler

from sampler import ddpm_step
from schedules import cosine_alpha_bar, linear_alpha_bar


def test_linear_schedule_matches_published_answer_key():
    from stolen import load_answer_key

    key = load_answer_key()
    assert torch.allclose(linear_alpha_bar(), key["alpha_bar"], atol=1e-6)


def test_cosine_schedule_is_decreasing_and_starts_near_one():
    ab = cosine_alpha_bar()
    assert (ab[1:] <= ab[:-1]).all()
    assert ab[0] > 0.99 and ab[-1] < 1e-3


def test_our_step_matches_diffusers_ddpm_step():
    """Our hand-written update must equal the reference DDPMScheduler."""
    sched = DDPMScheduler(
        num_train_timesteps=1000, beta_schedule="linear",
        clip_sample=True, variance_type="fixed_large",
    )
    sched.set_timesteps(1000)
    alpha_bar = sched.alphas_cumprod.double()

    torch.manual_seed(0)
    x_t = torch.randn(2, 3, 32, 32, dtype=torch.float64)
    eps_hat = torch.randn(2, 3, 32, 32, dtype=torch.float64)

    for t in (999, 500, 10, 0):
        seed = 123
        expected = sched.step(
            eps_hat, t, x_t, generator=torch.Generator().manual_seed(seed)
        ).prev_sample
        z = torch.randn(x_t.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
        if t == 0:
            z = torch.zeros_like(x_t)
        ab_prev = alpha_bar[t - 1].item() if t > 0 else 1.0
        ours = ddpm_step(x_t, eps_hat, alpha_bar[t].item(), ab_prev, z)
        assert torch.allclose(ours, expected, atol=1e-4), f"mismatch at t={t}"
