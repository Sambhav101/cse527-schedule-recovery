from types import SimpleNamespace

import pytest
import torch
from diffusers import DDPMScheduler

from noising import training_target
from sampler import ddpm_step, make_noise, sample
from schedules import (coefficients_from_alpha_bar, cosine_alpha_bar, equivalent_alpha_bar, linear_alpha_bar,
                       schedule_coefficients)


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


# --- models that do not output plain noise (v, velocity) ---------------------------------------------

class _OracleUnet:
    """A perfect model for ONE known clean image: it knows x0, so it returns the exact training target."""

    device = torch.device("cpu")

    def __init__(self, x0, coeffs, prediction_type):
        self.x0, self.coeffs, self.prediction_type = x0, coeffs, prediction_type
        self.inputs = {}

    def __call__(self, x, t, class_labels=None):
        i = int(t[0].item())
        a, b = float(self.coeffs[0][i]), float(self.coeffs[1][i])
        self.inputs[i] = x.clone()
        eps = (x - a * self.x0) / b
        return SimpleNamespace(sample=training_target(self.x0, eps, a, b, self.prediction_type))


def _run_oracle(schedule, prediction_type, num_steps=50):
    coeffs = schedule_coefficients(schedule, num_steps)
    ab = equivalent_alpha_bar(*coeffs)
    x0 = (torch.rand(1, 1, 8, 8, generator=torch.Generator().manual_seed(1)) * 1.6 - 0.8).expand(400, 1, 8, 8)
    unet = _OracleUnet(x0, coeffs, prediction_type)
    start, steps = make_noise(400, num_steps, 0, image_shape=(1, 8, 8))
    out = sample(unet, ab, torch.arange(num_steps, dtype=torch.float32), start, steps,
                 prediction_type=prediction_type, coeffs=coeffs)
    return out, x0, unet, coeffs, ab, start, steps


@pytest.mark.parametrize("schedule,prediction_type", [("cosine", "v"), ("linear", "v"), ("flow", "velocity"),
                                                       ("cosine", "epsilon")])
def test_oracle_model_gives_back_its_image_and_sees_its_own_scale(schedule, prediction_type):
    """With a perfect model the sampler must return x0 and, at every step, show the model the reference
    trajectory (ddpm_step given the TRUE x0) multiplied by n = sqrt(a^2 + b^2): the image in the model's scale."""
    out, x0, unet, coeffs, ab, start, steps = _run_oracle(schedule, prediction_type)
    assert torch.allclose(out, x0, atol=1e-4)

    abd, x = ab.double(), start
    for i in reversed(range(len(ab))):
        a, b = float(coeffs[0][i]), float(coeffs[1][i])
        assert torch.allclose(unet.inputs[i], x * (a * a + b * b) ** 0.5, atol=1e-4), (schedule, i)
        z = steps[i] if i > 0 else torch.zeros_like(x)
        x = ddpm_step(x, None, abd[i].item(), abd[i - 1].item() if i > 0 else 1.0, z, x0_hat=x0)


def test_non_noise_model_without_coeffs_is_refused():
    with pytest.raises(ValueError):
        sample(None, torch.ones(2), torch.zeros(2), torch.zeros(1), torch.zeros(2, 1), prediction_type="v")


def test_unsupported_output_and_mixing_combinations_are_refused():
    flow = schedule_coefficients("flow", 10)
    for prediction_type in ("epsilon", "v"):
        with pytest.raises(ValueError):
            sample(None, torch.ones(10), torch.zeros(10), torch.zeros(1), torch.zeros(10, 1),
                   prediction_type=prediction_type, coeffs=flow)


@pytest.mark.parametrize("schedule", ["linear", "cosine", "flow"])
def test_coefficients_from_alpha_bar_inverts_equivalent_alpha_bar(schedule):
    a, b = schedule_coefficients(schedule, 100)
    a2, b2 = coefficients_from_alpha_bar(equivalent_alpha_bar(a, b), "flow" if schedule == "flow" else "classic")
    assert torch.allclose(a2, a, atol=1e-5) and torch.allclose(b2, b, atol=1e-5)


def test_flow_model_sampled_with_a_table_gives_back_its_image():
    """The table path used for Q7: the flow weights are rebuilt from alpha_bar alone and the oracle still lands on x0.
    A tilted table (not the true one) must also run: the oracle is told the same weights the sampler derives."""
    num_steps = 50
    true_a, true_b = schedule_coefficients("flow", num_steps)
    x0 = (torch.rand(1, 1, 8, 8, generator=torch.Generator().manual_seed(1)) * 1.6 - 0.8).expand(200, 1, 8, 8)
    start, steps = make_noise(200, num_steps, 0, image_shape=(1, 8, 8))
    for ab in (equivalent_alpha_bar(true_a, true_b), cosine_alpha_bar(num_steps)):
        coeffs = coefficients_from_alpha_bar(ab, "flow")
        assert torch.allclose(equivalent_alpha_bar(*coeffs), ab, atol=1e-6)
        out = sample(_OracleUnet(x0, coeffs, "velocity"), ab, torch.arange(num_steps, dtype=torch.float32),
                     start, steps, prediction_type="velocity", coeffs=coeffs)
        assert torch.allclose(out, x0, atol=1e-3)
