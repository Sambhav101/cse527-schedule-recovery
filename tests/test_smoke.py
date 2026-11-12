import torch

from stolen import load_answer_key, load_stolen_unet, run_model


def test_model_runs_and_returns_image_shaped_output():
    unet = load_stolen_unet()
    x = torch.randn(2, 3, 32, 32, device=unet.device)
    out = run_model(unet, x, 500)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_answer_key_is_a_decreasing_schedule():
    key = load_answer_key()
    alpha_bar = key["alpha_bar"]
    assert len(alpha_bar) == key["num_train_timesteps"]
    assert (alpha_bar[1:] < alpha_bar[:-1]).all()
