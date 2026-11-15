import torch

from noising import add_noise
from schedules import cosine_alpha_bar
from stolen import load_answer_key, load_stolen_unet, pick_device, run_model
from train import draw_batch, empty_label, make_unet, save_model, train_step


def tiny_unet():
    torch.manual_seed(0)
    return make_unet(channels=(32, 32, 32)).to(pick_device())


def test_add_noise_per_image_matches_scalar():
    x0, eps = torch.randn(3, 1, 4, 4), torch.randn(3, 1, 4, 4)
    abs_ = torch.tensor([0.2, 0.5, 0.9])
    batched = add_noise(x0, eps, abs_)
    for i, ab in enumerate(abs_.tolist()):
        assert torch.allclose(batched[i], add_noise(x0[i:i + 1], eps[i:i + 1], ab)[0], atol=1e-6)


def test_training_lowers_loss_on_a_fixed_batch():
    unet = tiny_unet()
    opt = torch.optim.Adam(unet.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    images, labels = torch.rand(16, 1, 28, 28) * 2 - 1, torch.randint(10, (16,))
    x0, t, eps, y = draw_batch(images, labels, 16, 1000, 0.1, gen)
    alpha_bar = cosine_alpha_bar()
    losses = [train_step(unet, opt, x0, t, eps, y, alpha_bar) for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]


def test_label_dropout_uses_the_empty_label():
    gen = torch.Generator().manual_seed(0)
    images, labels = torch.zeros(1000, 1, 2, 2), torch.zeros(1000, dtype=torch.long)
    _, _, _, y = draw_batch(images, labels, 1000, 1000, 0.1, gen)
    frac_empty = (y == empty_label()).float().mean().item()
    assert 0.07 < frac_empty < 0.13


def test_saved_model_reloads_as_a_stolen_model(tmp_path):
    unet = tiny_unet()
    alpha_bar = cosine_alpha_bar()
    save_model(unet, "cosine", alpha_bar, tmp_path)

    reloaded = load_stolen_unet(str(tmp_path))
    x = torch.randn(2, 1, 28, 28, device=reloaded.device)
    out = run_model(reloaded, x, 500, class_labels=[3, empty_label()])
    assert out.shape == x.shape

    key = load_answer_key(str(tmp_path))
    assert key["schedule"] == "cosine"
    assert torch.allclose(key["alpha_bar"], alpha_bar)


def test_v_target_converts_back_to_the_clean_image():
    """Training's v target and calibration's v reading must be the same convention."""
    from calibration import implied_x0
    from noising import training_target
    x0, eps = torch.randn(2, 1, 4, 4, dtype=torch.float64), torch.randn(2, 1, 4, 4, dtype=torch.float64)
    for ab in (0.05, 0.5, 0.95):
        x_t = add_noise(x0, eps, ab)
        v = training_target(x0, eps, ab, "v")
        assert torch.allclose(implied_x0(v, x_t, ab, "v"), x0, atol=1e-10)


def test_v_training_lowers_loss_and_records_prediction_type(tmp_path):
    unet = tiny_unet()
    opt = torch.optim.Adam(unet.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    images, labels = torch.rand(16, 1, 28, 28) * 2 - 1, torch.randint(10, (16,))
    x0, t, eps, y = draw_batch(images, labels, 16, 1000, 0.1, gen)
    alpha_bar = cosine_alpha_bar()
    losses = [train_step(unet, opt, x0, t, eps, y, alpha_bar, "v") for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]
    save_model(unet, "cosine", alpha_bar, tmp_path, "v")
    assert load_answer_key(str(tmp_path))["prediction_type"] == "v"
