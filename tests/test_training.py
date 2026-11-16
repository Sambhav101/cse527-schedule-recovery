import torch

from noising import add_noise
from schedules import (classic_coefficients, cosine_alpha_bar, equivalent_alpha_bar,
                       flow_coefficients)
from stolen import load_answer_key, load_stolen_unet, pick_device, run_model
from train import (dataset_config, draw_batch, empty_label, load_train_state, make_unet,
                   save_model, save_train_state, time_label_scale, train_step, update_ema)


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
    coeffs = classic_coefficients(cosine_alpha_bar())
    losses = [train_step(unet, opt, x0, t, eps, y, coeffs) for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]


def test_label_dropout_uses_the_empty_label():
    gen = torch.Generator().manual_seed(0)
    images, labels = torch.zeros(1000, 1, 2, 2), torch.zeros(1000, dtype=torch.long)
    _, _, _, y = draw_batch(images, labels, 1000, 1000, 0.1, gen)
    frac_empty = (y == empty_label()).float().mean().item()
    assert 0.07 < frac_empty < 0.13


def test_saved_model_reloads_as_a_stolen_model(tmp_path):
    unet = tiny_unet()
    coeffs = classic_coefficients(cosine_alpha_bar())
    save_model(unet, "cosine", coeffs, tmp_path)

    reloaded = load_stolen_unet(str(tmp_path))
    x = torch.randn(2, 1, 28, 28, device=reloaded.device)
    out = run_model(reloaded, x, 500, class_labels=[3, empty_label()])
    assert out.shape == x.shape

    key = load_answer_key(str(tmp_path))
    assert key["schedule"] == "cosine"
    assert torch.allclose(key["alpha_bar"], cosine_alpha_bar(), atol=1e-6)


def test_v_target_converts_back_to_the_clean_image():
    """Training's v target and calibration's v reading must be the same convention."""
    from calibration import implied_x0
    from noising import training_target
    x0, eps = torch.randn(2, 1, 4, 4, dtype=torch.float64), torch.randn(2, 1, 4, 4, dtype=torch.float64)
    for ab in (0.05, 0.5, 0.95):
        x_t = add_noise(x0, eps, ab)
        v = training_target(x0, eps, ab ** 0.5, (1 - ab) ** 0.5, "v")
        assert torch.allclose(implied_x0(v, x_t, ab ** 0.5, (1 - ab) ** 0.5, "v"), x0, atol=1e-10)


def test_v_training_lowers_loss_and_records_prediction_type(tmp_path):
    unet = tiny_unet()
    opt = torch.optim.Adam(unet.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    images, labels = torch.rand(16, 1, 28, 28) * 2 - 1, torch.randint(10, (16,))
    x0, t, eps, y = draw_batch(images, labels, 16, 1000, 0.1, gen)
    coeffs = classic_coefficients(cosine_alpha_bar())
    losses = [train_step(unet, opt, x0, t, eps, y, coeffs, "v") for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]
    save_model(unet, "cosine", coeffs, tmp_path, "v")
    assert load_answer_key(str(tmp_path))["prediction_type"] == "v"


def run_steps(unet, ema, opt, gen, images, labels, coeffs, n):
    for _ in range(n):
        x0, t, eps, y = draw_batch(images, labels, 8, 1000, 0.1, gen)
        train_step(unet, opt, x0, t, eps, y, coeffs)
        update_ema(ema, unet, 0.9)


def test_resume_matches_an_uninterrupted_run(tmp_path):
    """Stop after 2 steps, save, reload into fresh objects, do 2 more == 4 steps straight."""
    import copy
    images, labels = torch.rand(32, 1, 28, 28) * 2 - 1, torch.randint(10, (32,))
    coeffs = classic_coefficients(cosine_alpha_bar())

    def fresh():
        unet = tiny_unet()
        return unet, copy.deepcopy(unet), torch.optim.Adam(unet.parameters(), lr=1e-3), \
            torch.Generator().manual_seed(0)

    unet_a, ema_a, opt_a, gen_a = fresh()
    run_steps(unet_a, ema_a, opt_a, gen_a, images, labels, coeffs, 4)

    unet_b, ema_b, opt_b, gen_b = fresh()
    run_steps(unet_b, ema_b, opt_b, gen_b, images, labels, coeffs, 2)
    save_train_state(tmp_path / "s.pt", 2, unet_b, ema_b, opt_b, gen_b, [1.0, 2.0])
    unet_c, ema_c, opt_c, gen_c = fresh()
    step, losses = load_train_state(tmp_path / "s.pt", unet_c, ema_c, opt_c, gen_c)
    assert (step, losses) == (2, [1.0, 2.0])
    run_steps(unet_c, ema_c, opt_c, gen_c, images, labels, coeffs, 2)

    for model_a, model_c in ((unet_a, unet_c), (ema_a, ema_c)):
        for p_a, p_c in zip(model_a.parameters(), model_c.parameters()):
            assert torch.allclose(p_a, p_c, atol=1e-5)


def test_time_label_scale():
    assert time_label_scale("steps") == 1.0
    assert time_label_scale("unit") * 999 < 1.0


def test_cifar_unet_has_about_9_5M_params_and_color_output():
    unet = make_unet(**dataset_config("cifar10")["unet"])
    assert 9_000_000 < sum(p.numel() for p in unet.parameters()) < 10_000_000
    x = torch.randn(2, 3, 32, 32)
    assert unet(x, torch.tensor([0.0, 500.0]), class_labels=torch.tensor([1, 10])).sample.shape == x.shape


def test_flow_mix_divided_by_its_size_is_a_classic_mix():
    """The bridge between the two families: (1-s) x0 + s eps, rescaled, == classic mix at the equivalent alpha_bar."""
    x0, eps = torch.randn(2, 1, 4, 4, dtype=torch.float64), torch.randn(2, 1, 4, 4, dtype=torch.float64)
    a, b = flow_coefficients()
    ab = equivalent_alpha_bar(a, b).double()
    for t in (0, 250, 500, 998):
        flow = a[t].double() * x0 + b[t].double() * eps
        size = (a[t].double() ** 2 + b[t].double() ** 2).sqrt()
        assert torch.allclose(flow / size, add_noise(x0, eps, ab[t].item()), atol=1e-5)
    assert abs(ab[499].item() - 0.5) < 0.002  # s = 1/2 gives alpha_bar = 1/2


def test_flow_training_with_velocity_lowers_loss():
    unet = tiny_unet()
    opt = torch.optim.Adam(unet.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(0)
    images, labels = torch.rand(16, 1, 28, 28) * 2 - 1, torch.randint(10, (16,))
    x0, t, eps, y = draw_batch(images, labels, 16, 1000, 0.1, gen)
    losses = [train_step(unet, opt, x0, t, eps, y, flow_coefficients(), "velocity") for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]
