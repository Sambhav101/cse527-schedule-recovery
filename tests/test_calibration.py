import torch

from calibration import add_noise, implied_x0, log_snr_levels, near_min_band


def test_levels_are_evenly_spaced_in_log_snr():
    ab = log_snr_levels(5, -4.0, 4.0)
    log_snr = torch.log(ab / (1 - ab))
    assert torch.allclose(log_snr, torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=torch.float64))
    assert abs(ab[2].item() - 0.5) < 1e-12  # log-SNR 0  <=>  alpha_bar = 1/2


def test_each_reading_recovers_x0_from_its_own_true_target():
    torch.manual_seed(0)
    x0 = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    eps = torch.randn_like(x0)
    ab = 0.3
    x_noisy = add_noise(x0, eps, ab)
    v = ab**0.5 * eps - (1 - ab) ** 0.5 * x0
    for name, target in {"eps": eps, "x0": x0, "v": v}.items():
        assert torch.allclose(implied_x0(target, x_noisy, ab, name), x0), name


def test_near_min_band_widens_for_flat_curves():
    sharp = {0: 5.0, 10: 1.0, 20: 5.0}
    flat = {0: 1.005, 10: 1.0, 20: 1.008}
    assert near_min_band(sharp) == (10, 10)
    assert near_min_band(flat) == (0, 20)


def test_calibrate_level_runs_on_the_real_model_and_device():
    """Tiny search on the real UNet: catches device / dtype bugs (e.g. mps + float64)."""
    from calibration import calibrate_level
    from stolen import load_stolen_unet

    unet = load_stolen_unet()
    x0 = torch.rand(2, 3, 32, 32) * 2 - 1
    eps = torch.randn_like(x0)
    res = calibrate_level(unet, x0, eps, 0.5, t_max=60, coarse_stride=20, fine_radius=1)
    for name in ("eps", "x0", "v"):
        assert 0 <= res["best"][name]["t"] < 60


def test_prediction_type_vote_ignores_extreme_levels():
    from calibration import prediction_type_vote

    # log-SNR 0 (ab = 1/2) votes; ab = 1/22,000 and 1 - 1/22,000 do not.
    alpha_bars = [1 / 22000, 0.5, 1 - 1 / 22000]
    votes = prediction_type_vote(alpha_bars, ["v", "eps", "v"])
    assert votes == {"eps": 1, "x0": 0, "v": 0}
