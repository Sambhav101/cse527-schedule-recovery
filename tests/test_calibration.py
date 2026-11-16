import torch

from calibration import add_noise, implied_x0, log_snr_levels, near_min_band


def test_levels_are_evenly_spaced_in_log_snr():
    ab = log_snr_levels(5, -4.0, 4.0)
    log_snr = torch.log(ab / (1 - ab))
    assert torch.allclose(log_snr, torch.tensor([-4.0, -2.0, 0.0, 2.0, 4.0], dtype=torch.float64))
    assert abs(ab[2].item() - 0.5) < 1e-12  # log-SNR 0  <=>  alpha_bar = 1/2


def test_each_reading_recovers_x0_from_its_own_true_target_under_both_mixings():
    from calibration import probe_coefficients
    from noising import mix
    torch.manual_seed(0)
    x0 = torch.randn(2, 3, 8, 8, dtype=torch.float64)
    eps = torch.randn_like(x0)
    for mixing in ("classic", "flow"):
        a, b = probe_coefficients(0.3, mixing)
        n = (a * a + b * b) ** 0.5
        x_noisy = mix(x0, eps, a, b)
        targets = {"eps": eps, "x0": x0, "v": (a * eps - b * x0) / n, "velocity": eps - x0}
        for name, target in targets.items():
            assert torch.allclose(implied_x0(target, x_noisy, a, b, name), x0), (mixing, name)


def test_flow_probe_has_the_same_ratio_and_weights_summing_to_one():
    from calibration import probe_coefficients
    a, b = probe_coefficients(0.5, "flow")
    assert abs(a - 0.5) < 1e-12 and abs(b - 0.5) < 1e-12   # alpha_bar 1/2 <=> s = 1/2
    ac, bc = probe_coefficients(0.9, "classic")
    af, bf = probe_coefficients(0.9, "flow")
    assert abs(af + bf - 1) < 1e-12 and abs(ac / bc - af / bf) < 1e-12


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
    assert votes == {"eps": 1, "x0": 0, "v": 0, "velocity": 0}


def test_order_check_flags_big_reversals_only():
    from calibration import order_check
    assert order_check([990, 900, 905, 800, 700, 600, 500, 400, 300, 200, 100, 0])["ok"]  # one small wobble
    bad = order_check([108, 382, 342, 660, 172, 611, 0])
    assert not bad["ok"] and bad["largest"] == 439
    creeping = order_check([990, 900, 500, 520, 540, 560, 580, 600, 620, 640])  # many small climbs
    assert creeping["largest"] == 20 and not creeping["ok"]


class FakeUnitTimeModel(torch.nn.Module):
    """A perfect noise-predictor that only understands labels in 0..1 (label = step / 1000).

    It cheats by knowing the clean images, so the right label gives zero error.
    Labels above 1 are outside its "training range" and it returns nonsense (zeros).
    """

    def __init__(self, x0, alpha_bar):
        super().__init__()
        self.x0, self.alpha_bar, self.device = x0, alpha_bar, torch.device("cpu")

    def forward(self, x, t, class_labels=None):
        label = t[0].item()
        if label > 1:
            out = torch.zeros_like(x)
        else:
            ab = self.alpha_bar[min(round(label * 1000), 999)].item()
            out = (x - ab ** 0.5 * self.x0) / (1 - ab) ** 0.5
        return type("Out", (), {"sample": out})()


def test_setup_search_finds_the_unit_range():
    from calibration import choose_probe_setup
    from schedules import linear_alpha_bar
    x0 = torch.rand(4, 1, 8, 8) * 2 - 1
    mixing, best, totals = choose_probe_setup(FakeUnitTimeModel(x0, linear_alpha_bar()), x0,
                                              label_ranges=(1, 10, 1000), coarse_stride=50, fine_radius=10)
    assert (mixing, best) == ("classic", 1) and totals["classic/1"] < totals["classic/1000"]


class FakeFlowModel(torch.nn.Module):
    """A perfect velocity-predictor for flow mixing (labels 0..999). Cheats by knowing x0."""

    def __init__(self, x0):
        super().__init__()
        from schedules import flow_coefficients
        self.x0, self.a, self.b, self.device = x0, *flow_coefficients(), torch.device("cpu")

    def forward(self, x, t, class_labels=None):
        i = min(max(round(t[0].item()), 0), 999)
        a, b = self.a[i].item(), self.b[i].item()
        eps = (x - a * self.x0) / b            # the noise, if x really is a flow mix at step i
        return type("Out", (), {"sample": eps - self.x0})()


def test_setup_search_and_readings_recognize_a_flow_velocity_model():
    from calibration import best_reading, calibrate_level, choose_probe_setup
    x0 = torch.rand(4, 1, 8, 8) * 2 - 1
    fake = FakeFlowModel(x0)
    mixing, best, _ = choose_probe_setup(fake, x0, label_ranges=(1000,), coarse_stride=50, fine_radius=10)
    assert mixing == "flow"
    eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0))
    result = calibrate_level(fake, x0, eps, 0.5, coarse_stride=50, fine_radius=10, mixing="flow")
    assert best_reading(result) == "velocity"
    assert abs(result["best"]["velocity"]["t"] - 499) <= 1   # s = 1/2 is step 499


def test_pick_label_range_prefers_the_smallest_near_tie():
    from calibration import pick_label_range
    assert pick_label_range({1: 0.1532, 10: 0.1533, 100: 0.1531, 1000: 0.1564}) == 1   # seed 3 numbers
    assert pick_label_range({1: 2.237, 10: 1.878, 100: 1.201, 1000: 0.151}) == 1000     # normal model

