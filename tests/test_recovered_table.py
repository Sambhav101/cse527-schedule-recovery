import numpy as np
import torch

from recovered_table import non_increasing_fit, table_from_levels
from schedules import linear_alpha_bar


def log_snr(ab):
    ab = np.asarray(ab, dtype=np.float64)
    return np.log(ab / (1 - ab))


def test_non_increasing_fit_pools_out_of_order_neighbours():
    assert np.allclose(non_increasing_fit([3.0, 1.0, 2.0, 0.0]), [3.0, 1.5, 1.5, 0.0])
    assert np.allclose(non_increasing_fit([5.0, 4.0, 1.0]), [5.0, 4.0, 1.0])  # already in order


def exact_levels(true_ab, ts):
    """Perfect calibration: the level at step t is exactly the true alpha_bar there."""
    return [true_ab[t].item() for t in ts], list(ts)


def test_perfect_calibration_gives_back_the_true_table():
    """The real probe levels (log-SNR -10..10), each recovered at its true step rounded to an integer."""
    from calibration import log_snr_levels
    from experiment2_calibration import true_t_for_levels
    true_ab = linear_alpha_bar()
    levels = log_snr_levels(40).numpy()
    ts = np.round(true_t_for_levels(true_ab.numpy(), levels)).astype(int)
    inside = (ts > 0) & (ts < 999)
    table = table_from_levels(levels[inside], ts[inside])
    assert table.shape == (1000,)
    err = np.abs(log_snr(table) - log_snr(true_ab))
    assert err[5:].max() < 0.1             # rounding + straight lines between points stay close
    assert (np.diff(table.numpy()) <= 0).all()  # picture share never goes up with t


def test_duplicate_and_reversed_steps_still_give_a_valid_table():
    # Two levels recovered at the same step, and one pair out of order (like the noisy end).
    abs_ = [0.9, 0.5, 0.1, 0.12, 1e-4, 2e-4]
    ts = [100, 300, 600, 590, 990, 990]
    table = table_from_levels(abs_, ts)
    assert torch.isfinite(table).all()
    assert (np.diff(table.numpy()) <= 0).all()


def test_dropping_noisy_levels_extends_the_curve_downward():
    true_ab = linear_alpha_bar()
    abs_, ts = exact_levels(true_ab, range(0, 1000, 25))
    table = table_from_levels(abs_, ts, min_log_snr=-5.0)
    assert (np.diff(table.numpy()) <= 0).all()
    assert log_snr(table)[999] < -5.0      # continues past the last kept level
