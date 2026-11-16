"""Calibration: recover the model's noise schedule by probing it.

For each known noise level alpha_bar, noise a batch of images, sweep the time
label t, and record which t gives the lowest denoising error. Every output is
read four ways (eps, x0, v, velocity) and scored in the same space: error of the
implied clean-image estimate x0_hat against the true x0.

Probes can be mixed the classic way (picture and noise weights a, b with
a^2 + b^2 = 1) or the flow way (same picture-to-noise ratio, a + b = 1).
A noise level is always named by its classic alpha_bar (= its log-SNR).
"""

import math

import torch

from data import load_cifar10, load_mnist, random_subset
from noising import add_noise, mix  # noqa: F401  (add_noise re-exported for tests)
from stolen import run_model

INTERPRETATIONS = ("eps", "x0", "v", "velocity")
MIXINGS = ("classic", "flow")


def load_probe_images(dataset="cifar10", num_images=64, seed=0):
    """Random *test* images in [-1, 1] (unseen in training), plus their labels.

    Swapping `dataset` is how Q4 (probes from another dataset) plugs in.
    """
    loaders = {"cifar10": load_cifar10, "mnist": load_mnist}
    images, labels = loaders[dataset]("test")
    return random_subset(images, labels, num_images, seed=seed)


def log_snr_levels(num_levels=40, log_snr_min=-10.0, log_snr_max=10.0):
    """alpha_bar values evenly spaced in log-SNR, where SNR = ab / (1 - ab).

    Inverting SNR = ab / (1 - ab) gives ab = sigmoid(log_snr).
    Returned from most noisy to least noisy.
    """
    log_snr = torch.linspace(log_snr_min, log_snr_max, num_levels, dtype=torch.float64)
    return torch.sigmoid(log_snr)


def probe_coefficients(ab, mixing="classic"):
    """Picture weight a and noise weight b of a probe at noise level ab.

    classic: a = sqrt(ab), b = sqrt(1 - ab)           (a^2 + b^2 = 1)
    flow:    the same ratio a / b, scaled so a + b = 1  (a = 1 - s, b = s)
    """
    a, b = math.sqrt(ab), math.sqrt(1 - ab)
    if mixing == "classic":
        return a, b
    if mixing == "flow":
        return a / (a + b), b / (a + b)
    raise ValueError(mixing)


def implied_x0(output, x_noisy, a, b, interpretation):
    """Turn the raw output into a clean-image estimate under one reading.

    x_noisy = a * x0 + b * eps. Each reading inverts that for its own target:
      eps:      output = eps            -> x0 = (x - b * output) / a
      x0:       output = x0
      v:        output = (a eps - b x0) / n, with n = sqrt(a^2 + b^2) (classic v of the
                rescaled mix x / n)    -> x0 = (a * x / n - b * output) / n
      velocity: output = eps - x0       -> x0 = (x - b * output) / (a + b)
    """
    if interpretation == "eps":
        return (x_noisy - b * output) / a
    if interpretation == "x0":
        return output
    if interpretation == "v":
        n = math.sqrt(a * a + b * b)
        return (a * x_noisy / n - b * output) / n
    if interpretation == "velocity":
        return (x_noisy - b * output) / (a + b)
    raise ValueError(interpretation)


def errors_at_t(unet, x0, x_noisy, a, b, t, class_labels=None, label_scale=1.0):
    """One forward pass -> x0-space MSE under each interpretation.

    The model is shown the label t * label_scale (see choose_label_scale).

    Error math is done in float64 on the CPU (mps has no float64); only the
    network call runs on the device, in float32.
    """
    output = run_model(unet, x_noisy.float().to(unet.device), t * label_scale, class_labels).cpu().double()
    return {
        name: ((implied_x0(output, x_noisy, a, b, name) - x0) ** 2).mean().item()
        for name in INTERPRETATIONS
    }


def calibrate_level(unet, x0, eps, ab, t_max=1000, coarse_stride=20, fine_radius=20,
                    class_labels=None, label_scale=1.0, mixing="classic"):
    """Coarse-to-fine search for the best t at one noise level.

    The same noisy batch is reused for every candidate t (paired comparison).
    Returns the full set of evaluated errors plus the best t per reading.
    """
    x0_d = x0.double()  # stays on CPU in float64
    a, b = probe_coefficients(ab, mixing)
    x_noisy = mix(x0_d, eps.double(), a, b)

    curves = {name: {} for name in INTERPRETATIONS}

    def evaluate(t):
        if t in curves["eps"]:
            return  # already tried this t
        for name, err in errors_at_t(unet, x0_d, x_noisy, a, b, t, class_labels, label_scale).items():
            curves[name][t] = err

    for t in range(0, t_max, coarse_stride):
        evaluate(t)
    for name in INTERPRETATIONS:
        t_coarse = min(curves[name], key=curves[name].get)
        for t in range(max(0, t_coarse - fine_radius), min(t_max, t_coarse + fine_radius + 1)):
            evaluate(t)

    best = {}
    for name in INTERPRETATIONS:
        curve = curves[name]
        t_star = min(curve, key=curve.get)
        best[name] = {"t": t_star, "error": curve[t_star], "band": near_min_band(curve)}
    return {"alpha_bar": ab, "best": best, "curves": curves}


def near_min_band(curve, tolerance=0.01):
    """Range of t whose error is within 1% of the minimum: a sharpness measure.

    A narrow band means the model clearly prefers one label; a wide band means
    the error curve is flat and the recovered t is unreliable.
    """
    threshold = min(curve.values()) * (1 + tolerance)
    near = [t for t, e in curve.items() if e <= threshold]
    return min(near), max(near)


def calibrate(unet, x0, alpha_bars, seed=0, **search_kwargs):
    """Run calibration at every level. Fresh noise per level, fixed by seed."""
    gen = torch.Generator().manual_seed(seed)
    results = []
    for i, ab in enumerate(alpha_bars.tolist()):
        eps = torch.randn(x0.shape, generator=gen)
        results.append(calibrate_level(unet, x0, eps, ab, **search_kwargs))
        print(f"level {i + 1}/{len(alpha_bars)} (alpha_bar {ab:.3g}): "
              f"eps-reading t* = {results[-1]['best']['eps']['t']}", flush=True)
    return results


def best_reading(level_result):
    """Joint choice: the interpretation with the lowest error at its best t."""
    best = level_result["best"]
    return min(best, key=lambda name: best[name]["error"])


def in_vote_window(ab, log_snr_window=(-5.0, 5.0)):
    """Is this level trusted for the prediction-type vote?

    At extreme noise the eps reading's x0 estimate divides by sqrt(ab), which
    blows up tiny eps errors and biases the comparison toward v. So only
    middle-noise levels (default log-SNR -5..5, i.e. ab ~ 1/150 .. 149/150) vote.
    """
    log_snr = math.log(ab / (1 - ab))
    return log_snr_window[0] <= log_snr <= log_snr_window[1]


def prediction_type_vote(alpha_bars, winners, log_snr_window=(-5.0, 5.0)):
    """Count per-level winners, using only levels inside the vote window."""
    votes = {name: 0 for name in INTERPRETATIONS}
    for ab, winner in zip(alpha_bars, winners):
        if in_vote_window(ab, log_snr_window):
            votes[winner] += 1
    return votes


def order_check(recovered_t, t_max=1000, max_reversal_fraction=0.1, max_count_fraction=1 / 8):
    """Is the recovered table in order? A warning sign that needs no answer key.

    Levels run from most to least noisy, so the recovered step should never go
    up. Two ways to fail:
      - one big reversal, over 1/10 of the range (healthy runs: at most 32 steps;
        rescaled-time model with the wrong range: 659);
      - many reversals, over 1/8 of the levels, i.e. 5 of 40 (healthy runs: 0-3;
        flow model read the classic way: 13, each small but climbing steadily).
    """
    reversals = [later - earlier for earlier, later in zip(recovered_t, recovered_t[1:]) if later > earlier]
    largest = max(reversals, default=0)
    return {"reversals": len(reversals), "largest": largest,
            "ok": largest <= max_reversal_fraction * t_max
            and len(reversals) <= max_count_fraction * len(recovered_t)}


def pick_label_range(totals, tie_tolerance=0.01):
    """Smallest label range whose total error is within `tie_tolerance` of the best.

    Seeds 0-3 showed that ranges bigger than the true one cost almost nothing
    (0..1, 0..10, 0..100 within 0.2% on the rescaled-time model), while ranges
    that are too small cost a lot (about 7x on the normal model). So among
    near-ties the smallest range is the one the model actually uses.
    """
    best = min(totals.values())
    return min(m for m, total in totals.items() if total <= best * (1 + tie_tolerance))


def choose_probe_setup(unet, x0, mixings=MIXINGS, label_ranges=(1, 10, 100, 1000),
                       probe_log_snrs=(-2.0, 0.0, 2.0), seed=0, t_max=1000, class_labels=None,
                       **search_kwargs):
    """Find how the model mixes picture and noise, and the size M of its label range.

    For every (mixing, M) pair: build probes with that mixing, show the model the
    grid t = 0..t_max-1 as t * M / t_max, calibrate a few middle-noise levels and
    total the best cleanup error (over all readings). The same images and noise
    are reused for every pair (paired comparison).
    The mixing whose best pair has the lowest error wins; within it, M is picked
    with pick_label_range (smallest M among near-ties).

    Note: a "does a very noisy level land in the top half of the range?" check
    was tried and removed: on the rescaled-time model, ranges 10x and 100x too
    big still passed it, because the model also responds well to labels far
    outside its training range.
    Returns (mixing, M, {"mixing/M": total error}).
    """
    gen = torch.Generator().manual_seed(seed)
    levels = torch.sigmoid(torch.tensor(probe_log_snrs, dtype=torch.float64)).tolist()
    noises = [torch.randn(x0.shape, generator=gen) for _ in levels]
    totals = {}
    for mixing in mixings:
        for m in label_ranges:
            totals[mixing, m] = sum(
                min(b["error"] for b in calibrate_level(
                    unet, x0, eps, ab, t_max=t_max, class_labels=class_labels, label_scale=m / t_max,
                    mixing=mixing, **search_kwargs)["best"].values())
                for ab, eps in zip(levels, noises))
            print(f"{mixing} probes, label range 0..{m}: total best error {totals[mixing, m]:.4f}", flush=True)

    mixing = min(mixings, key=lambda mx: min(totals[mx, m] for m in label_ranges))
    m = pick_label_range({m: totals[mixing, m] for m in label_ranges})
    return mixing, m, {f"{mx}/{m_}": total for (mx, m_), total in totals.items()}
