"""Calibration: recover the model's noise schedule by probing it.

For each known noise level alpha_bar, noise a batch of images, sweep the time
label t, and record which t gives the lowest denoising error. Every output is
read three ways (eps, x0, v) and scored in the same space: error of the
implied clean-image estimate x0_hat against the true x0.
"""

import math

import torch
import torchvision

from stolen import run_model

INTERPRETATIONS = ("eps", "x0", "v")


def load_probe_images(num_images=64, seed=0, root="data/cifar10_hf"):
    """Random CIFAR-10 *test* images scaled to [-1, 1] (unseen in training).

    Uses the Hugging Face copy of the official test split (uoft-cs/cifar10):
    same 10,000 images as the Toronto release, but a ~1/7-size download.
    """
    import io

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = hf_hub_download("uoft-cs/cifar10", "plain_text/test-00000-of-00001.parquet",
                           repo_type="dataset", local_dir=root)
    png_bytes = pq.read_table(path, columns=["img"]).column("img").to_pylist()

    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(png_bytes), generator=gen)[:num_images].tolist()
    to_tensor = torchvision.transforms.functional.to_tensor
    images = torch.stack([to_tensor(Image.open(io.BytesIO(png_bytes[i]["bytes"])).convert("RGB")) for i in idx])
    return images * 2 - 1


def log_snr_levels(num_levels=40, log_snr_min=-10.0, log_snr_max=10.0):
    """alpha_bar values evenly spaced in log-SNR, where SNR = ab / (1 - ab).

    Inverting SNR = ab / (1 - ab) gives ab = sigmoid(log_snr).
    Returned from most noisy to least noisy.
    """
    log_snr = torch.linspace(log_snr_min, log_snr_max, num_levels, dtype=torch.float64)
    return torch.sigmoid(log_snr)


def add_noise(x0, eps, ab):
    """Forward process: sqrt(ab) * x0 + sqrt(1 - ab) * eps."""
    return math.sqrt(ab) * x0 + math.sqrt(1 - ab) * eps


def implied_x0(output, x_noisy, ab, interpretation):
    """Turn the raw output into a clean-image estimate under one reading."""
    if interpretation == "eps":
        return (x_noisy - math.sqrt(1 - ab) * output) / math.sqrt(ab)
    if interpretation == "x0":
        return output
    if interpretation == "v":
        return math.sqrt(ab) * x_noisy - math.sqrt(1 - ab) * output
    raise ValueError(interpretation)


def errors_at_t(unet, x0, x_noisy, ab, t):
    """One forward pass -> x0-space MSE under each interpretation.

    Error math is done in float64 on the CPU (mps has no float64); only the
    network call runs on the device, in float32.
    """
    output = run_model(unet, x_noisy.float().to(unet.device), t).cpu().double()
    return {
        name: ((implied_x0(output, x_noisy, ab, name) - x0) ** 2).mean().item()
        for name in INTERPRETATIONS
    }


def calibrate_level(unet, x0, eps, ab, t_max=1000, coarse_stride=20, fine_radius=20):
    """Coarse-to-fine search for the best t at one noise level.

    The same noisy batch is reused for every candidate t (paired comparison).
    Returns the full set of evaluated errors plus the best t per reading.
    """
    x0_d = x0.double()  # stays on CPU in float64
    x_noisy = add_noise(x0_d, eps.double(), ab)

    curves = {name: {} for name in INTERPRETATIONS}

    def evaluate(t):
        if t in curves["eps"]:
            return  # already tried this t
        for name, err in errors_at_t(unet, x0_d, x_noisy, ab, t).items():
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
