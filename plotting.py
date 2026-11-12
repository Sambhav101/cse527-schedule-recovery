"""Reusable figure helpers."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


def to_grid_image(images, nrow=4):
    """[-1, 1] image batch -> HxWx3 numpy array for imshow."""
    grid = make_grid((images.clamp(-1, 1) + 1) / 2, nrow=nrow, padding=1)
    return grid.permute(1, 2, 0).numpy()


def save_side_by_side_grids(grids_by_title, out_path, nrow=4):
    """One panel per entry in {title: image batch}, saved to out_path."""
    titles = list(grids_by_title)
    fig, axes = plt.subplots(1, len(titles), figsize=(3.2 * len(titles), 3.6))
    for ax, title in zip(axes, titles):
        ax.imshow(to_grid_image(grids_by_title[title], nrow=nrow))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_recovered_schedule_plot(true_alpha_bar, recovered, out_path):
    """Recovered (t*, alpha_bar) points over the true alpha_bar(t) curve.

    `recovered` is a list of dicts with keys alpha_bar, t, band (lo, hi).
    Left panel: alpha_bar. Right panel: log-SNR, which shows both ends clearly.
    """
    import torch

    t_axis = torch.arange(len(true_alpha_bar))
    ab_true = true_alpha_bar.double()
    ab_rec = torch.tensor([r["alpha_bar"] for r in recovered], dtype=torch.float64)
    t_rec = [r["t"] for r in recovered]
    xerr = [
        [r["t"] - r["band"][0] for r in recovered],
        [r["band"][1] - r["t"] for r in recovered],
    ]

    def log_snr(ab):
        return torch.log(ab / (1 - ab))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [("alpha_bar", lambda ab: ab), ("log-SNR  ln(ab / (1 - ab))", log_snr)]
    for ax, (label, transform) in zip(axes, panels):
        ax.plot(t_axis, transform(ab_true), color="black", lw=1.5, label="true (published linear)")
        ax.errorbar(t_rec, transform(ab_rec), xerr=xerr, fmt="o", ms=4, color="tab:red",
                    ecolor="tab:red", alpha=0.8, capsize=2, label="recovered (probe argmin)")
        ax.set_xlabel("time label t")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_error_curves_plot(level_results, reading, out_path, true_t_by_level=None):
    """Error vs. t at a few noise levels, to show how sharp each minimum is."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, res in enumerate(level_results):
        curve = res["curves"][reading]
        ts = sorted(curve)
        errs = [curve[t] for t in ts]
        line, = ax.plot(ts, errs, lw=1.2, label=f"alpha_bar = {res['alpha_bar']:.3g}")
        if true_t_by_level is not None:
            ax.axvline(true_t_by_level[i], color=line.get_color(), ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("time label t given to the model")
    ax.set_ylabel(f"x0 MSE (output read as {reading})")
    ax.set_title("dashed = true t for that level")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
