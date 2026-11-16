"""Experiment 7: sample with the RECOVERED table, not the true one.

Builds two tables from Experiment 2's calibration results (probe results only:
noise level + recovered step; no answer key):
  as-is:    all 40 levels, including the stuck noisy end
  extended: levels with log-SNR below -5 dropped, curve continued in a straight line
Then samples the stolen CIFAR model with the same noise under four tables:
true (answer key, reference), as-is, extended, cosine (known-wrong reference).
"""

import json
import time
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from experiment2_calibration import true_t_for_levels  # noqa: E402
from plotting import save_side_by_side_grids  # noqa: E402
from recovered_table import table_from_levels  # noqa: E402
from sampler import make_noise, sample  # noqa: E402
from schedules import cosine_alpha_bar  # noqa: E402
from stolen import load_answer_key, load_stolen_unet  # noqa: E402

DROP_BELOW_LOG_SNR = -5.0  # the vote window's noisy edge, set before Experiment 2 ran


def log_snr(ab):
    ab = np.clip(np.asarray(ab, dtype=np.float64), 1e-12, 1 - 1e-12)
    return np.log(ab / (1 - ab))


def recovered_points(results_path):
    """(alpha_bar, recovered step) per level, using the voted reading. Reads no true_t."""
    levels = json.loads(Path(results_path).read_text())
    in_window = [lv for lv in levels if abs(log_snr(lv["alpha_bar"])) <= 5]
    reading = Counter(lv["winner"] for lv in in_window).most_common(1)[0][0]
    return [lv["alpha_bar"] for lv in levels], [lv[f"{reading}_t"] for lv in levels], reading


def step_error(true_ab, table):
    """For every step: how many steps away the true table reaches the same noise level."""
    equiv = true_t_for_levels(true_ab.numpy(), np.asarray(table, dtype=np.float64))
    return np.abs(equiv - np.arange(len(table)))


def save_tables_csv(tables, out_path):
    """One row per step: alpha_bar and log-SNR under each table."""
    names = list(tables)
    cols = ["step"] + [f"{n} alpha_bar" for n in names] + [f"{n} log-SNR" for n in names]
    rows = [",".join(f'"{c}"' for c in cols)]
    for t in range(len(tables[names[0]])):
        abs_ = [float(tables[n][t]) for n in names]
        rows.append(",".join([str(t)] + [f"{a:.8g}" for a in abs_] + [f"{float(log_snr(a)):.4f}" for a in abs_]))
    Path(out_path).write_text("\n".join(rows) + "\n")


def build_tables(results_path="figures/exp2_results.json"):
    """The four tables: answer key (reference), recovered as-is, recovered extended, cosine."""
    alpha_bars, steps, reading = recovered_points(results_path)
    as_is = table_from_levels(alpha_bars, steps)
    extended = table_from_levels(alpha_bars, steps, min_log_snr=DROP_BELOW_LOG_SNR)
    true_ab = load_answer_key()["alpha_bar"]  # reference and grading only
    return reading, {"true (linear)": true_ab, "recovered as-is": as_is,
                     "recovered, extended": extended, "wrong (cosine)": cosine_alpha_bar()}


def save_tables_plot(tables, out_path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    styles = {"true (linear)": ("black", "-"), "recovered as-is": ("tab:red", "-"),
              "recovered, extended": ("tab:blue", "--"), "wrong (cosine)": ("tab:gray", ":")}
    for name, table in tables.items():
        color, ls = styles[name]
        ax.plot(log_snr(table), color=color, linestyle=ls, label=name, linewidth=1.8)
    ax.set_xlabel("step t")
    ax.set_ylabel("log-SNR  ln(ab / (1 - ab))")
    ax.set_ylim(-14, 11)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(results_path="figures/exp2_results.json", num_images=16, seed=0, out_dir="figures"):
    reading, tables = build_tables(results_path)  # answer key: reference + grading only
    true_ab = tables["true (linear)"]
    print(f"reading used: {reading}")

    unet = load_stolen_unet()
    start, per_step = make_noise(num_images, len(true_ab), seed)
    t_labels = torch.arange(len(true_ab), dtype=torch.float32)
    samples = {}
    for name, table in tables.items():
        tic = time.time()
        samples[name] = sample(unet, table, t_labels, start, per_step)
        print(f"{name}: {time.time() - tic:.0f}s", flush=True)

    ref = samples["true (linear)"]
    summary = {"reading": reading, "drop_below_log_snr": DROP_BELOW_LOG_SNR, "runs": {}}
    for name, table in tables.items():
        err = step_error(true_ab, table)
        x = samples[name]
        summary["runs"][name] = {
            "table_step_error_median": float(np.median(err)),
            "table_step_error_max": float(err.max()),
            "table_step_error_max_t_ge_880": float(err[880:].max()),
            "image_rms": float(x.pow(2).mean().sqrt()),
            "rms_distance_to_true_run": float((x - ref).pow(2).mean().sqrt()),
        }
        print(name, json.dumps(summary["runs"][name]))

    out = Path(out_dir)
    torch.save(samples, out / "exp7_samples.pt")
    save_side_by_side_grids(samples, out / "exp7_recovered_sampling.png")
    save_tables_plot(tables, out / "exp7_tables.png")
    save_tables_csv(tables, out / "exp7_tables.csv")
    (out / "exp7_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
