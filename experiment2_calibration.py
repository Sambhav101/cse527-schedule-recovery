"""Experiment 2 (calibration): recover the schedule, then compare to the truth.

Probing uses only the stolen UNet. The answer key is loaded at the end,
for evaluation only.
"""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from calibration import (best_reading, calibrate, choose_probe_setup, in_vote_window, load_probe_images,
                         log_snr_levels, order_check, prediction_type_vote)
from plotting import save_error_curves_plot, save_recovered_schedule_plot
from stolen import load_answer_key, load_stolen_unet


def true_t_for_levels(true_alpha_bar, levels):
    """Evaluation only: the (fractional) t where the true schedule hits each level.

    Interpolated in log-SNR, which is smooth in t for this schedule.
    """
    ab = np.clip(np.asarray(true_alpha_bar, dtype=np.float64), 1e-12, 1 - 1e-12)  # flow ends at exactly 0
    log_snr_true = np.log(ab / (1 - ab))  # decreasing in t
    log_snr_levels_ = np.log(levels / (1 - levels))
    t_axis = np.arange(len(ab))
    return np.interp(-log_snr_levels_, -log_snr_true, t_axis)  # np.interp needs increasing x


def main(model="google/ddpm-cifar10-32", dataset="cifar10", class_label=None,
         num_images=64, num_levels=40, seed=0, out_dir="figures", prefix="exp2", search_setup=False,
         probe_images=None):
    """class_label: None for unconditional models; an int (e.g. the empty label) otherwise.

    probe_images: ready-made clean probe images (N, 3, 32, 32) in [-1, 1] (Q4); replaces the `dataset` test images.

    search_setup: first find the mixing and label range (choose_probe_setup) instead of
    assuming classic mixing and labels 0..1000.
    """
    unet = load_stolen_unet(model)
    x0 = probe_images if probe_images is not None else load_probe_images(dataset, num_images, seed=seed)[0]
    labels = None if class_label is None else [class_label] * len(x0)
    levels = log_snr_levels(num_levels)

    tic = time.time()
    mixing, label_range, setup_totals = "classic", 1000, None
    if search_setup:
        mixing, label_range, setup_totals = choose_probe_setup(unet, x0, seed=seed, class_labels=labels)
        print(f"chosen: {mixing} mixing, label range 0..{label_range}")
    results = calibrate(unet, x0, levels, seed=seed, class_labels=labels, label_scale=label_range / 1000,
                        mixing=mixing)
    print(f"calibration: {time.time() - tic:.0f}s")

    # ---- probing results that need no answer key ----
    level_values = np.array([r["alpha_bar"] for r in results])
    all_winners = [best_reading(r) for r in results]
    print("winning reading per level (all levels):", dict(Counter(all_winners)))
    votes = prediction_type_vote(level_values, all_winners)
    print("prediction-type vote (log-SNR -5..5 only):", votes)
    reading = max(votes, key=votes.get)
    order = order_check([r["best"][reading]["t"] for r in results])
    print(f"order check ({reading} reading): {order['reversals']} reversals, largest {order['largest']} steps -> "
          + ("OK" if order["ok"] else "WARNING: recovered table is out of order"))

    # ---- evaluation: answer key allowed from here on ----
    key = load_answer_key(model)
    true_t = true_t_for_levels(key["alpha_bar"], level_values)

    recovered = [
        {"alpha_bar": r["alpha_bar"], **r["best"][reading]} for r in results
    ]
    rec_t = np.array([r["t"] for r in recovered])
    abs_err = np.abs(rec_t - true_t)
    inside = (level_values <= key["alpha_bar"][0].item()) & (level_values >= key["alpha_bar"][-1].item())
    print(f"reading used for the plot: {reading}")
    print(f"|t_recovered - t_true|, levels inside the trained range: "
          f"median {np.median(abs_err[inside]):.1f}, max {abs_err[inside].max():.1f}")

    out = Path(out_dir)
    save_recovered_schedule_plot(key["alpha_bar"], recovered, out / f"{prefix}_recovered_schedule.png")
    picks = [0, num_levels // 4, num_levels // 2, 3 * num_levels // 4, num_levels - 1]
    save_error_curves_plot([results[i] for i in picks], reading, out / f"{prefix}_error_curves.png",
                           true_t_by_level=true_t[picks])

    table = [
        {"alpha_bar": r["alpha_bar"], "true_t": float(tt), "winner": best_reading(r), "votes": in_vote_window(r["alpha_bar"]),
         **{f"{name}_t": r["best"][name]["t"] for name in r["best"]},
         **{f"{name}_error": r["best"][name]["error"] for name in r["best"]},
         f"{reading}_band": r["best"][reading]["band"]}
        for r, tt in zip(results, true_t)
    ]
    (out / f"{prefix}_results.json").write_text(json.dumps(table, indent=1))
    summary = {"mixing": mixing, "label_range": label_range, "setup_totals": setup_totals, "order_check": order,
               "votes": votes, "reading": reading,
               "median_abs_error": float(np.median(abs_err[inside])), "max_abs_error": float(abs_err[inside].max())}
    (out / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
