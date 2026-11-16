"""Turn calibration results (one recovered step per probed noise level) into a full table.

Calibration gives ~40 points (step t*, alpha_bar). A sampler needs alpha_bar at every
step 0..999. This module fills the gaps, using only the probe results (no answer key).

Work happens in log-SNR = log(ab / (1 - ab)), which changes smoothly with t.
"""

import numpy as np
import torch


def non_increasing_fit(values):
    """Closest non-increasing sequence (least squares): pool any out-of-order neighbours.

    Pool-adjacent-violators. A real table never gains picture as t grows, so
    reversals in the recovered points are averaged away instead of kept.
    """
    blocks = []  # [mean, count]
    for v in values:
        blocks.append([float(v), 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, c2 = blocks.pop()
            m1, c1 = blocks.pop()
            blocks.append([(m1 * c1 + m2 * c2) / (c1 + c2), c1 + c2])
    return np.concatenate([np.full(c, m) for m, c in blocks])


def table_from_levels(alpha_bars, steps, num_steps=1000, min_log_snr=None, extend_with=5):
    """alpha_bar at every step, from recovered (alpha_bar, step) pairs.

    min_log_snr: drop levels noisier than this before fitting (None keeps all).
    Past the noisiest kept step, the curve continues in a straight line (in log-SNR)
    whose slope is fitted to the `extend_with` noisiest kept points.
    """
    ab = np.asarray(alpha_bars, dtype=np.float64)
    t = np.asarray(steps, dtype=np.float64)
    ls = np.log(ab / (1 - ab))
    if min_log_snr is not None:
        keep = ls >= min_log_snr
        ls, t = ls[keep], t[keep]

    # One point per step (average levels that landed on the same step), in step order.
    uniq = np.unique(t)
    ls = np.array([ls[t == u].mean() for u in uniq])
    ls = non_increasing_fit(ls)

    grid = np.arange(num_steps, dtype=np.float64)
    out = np.interp(grid, uniq, ls)  # holds the end values outside [uniq[0], uniq[-1]]

    last = uniq[-1]
    if last < num_steps - 1 and len(uniq) >= 2:
        k = min(extend_with, len(uniq))
        slope = np.polyfit(uniq[-k:], ls[-k:], 1)[0]
        slope = min(slope, 0.0)  # never let the extension gain picture
        beyond = grid > last
        out[beyond] = ls[-1] + slope * (grid[beyond] - last)

    return torch.from_numpy(1 / (1 + np.exp(-out))).float()
