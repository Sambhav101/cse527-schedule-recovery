"""Q7 tables for the CIFAR linear model: recovered (as-is, extended) from its blind calibration, and wrong (cosine).

    python lab/make_q7_tables.py figures/exp8_cifar10_linear_results.json lab/fid_tables/cifar10_linear.json

The recovered tables use only the calibration results (no answer key), built exactly as in Experiment 7.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiment7_recovered_sampling import DROP_BELOW_LOG_SNR, recovered_points  # noqa: E402
from recovered_table import table_from_levels  # noqa: E402
from schedules import cosine_alpha_bar  # noqa: E402


def build(results_path):
    alpha_bars, steps, reading = recovered_points(results_path)
    tables = {"recovered_as_is": table_from_levels(alpha_bars, steps),
              "recovered_extended": table_from_levels(alpha_bars, steps, min_log_snr=DROP_BELOW_LOG_SNR),
              "wrong_cosine": cosine_alpha_bar()}
    return reading, {tag: [float(v) for v in t] for tag, t in tables.items()}


if __name__ == "__main__":
    reading, tables = build(sys.argv[1])
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(tables))
    print(f"reading {reading}; wrote {list(tables)} to {sys.argv[2]}")
