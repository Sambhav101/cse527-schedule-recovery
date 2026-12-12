"""Q7 tables for a CIFAR model: recovered (as-is, extended) from its blind calibration, and a wrong schedule.

    python lab/make_q7_tables.py figures/exp8_cifar10_linear_results.json lab/fid_tables/cifar10_linear.json
    python lab/make_q7_tables.py figures/exp8_cifar10_flow_velocity_results.json lab/fid_tables/cifar10_flow_velocity.json linear

The recovered tables use only the calibration results (no answer key), built exactly as in Experiment 7.
The wrong table (third argument, default cosine) is a named schedule; pick one far from the model's true table
(cosine is close to the flow model's, so that one is given linear).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiment7_recovered_sampling import DROP_BELOW_LOG_SNR, recovered_points  # noqa: E402
from recovered_table import table_from_levels  # noqa: E402
from schedules import CLASSIC_SCHEDULES  # noqa: E402


def build(results_path, wrong="cosine"):
    alpha_bars, steps, reading = recovered_points(results_path)
    tables = {"recovered_as_is": table_from_levels(alpha_bars, steps),
              "recovered_extended": table_from_levels(alpha_bars, steps, min_log_snr=DROP_BELOW_LOG_SNR),
              f"wrong_{wrong}": CLASSIC_SCHEDULES[wrong]()}
    return reading, {tag: [float(v) for v in t] for tag, t in tables.items()}


if __name__ == "__main__":
    reading, tables = build(sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else "cosine")
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(json.dumps(tables))
    print(f"reading {reading}; wrote {list(tables)} to {sys.argv[2]}")
