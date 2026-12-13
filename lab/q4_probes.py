"""Q4: does calibration still recover the schedule when the probe images are not CIFAR-10 test images?

    python lab/q4_probes.py [--models models/cifar10_linear ...] [--sources cifar10 mnist ...] [--out figures/q4]

For every (model, probe source): the same blind calibration as Experiment 8 (setup search, empty label, 40 levels,
64 images), with only the clean probe images replaced. Sources: cifar10 (the Exp 8 baseline, a reproducibility check),
cifar100, mnist, noise, gradient (see probe_sources.py), and own = the model's own samples, drawn with the
recovered-as-is table in lab/fid_tables (recovered blind from the CIFAR-10 probes; the output type and mixing used for
sampling come from the answer key, but Exp 8 recovered them correctly). Results: <out>/q4_<model>_<source>_summary.json,
plus the usual plots; finished runs are skipped, so a disconnect resumes. The answer key is used only for grading.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import experiment2_calibration  # noqa: E402
import fid  # noqa: E402
from probe_sources import SOURCES, load_probe_source  # noqa: E402
from train import empty_label  # noqa: E402

DEFAULT_MODELS = ["models/cifar10_linear", "models/cifar10_flow_velocity"]
ALL_SOURCES = (*SOURCES, "own")


def own_samples(model_dir, n, out_dir):
    """The model's own images (class-balanced), sampled with its recovered-as-is table. (n, 3, 32, 32) in [-1, 1]."""
    name = Path(model_dir).name
    table = json.loads((Path(__file__).parent / "fid_tables" / f"{name}.json").read_text())["recovered_as_is"]
    return torch.from_numpy(fid.generate(model_dir, n, n, out_dir, tag="own_probe", table=table)).float() / 127.5 - 1


def summary_path(out_dir, name, source):
    return Path(out_dir) / f"q4_{name}_{source}_summary.json"


def run(model_dirs, sources, out="figures/q4", n=64, levels=40, seed=0):
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model_dir in model_dirs:
        name = Path(model_dir).name
        for source in sources:
            if summary_path(out_dir, name, source).exists():
                print(f"=== {name} / {source}: already done ===")
                continue
            print(f"=== {name} / {source} ===", flush=True)
            tic = time.time()
            x0 = own_samples(model_dir, n, out_dir) if source == "own" else load_probe_source(source, n, seed)
            experiment2_calibration.main(model=str(model_dir), class_label=empty_label(), num_levels=levels,
                                         seed=seed, out_dir=str(out_dir), prefix=f"q4_{name}_{source}",
                                         search_setup=True, probe_images=x0)
            print(f"{name} / {source}: {time.time() - tic:.0f}s", flush=True)
    return table(model_dirs, sources, out_dir)


def table(model_dirs, sources, out_dir):
    """One line per finished run: setup found, output type, error against the answer key, order check."""
    lines = [f"{'model':24s} {'probes':9s} {'setup':14s} {'reading':9s} {'median':>7s} {'max':>7s}  order"]
    for model_dir in model_dirs:
        name = Path(model_dir).name
        for source in sources:
            path = summary_path(out_dir, name, source)
            if not path.exists():
                continue
            s = json.loads(path.read_text())
            lines.append(f"{name:24s} {source:9s} {s['mixing'] + '/0..' + str(s['label_range']):14s} {s['reading']:9s} "
                         f"{s['median_abs_error']:7.1f} {s['max_abs_error']:7.1f}  "
                         f"{'OK' if s['order_check']['ok'] else 'WARNING'}")
    print("\n".join(lines))
    return lines


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    p.add_argument("--sources", nargs="+", default=list(ALL_SOURCES), choices=ALL_SOURCES)
    p.add_argument("--out", default="figures/q4")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--levels", type=int, default=40)
    a = p.parse_args()
    run(a.models, a.sources, a.out, a.n, a.levels)
