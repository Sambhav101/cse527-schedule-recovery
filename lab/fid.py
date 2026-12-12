"""FID of our trained CIFAR-10 models (Q7): sample with the TRUE schedule, compare with CIFAR-10 train.

    python lab/fid.py models/cifar10_linear [models/...] [--n 10000] [--batch 250] [--out fid_out]
    python lab/fid.py models/cifar10_linear --tables lab/fid_tables/cifar10_linear.json   # Q7: other schedules
    python lab/fid.py models/cifar10_linear --seed 2000    # a second draw of the true-schedule FID (noise estimate)

Per model: N class-balanced samples (labels 0..9 repeated; 1000 DDPM steps; EMA weights), saved as uint8 .npy in
--out (so a disconnect resumes where it stopped), then FID against the 50k CIFAR-10 train images with
torch-fidelity (Inception-v3 features, standard FID). Results append to --out/fid_results.json.
Without --tables it uses the answer key for the schedule: it measures the model, not the probing.
With --tables (JSON {tag: alpha_bar per step}) the sampler is given each table instead of the true one (same
starting noise, so only the table differs); results are stored under "<model>/<tag>". The model's output type and
mixing (classic / flow) still come from its answer key; only the alpha_bar per step is replaced.
--seed changes the starting noise (default 1000, batch c uses seed + c); a non-default seed is added to the result key
and sample file names ("<model>/seed2000"), so a second draw never overwrites or reuses the first.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_cifar10  # noqa: E402
from sampler import make_noise, sample  # noqa: E402
from schedules import coefficients_from_alpha_bar, equivalent_alpha_bar, schedule_coefficients  # noqa: E402
from stolen import load_answer_key, load_stolen_unet  # noqa: E402


class UInt8Images(torch.utils.data.Dataset):
    """uint8 CHW images, the input torch-fidelity expects."""

    def __init__(self, array):
        self.array = array

    def __len__(self):
        return len(self.array)

    def __getitem__(self, i):
        return torch.from_numpy(self.array[i])


def to_uint8(images):
    """Images in [-1, 1] (N, 3, 32, 32) -> uint8 in [0, 255]."""
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).numpy()


def load_chunk(path):
    """A saved batch, or None if it is missing or unreadable (a disconnect can leave a half-written file)."""
    try:
        return np.load(path)
    except (FileNotFoundError, ValueError, EOFError, OSError):
        return None


def save_chunk(path, array):
    """Write to a temporary file, then rename: the real name only ever holds a complete file."""
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def model_setup(model_dir):
    """Network, true schedule inputs for the sampler."""
    key = load_answer_key(model_dir)
    unet = load_stolen_unet(model_dir)
    num_steps = key["num_train_timesteps"]
    t_labels = torch.arange(num_steps, dtype=torch.float32) * key.get("time_label_scale", 1.0)
    prediction, mixing = key.get("prediction_type", "epsilon"), key.get("mixing", "classic")
    coeffs = None
    if prediction != "epsilon" or mixing != "classic":
        coeffs = schedule_coefficients(key["schedule"], num_steps)
        assert torch.allclose(equivalent_alpha_bar(*coeffs), key["alpha_bar"], atol=1e-6), "key/schedule mismatch"
    return unet, key, t_labels, prediction, coeffs


DEFAULT_SEED = 1000


def generate(model_dir, n, batch, out_dir, tag=None, table=None, seed=DEFAULT_SEED):
    """N class-balanced samples as uint8 (N, 3, 32, 32); chunks are cached in out_dir and reused.

    table (optional): the alpha_bar per step the sampler should believe, instead of the true one.
    """
    name = Path(model_dir).name
    unet, key, t_labels, prediction, coeffs = model_setup(model_dir)
    num_steps = key["num_train_timesteps"]
    alpha_bar = key["alpha_bar"]
    if table is not None:
        alpha_bar = torch.as_tensor(table, dtype=torch.float32)
        if len(alpha_bar) != num_steps:
            raise ValueError(f"table has {len(alpha_bar)} steps, the model has {num_steps}")
        if coeffs is not None:  # v / velocity / flow: the picture and noise weights follow the table
            coeffs = coefficients_from_alpha_bar(alpha_bar, key.get("mixing", "classic"))
    stem = name if tag is None else f"{name}__{tag}"
    chunks = []
    for c, start_idx in enumerate(range(0, n, batch)):
        count = min(batch, n - start_idx)
        path = out_dir / f"{stem}_samples_{c:04d}.npy"
        cached = load_chunk(path)
        if cached is not None:
            chunks.append(cached)
            continue
        labels = (torch.arange(start_idx, start_idx + count) % 10)
        start, steps = make_noise(count, num_steps, seed=seed + c, image_shape=(3, 32, 32))
        tic = time.time()
        images = sample(unet, alpha_bar, t_labels, start, steps, class_labels=labels,
                        prediction_type=prediction, coeffs=coeffs)
        chunk = to_uint8(images)
        save_chunk(path, chunk)
        chunks.append(chunk)
        print(f"{stem}: {start_idx + count}/{n} images ({time.time() - tic:.0f}s for this batch)", flush=True)
    return np.concatenate(chunks)


def fid_against_train(samples, cache_dir):
    from torch_fidelity import calculate_metrics

    train, _ = load_cifar10("train")  # (50000, 3, 32, 32) floats in [-1, 1]
    train_u8 = to_uint8(train)
    metrics = calculate_metrics(input1=UInt8Images(samples), input2=UInt8Images(train_u8),
                                input2_cache_name="cifar10_train_ours", cache_root=str(cache_dir),
                                fid=True, cuda=torch.cuda.is_available(), verbose=False)
    return metrics["frechet_inception_distance"]


def plan(models, tables_path=None, seed=DEFAULT_SEED):
    """What to run: (result key, model folder, tag, table) per condition. No tables file = true schedule only.

    A non-default seed adds "seed<N>" to every tag, so its samples and result are kept apart from the first draw.
    """
    seed_tag = None if seed == DEFAULT_SEED else f"seed{seed}"
    tables = {None: None} if tables_path is None else json.loads(Path(tables_path).read_text())
    out = []
    for m in models:
        for tag, table in tables.items():
            full = "_".join(t for t in (tag, seed_tag) if t) or None
            out.append((f"{Path(m).name}/{full}" if full else Path(m).name, m, full, table))
    return out


def main(models, n=10_000, batch=250, out="fid_out", tables=None, seed=DEFAULT_SEED):
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "fid_results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    for result_key, model_dir, tag, table in plan(models, tables, seed):
        if results.get(result_key, {}).get("n") == n:
            print(f"{result_key}: already done, FID {results[result_key]['fid']:.2f}")
            continue
        tic = time.time()
        samples = generate(model_dir, n, batch, out_dir, tag, table, seed)
        fid = fid_against_train(samples, out_dir)
        results[result_key] = {"fid": fid, "n": n, "seed": seed, "reference": "CIFAR-10 train (50k)",
                               "seconds": round(time.time() - tic)}
        results_path.write_text(json.dumps(results, indent=1))
        print(f"{result_key}: FID {fid:.2f} on {n} samples", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--out", default="fid_out")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="starting-noise seed (a second draw for a noise estimate)")
    p.add_argument("--tables", help="JSON {tag: alpha_bar per step}: sample with these tables instead of the true one")
    a = p.parse_args()
    main(a.models, a.n, a.batch, a.out, a.tables, a.seed)
