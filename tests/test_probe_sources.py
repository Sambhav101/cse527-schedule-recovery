import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab"))

import probe_sources  # noqa: E402
from probe_sources import gradient_images, load_probe_source, noise_images, to_cifar_shape  # noqa: E402


def test_to_cifar_shape_grey_28_becomes_rgb_32_in_range():
    grey = torch.rand(5, 1, 28, 28) * 2 - 1
    out = to_cifar_shape(grey)
    assert out.shape == (5, 3, 32, 32) and out.min() >= -1 and out.max() <= 1
    assert torch.equal(out[:, 0], out[:, 1]) and torch.equal(out[:, 1], out[:, 2])  # the three channels are identical
    colour = torch.rand(2, 3, 32, 32) * 2 - 1
    assert torch.equal(to_cifar_shape(colour), colour)  # a CIFAR-shaped image is left alone


@pytest.mark.parametrize("make", [noise_images, gradient_images])
def test_synthetic_sources_shape_range_seed(make):
    a, b, c = make(8, seed=1), make(8, seed=1), make(8, seed=2)
    assert a.shape == (8, 3, 32, 32) and a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_gradients_are_smooth_and_noise_is_not():
    def roughness(x):  # mean absolute difference between neighbouring pixels
        return (x[..., 1:] - x[..., :-1]).abs().mean().item()

    assert roughness(gradient_images(16)) < 0.1 < roughness(noise_images(16))


def test_mnist_source_is_cifar_shaped():
    out = load_probe_source("mnist", 4, seed=0)  # MNIST test split is on disk in data/
    assert out.shape == (4, 3, 32, 32)


def test_cifar100_source_asks_for_the_cifar100_test_file(monkeypatch):
    seen = {}

    def fake(repo, filename, image_column, label_column="label", **kw):
        seen.update(repo=repo, filename=filename, label_column=label_column)
        return torch.rand(10, 3, 32, 32) * 2 - 1, torch.arange(10)

    monkeypatch.setattr(probe_sources, "load_parquet_images", fake)
    assert load_probe_source("cifar100", 4).shape == (4, 3, 32, 32)
    assert seen == {"repo": "uoft-cs/cifar100", "filename": "cifar100/test-00000-of-00001.parquet",
                    "label_column": "fine_label"}


def test_unknown_source_is_refused():
    with pytest.raises(ValueError):
        load_probe_source("imagenet")


def test_q4_table_lists_finished_runs_only(tmp_path):
    import q4_probes

    summary = {"mixing": "flow", "label_range": 1000, "reading": "velocity", "median_abs_error": 1.1,
               "max_abs_error": 19.9, "order_check": {"ok": True}}
    q4_probes.summary_path(tmp_path, "m", "mnist").write_text(json.dumps(summary))
    lines = q4_probes.table(["models/m"], ["mnist", "noise"], tmp_path)
    assert len(lines) == 2 and "flow/0..1000" in lines[1] and "velocity" in lines[1] and "mnist" in lines[1]
