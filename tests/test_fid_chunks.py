import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab"))

from fid import load_chunk, save_chunk, to_uint8  # noqa: E402

import torch  # noqa: E402


def test_chunk_roundtrip_missing_and_half_written(tmp_path):
    path = tmp_path / "m_samples_0000.npy"
    assert load_chunk(path) is None  # missing
    array = np.arange(24, dtype=np.uint8).reshape(2, 3, 2, 2)
    save_chunk(path, array)
    assert (load_chunk(path) == array).all()
    assert not list(tmp_path.glob("*.tmp.npy"))  # temporary file renamed away
    path.write_bytes(path.read_bytes()[:20])  # simulate a disconnect mid-write
    assert load_chunk(path) is None


def test_to_uint8_range_and_ends():
    x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0]).view(1, 1, 1, 5)
    assert to_uint8(x).flatten().tolist() == [0, 0, 128, 255, 255]


def test_plan_true_schedule_and_tables(tmp_path):
    import json

    from fid import plan

    assert plan(["models/a", "models/b"]) == [("a", "models/a", None, None), ("b", "models/b", None, None)]
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"x": [0.9, 0.1], "y": [0.8, 0.2]}))
    got = plan(["models/a"], str(f))
    assert [g[0] for g in got] == ["a/x", "a/y"] and got[1][3] == [0.8, 0.2]


def test_plan_second_seed_gets_its_own_keys(tmp_path):
    import json

    from fid import plan

    assert plan(["models/a"], seed=2000) == [("a/seed2000", "models/a", "seed2000", None)]
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"x": [0.9, 0.1]}))
    assert plan(["models/a"], str(f), seed=2000) == [("a/x_seed2000", "models/a", "x_seed2000", [0.9, 0.1])]

