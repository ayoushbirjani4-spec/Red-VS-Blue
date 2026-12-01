"""The data pipeline must not leak, and it must encode, mask and constrain flows correctly."""

import numpy as np
import pandas as pd
import pytest

from src.data.clean import family_of, load_flows, row_hash
from src.data.constraints import FlowConstraints
from src.data.mask import build_mask
from src.data.pipeline import _drop_repeated_images
from src.data.splits import SPLITS, make_splits
from src.data.to_image import Encoder, snake


def test_labels_map_to_families_and_unknown_labels_fail():
    assert family_of(" Web Attack \x96 XSS") == "web_attack"
    assert family_of("Web Attack ï¿½ Sql Injection") == "web_attack"
    assert family_of("DoS GoldenEye") == "dos"
    assert family_of("DDoS") == "ddos"
    with pytest.raises(ValueError, match="unknown"):
        family_of("Mystery")


def test_cleaning_removes_planted_flaws(cfg):
    from pathlib import Path

    _, family, stats = load_flows(Path(cfg["data"]["raw_zip"]), 10_000, 10_000, seed=0)
    assert stats["rows_invalid"] == 10
    assert len(family) == stats["rows_read"] - 10 - 50  # 10 invalid rows, then 50 duplicates
    assert stats["synthetic"] is True


def test_result_does_not_depend_on_how_many_rows_are_read_at_a_time(cfg, monkeypatch):
    from pathlib import Path

    def read(rows: int):
        monkeypatch.setattr("src.data.clean.CHUNK_ROWS", rows)
        return load_flows(Path(cfg["data"]["raw_zip"]), 200, 500, seed=0)[:2]

    (few, few_family), (many, many_family) = read(37), read(100_000)
    pd.testing.assert_frame_equal(few, many)
    assert few_family.tolist() == many_family.tolist()


def test_row_hash_depends_on_content_and_seed():
    df = pd.DataFrame({"a": [1.0, 1.0, 2.0], "b": [0.0, 0.0, 5.0]})
    h = row_hash(df, seed=0)
    assert h[0] == h[1] != h[2]
    assert not np.array_equal(h, row_hash(df, seed=1))


def test_holdout_family_is_only_in_holdout(data):
    bot = data.families.index(data.meta["holdout_family"])
    for name in SPLITS:
        assert not (data[name].family == bot).any()
    assert (data["holdout"].family == bot).all()


def test_no_image_is_in_two_splits(data):
    seen: dict[bytes, str] = {}
    for name in (*SPLITS, "holdout"):
        for row in data[name].x:
            assert seen.setdefault(row.tobytes(), name) == name


def test_repeated_images_are_removed_from_later_splits():
    a, b, c = (np.full((1, 8, 8), v, dtype=np.float32) for v in (0.1, 0.2, 0.3))
    images = {
        "train": np.stack([a, a, b]),
        "val": np.stack([b, c]),
        "test": np.stack([c]),
        "bench": np.stack([a]),
        "holdout": np.stack([c]),
    }
    keep = {k: v.tolist() for k, v in _drop_repeated_images(images).items()}
    assert keep == {
        "train": [True, False, True],
        "val": [False, True],
        "test": [False],
        "bench": [False],
        "holdout": [False],
    }


def test_splits_have_the_right_sizes_even_with_tiny_families():
    family = np.array(["benign"] * 1000 + ["dos"] * 500 + ["heartbleed"] * 3 + ["bot"] * 40)
    parts = make_splits(family, "bot", seed=0)
    total = 1503
    for name, share in zip(SPLITS, (0.60, 0.10, 0.15, 0.15), strict=True):
        assert abs(len(parts[name]) / total - share) < 0.01
    combined = np.concatenate([parts[n] for n in SPLITS])
    assert len(set(combined.tolist())) == len(combined) == total


def test_snake_keeps_neighbours_touching():
    names = [f"f{i}" for i in range(64)]
    layout = snake(names)
    where = {n: divmod(i, 8) for i, n in enumerate(layout)}
    for a, b in zip(names[:-1], names[1:], strict=True):
        (r1, c1), (r2, c2) = where[a], where[b]
        assert abs(r1 - r2) + abs(c1 - c2) == 1


def test_encoding_uses_training_range_and_reverses():
    train = pd.DataFrame({"a": [0.0, 1e6], "b": [-5.0, 5.0], "c": [1.0, 2.0]})
    encoder = Encoder.fit(train, ["a", "b", "c"])
    assert encoder.encode(train).min() >= 0 and encoder.encode(train).max() <= 1
    outside = encoder.encode(pd.DataFrame({"a": [1e12], "b": [-99.0], "c": [1.5]}))
    assert outside.max() == 1 and outside.min() == 0
    inside = pd.DataFrame({"a": [1234.0], "b": [-2.0], "c": [1.5]})
    decoded = encoder.decode(encoder.encode(inside))[0]
    for name in inside.columns:
        assert decoded[encoder.pixels.index(name)] == pytest.approx(inside[name][0], rel=1e-3)


def test_mask_fixes_everything_it_should(data):
    fixed = ["Destination Port", "SYN Flag Count", "Total Fwd Packets", "Fwd Header Length", "__pad0",
             "Init_Win_bytes_forward", "Protocol", "min_seg_size_forward"]  # fmt: skip
    free = ["Flow Duration", "Flow IAT Mean", "Fwd Packet Length Max", "Idle Std", "Flow Bytes/s"]
    names = fixed + free
    mask = build_mask(names + [f"x{i}" for i in range(64 - len(names))]).ravel()
    assert mask[: len(fixed)].sum() == 0
    assert mask[len(fixed) : len(names)].sum() == len(free)
    assert data.mask.shape == (1, 8, 8) and 0 < data.mask.sum() < 64


def test_repair_makes_flows_valid_without_leaving_the_budget(data):
    constraints = FlowConstraints(data.encoder)
    assert constraints.ordered and constraints.aliases
    x = data["train"].x[data["train"].y == 1][:300]
    eps = 0.15
    noise = np.random.default_rng(0).uniform(-eps, eps, x.shape).astype(np.float32)
    broken = np.clip(x + noise * data.mask, 0, 1)
    assert constraints.valid(x, x).all()
    assert constraints.valid(x, broken).mean() < 0.5  # random noise usually breaks a rule
    fixed = constraints.repair(x, broken)
    assert constraints.valid(x, fixed).all()
    assert np.abs(fixed - x).max() <= eps + 1e-6
    assert np.abs((fixed - x) * (1 - data.mask)).max() == 0
