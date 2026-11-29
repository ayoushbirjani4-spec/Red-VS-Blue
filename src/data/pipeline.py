"""Build the processed dataset end to end: python -m src.data.pipeline --config configs/cpu.yaml"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.config import load_config, resolve
from src.data.clean import load_flows
from src.data.mask import build_mask
from src.data.select_features import order_by_correlation, select_features
from src.data.splits import SPLITS, make_splits
from src.data.to_image import Encoder


@dataclass
class Split:
    x: np.ndarray  # float32 (n, 1, 8, 8) in [0, 1]
    y: np.ndarray  # 0 = benign, 1 = attack
    family: np.ndarray  # index into Dataset.families

    def take(self, idx: np.ndarray) -> "Split":
        return Split(self.x[idx], self.y[idx], self.family[idx])


@dataclass
class Dataset:
    splits: dict[str, Split]
    mask: np.ndarray
    encoder: Encoder
    families: list[str]
    meta: dict

    def __getitem__(self, name: str) -> Split:
        return self.splits[name]

    @property
    def synthetic(self) -> bool:
        return bool(self.meta["synthetic"])

    def fingerprint(self) -> str:
        """Identify this exact processed data, so results from different data are never combined."""
        digest = hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode())
        for name in sorted(self.splits):
            digest.update(self[name].x.tobytes())
        return digest.hexdigest()[:16]


def _drop_repeated_images(images: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return, per split, which rows are the first occurrence of their image across all splits.

    Rows with different raw values can still become the same image, for example when they differ
    only in features that were not selected. Without this step, test images could also be in train.
    """
    seen: set[bytes] = set()
    keep = {}
    for name in (*SPLITS, "holdout"):
        flags = []
        for row in images[name]:
            key = row.tobytes()
            flags.append(key not in seen)
            seen.add(key)
        keep[name] = np.array(flags, dtype=bool)
    return keep


def build(cfg: dict) -> Path:
    d, seed = cfg["data"], cfg["seed"]
    out = resolve(d["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    df, family, stats = load_flows(resolve(d["raw_zip"]), d["class_cap"], d["benign_cap"], seed)
    index = make_splits(family, d["holdout_family"], seed)
    y = (family != "benign").astype(np.int64)

    train = df.iloc[index["train"]]
    names, mi = select_features(train, y[index["train"]], d["n_features"], d["mi_sample"], seed)
    ordered = order_by_correlation(train[names])
    encoder = Encoder.fit(train, ordered)

    families = ["benign", *sorted(set(family.tolist()) - {"benign"})]
    family_id = np.array([families.index(f) for f in family], dtype=np.int64)
    images = {name: encoder.encode(df.iloc[idx]) for name, idx in index.items()}
    keep = _drop_repeated_images(images)

    stats["images_removed_as_repeats"] = {k: int((~v).sum()) for k, v in keep.items()}
    stats["split_sizes"] = {k: int(v.sum()) for k, v in keep.items()}
    for name, idx in index.items():
        k = keep[name]
        np.save(out / f"{name}_x.npy", images[name][k])
        np.save(out / f"{name}_y.npy", y[idx][k])
        np.save(out / f"{name}_family.npy", family_id[idx][k])

    mask = build_mask(encoder.pixels)
    np.save(out / "mutability_mask.npy", mask)
    meta = {
        "synthetic": stats.pop("synthetic"),
        "seed": seed,
        "families": families,
        "holdout_family": d["holdout_family"],
        "pixels": encoder.pixels,
        "low": encoder.low.tolist(),
        "high": encoder.high.tolist(),
        "mutable": [p for p, m in zip(encoder.pixels, mask.ravel(), strict=True) if m],
        "mutual_information": mi,
        "data_config": d,
        "stats": stats,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load(cfg: dict) -> Dataset:
    path = resolve(cfg["data"]["processed_dir"])
    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"no processed data in {path}; run python -m src.data.pipeline first")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    splits = {
        name: Split(*(np.load(path / f"{name}_{part}.npy") for part in ("x", "y", "family")))
        for name in (*SPLITS, "holdout")
    }
    encoder = Encoder(meta["pixels"], np.array(meta["low"]), np.array(meta["high"]))
    return Dataset(splits, np.load(path / "mutability_mask.npy"), encoder, meta["families"], meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    cfg = load_config(parser.parse_args().config)
    out = build(cfg)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    print(json.dumps({"synthetic": meta["synthetic"], **meta["stats"]}, indent=2))
    print(f"{len(meta['mutable'])} of 64 pixels can be changed; saved to {out}")


if __name__ == "__main__":
    main()
