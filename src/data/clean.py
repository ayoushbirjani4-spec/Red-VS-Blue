"""Stream CIC-IDS2017 CSVs out of the zip, clean them, and keep a bounded sample per family.

The full dataset is about 2.8M rows, so nothing is extracted to disk or held in memory whole.
Rows are ranked by a seeded hash of their features and the lowest-ranked `cap` rows per family
are kept. That gives a uniform sample of *unique* rows, independent of file order: identical rows
share a hash, so removing duplicates needs no second pass.
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SYNTHETIC_MARKER = "SYNTHETIC.txt"
CHUNK_ROWS = 20_000  # rows read at a time: affects memory use and speed, never the result
HASH = "__hash"


def family_of(label: str) -> str:
    """Map a raw label to its attack family. Unknown labels fail loudly instead of being guessed."""
    name = label.strip().lower()
    if name == "benign":
        return "benign"
    if name.startswith("web attack"):  # the dash after this is mis-encoded in the published files
        return "web_attack"
    if name.startswith("dos "):
        return "dos"
    exact = {
        "ddos": "ddos",
        "portscan": "portscan",
        "ftp-patator": "brute_force",
        "ssh-patator": "brute_force",
        "bot": "bot",
        "infiltration": "infiltration",
        "heartbleed": "heartbleed",
    }
    if name not in exact:
        raise ValueError(f"unknown CIC-IDS2017 label: {label!r}")
    return exact[name]


def row_hash(features: pd.DataFrame, seed: int) -> np.ndarray:
    """Seeded 64-bit row hash (pandas hash, then a splitmix64 finaliser to mix in the seed)."""
    h = pd.util.hash_pandas_object(features, index=False).to_numpy(dtype=np.uint64)
    with np.errstate(over="ignore"):
        h = h + np.uint64((seed + 1) * 0x9E3779B97F4A7C15 % 2**64)
        h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return h ^ (h >> np.uint64(31))


def _clean_chunk(chunk: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    chunk.columns = [c.strip() for c in chunk.columns]
    chunk = chunk.drop(columns=["Fwd Header Length.1"], errors="ignore")  # repeated column upstream
    if "Label" not in chunk:
        raise ValueError("CSV has no 'Label' column")
    labels = chunk.pop("Label")
    features = chunk.apply(pd.to_numeric, errors="coerce").astype(np.float64)
    ok = np.isfinite(features.to_numpy()).all(axis=1) & labels.notna().to_numpy()
    return features[ok] + 0.0, labels[ok].astype(str)  # + 0.0 turns -0.0 into 0.0 before hashing


def load_flows(zip_path: Path, class_cap: int, benign_cap: int, seed: int):
    """Return (features, family, stats)."""
    if not zip_path.exists():
        raise FileNotFoundError(
            f"{zip_path} not found. Get MachineLearningCSV.zip from "
            "https://cicresearch.ca/CICDataset/CIC-IDS-2017/ (see README.md)."
        )
    pools: dict[str, pd.DataFrame] = {}
    stats = {"rows_read": 0, "rows_invalid": 0, "files": []}
    columns = None
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        stats["synthetic"] = SYNTHETIC_MARKER in names
        for name in sorted(n for n in names if n.lower().endswith(".csv")):
            stats["files"].append(Path(name).name)
            with archive.open(name) as handle:
                reader = pd.read_csv(handle, chunksize=CHUNK_ROWS, encoding="latin-1", low_memory=False)
                for chunk in reader:
                    n_read = len(chunk)
                    features, labels = _clean_chunk(chunk)
                    stats["rows_read"] += n_read
                    stats["rows_invalid"] += n_read - len(features)
                    if columns is None:
                        columns = list(features.columns)
                    elif set(columns) != set(features.columns):
                        raise ValueError(f"{name} has different columns from the other files")
                    if features.empty:
                        continue
                    features = features[columns].copy()
                    features[HASH] = row_hash(features, seed)
                    families = labels.map({v: family_of(v) for v in labels.unique()})
                    for family, part in features.groupby(families.to_numpy()):
                        cap = benign_cap if family == "benign" else class_cap
                        pool = pd.concat([pools[family], part]) if family in pools else part
                        pools[family] = pool.drop_duplicates(HASH).sort_values(HASH).head(cap)
    if not pools:
        raise ValueError(f"{zip_path} contains no usable CSV rows")

    # Sort the families. Otherwise their order, and so the splits, would depend on CHUNK_ROWS.
    pools = dict(sorted(pools.items()))
    family = np.concatenate([[k] * len(v) for k, v in pools.items()])
    data = pd.concat(pools.values(), ignore_index=True)
    # The same features under two families is contradictory ground truth, so drop every copy.
    conflict = data[HASH].duplicated(keep=False).to_numpy()
    stats["rows_conflicting"] = int(conflict.sum())
    data, family = data[~conflict].drop(columns=HASH).reset_index(drop=True), family[~conflict]
    names, counts = np.unique(family, return_counts=True)
    stats["kept_per_family"] = {str(n): int(c) for n, c in zip(names, counts, strict=True)}
    return data, family, stats
