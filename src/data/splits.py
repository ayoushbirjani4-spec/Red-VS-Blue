"""Stratified 60/10/15/15 split. The held-out attack family never enters any of the four parts."""

import numpy as np
from sklearn.model_selection import train_test_split

SPLITS = ("train", "val", "test", "bench")
FRACTIONS = (0.60, 0.10, 0.15, 0.15)
MIN_STRATUM = 20


def make_splits(family: np.ndarray, holdout_family: str, seed: int) -> dict[str, np.ndarray]:
    """Return row indices for each split, plus `holdout`."""
    holdout = np.flatnonzero(family == holdout_family)
    if len(holdout) == 0:
        raise ValueError(f"held-out family {holdout_family!r} has no rows")
    rest = np.flatnonzero(family != holdout_family)

    # Heartbleed and Infiltration have too few rows to stratify on their own.
    strata = family[rest].astype(object)
    names, counts = np.unique(family[rest], return_counts=True)
    strata[np.isin(family[rest], names[counts < MIN_STRATUM])] = "rare"
    if 0 < (strata == "rare").sum() < MIN_STRATUM:
        strata[strata == "rare"] = names[counts.argmax()]
    strata = strata.astype(str)

    out, remaining, left = {}, np.arange(len(rest)), 1.0
    for name, fraction in zip(SPLITS[:-1], FRACTIONS[:-1], strict=True):
        part, remaining = train_test_split(
            remaining, train_size=fraction / left, stratify=strata[remaining], random_state=seed
        )
        out[name] = rest[np.sort(part)]
        left -= fraction
    out["bench"] = rest[np.sort(remaining)]
    out["holdout"] = holdout
    return out
