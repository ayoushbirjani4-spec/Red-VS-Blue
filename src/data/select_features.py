"""Pick the most informative features and order them so that related ones are neighbours.

Both steps see training rows only. Fitting them on all rows would leak test data.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_selection import mutual_info_classif


def select_features(
    train: pd.DataFrame, y: np.ndarray, k: int, sample: int, seed: int
) -> tuple[list[str], dict[str, float]]:
    """Return the top-k non-constant features by mutual information with the binary label."""
    candidates = [c for c in train.columns if train[c].nunique() > 1]
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(train), min(sample, len(train)), replace=False)
    scores = mutual_info_classif(train[candidates].to_numpy()[rows], y[rows], random_state=seed)
    ranked = sorted(zip(candidates, scores, strict=True), key=lambda p: (-p[1], p[0]))[:k]
    return [name for name, _ in ranked], {name: float(score) for name, score in ranked}


def order_by_correlation(train: pd.DataFrame) -> list[str]:
    """Order features by hierarchical clustering on absolute Spearman correlation."""
    if train.shape[1] < 3:
        return list(train.columns)
    ranks = train.rank().to_numpy()
    corr = np.nan_to_num(np.abs(np.corrcoef(ranks, rowvar=False)))
    distance = np.clip(1 - (corr + corr.T) / 2, 0, 1)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="average", optimal_ordering=True)
    return [train.columns[i] for i in leaves_list(tree)]
