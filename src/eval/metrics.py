"""Metrics used by the arena and the benchmark."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.attacks.art_attacks import predict
from src.data.pipeline import Split
from src.models.detector_cnn import ATTACK, BENIGN


def rate(hits: np.ndarray) -> float:
    """Mean of a boolean array, or NaN when it's empty, so "no data" never reads as 0%."""
    return float(np.mean(hits)) if len(hits) else float("nan")


def clean_metrics(model: nn.Module, split: Split) -> dict[str, float]:
    pred = predict(model, split.x)
    return {
        "accuracy": float(accuracy_score(split.y, pred)),
        "macro_f1": float(f1_score(split.y, pred, average="macro")),
        "fpr": rate(pred[split.y == BENIGN] == ATTACK),
        "detection": rate(pred[split.y == ATTACK] == ATTACK),
    }


def detection_by_family(model: nn.Module, split: Split, families: list[str]) -> dict[str, float]:
    pred = predict(model, split.x)
    present = sorted(set(split.family[split.y == ATTACK].tolist()))
    return {families[f]: rate(pred[split.family == f] == ATTACK) for f in present}


def mean_l2(x: np.ndarray, x_adv: np.ndarray) -> float:
    if len(x) == 0:
        return float("nan")
    return float(np.linalg.norm((x_adv - x).reshape(len(x), -1), axis=1).mean())


def sample_attacks(split: Split, n: int, seed: int) -> Split:
    """Return up to n random attack flows, chosen the same way for every model for fair comparison."""
    idx = np.flatnonzero(split.y == ATTACK)
    rng = np.random.default_rng(seed)
    return split.take(np.sort(rng.choice(idx, min(n, len(idx)), replace=False)))
