"""Pick a detection threshold that meets a false-positive target on clean validation flows."""

import numpy as np

from src.attacks.art_attacks import predict_proba
from src.data.pipeline import Split
from src.models.detector_cnn import ATTACK, BENIGN, DefendedDetector

LOW, HIGH = 0.05, 0.95


def threshold_for_fpr(model: DefendedDetector, val: Split, max_fpr: float) -> float:
    """Return the lowest threshold whose false-positive rate on `val` is at most `max_fpr`.

    If no threshold in [0.05, 0.95] meets the target, this returns the highest one allowed.
    """
    original = model.threshold
    model.set_threshold(0.5)  # score flows without the current threshold's shift
    scores = predict_proba(model, val.x[val.y == BENIGN])[:, ATTACK]
    model.set_threshold(original)
    for threshold in np.linspace(LOW, HIGH, 91):
        if (scores >= threshold).mean() <= max_fpr:
            return float(round(threshold, 2))
    return HIGH
