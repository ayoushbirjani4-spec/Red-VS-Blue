"""Turn feature vectors into 8x8 images and back.

Values go through a signed log, then min-max scaling fitted on training rows. Flow features span
many orders of magnitude: with min-max alone, almost every flow would sit near 0 and one epsilon
would be a huge relative change. With the log, epsilon is roughly a *relative* change instead.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

SIDE = 8
PAD = "__pad"


def snake(names: list[str], side: int = SIDE) -> list[str]:
    """Lay an ordered list out row by row, reversing odd rows.

    Plain row-major order would put each row's last feature far from the next row's first one. A
    snake keeps every consecutive pair in touching pixels.
    """
    if len(names) > side * side:
        raise ValueError("too many features for the image")
    padded = names + [f"{PAD}{i}" for i in range(side * side - len(names))]
    rows = [padded[r * side : (r + 1) * side] for r in range(side)]
    return [n for r, row in enumerate(rows) for n in (row[::-1] if r % 2 else row)]


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def signed_exp(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.expm1(np.abs(x))


@dataclass
class Encoder:
    """`pixels[i]` is the name of the feature at flat pixel position i."""

    pixels: list[str]
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def fit(cls, train: pd.DataFrame, ordered: list[str]) -> "Encoder":
        pixels = snake(ordered)
        values = signed_log(cls._matrix(train, pixels))
        return cls(pixels, values.min(axis=0), values.max(axis=0))

    @staticmethod
    def _matrix(df: pd.DataFrame, pixels: list[str]) -> np.ndarray:
        at = [i for i, p in enumerate(pixels) if not p.startswith(PAD)]
        out = np.zeros((len(df), len(pixels)))
        out[:, at] = df[[pixels[i] for i in at]].to_numpy()
        return out

    def encode(self, df: pd.DataFrame) -> np.ndarray:
        span = np.where(self.high > self.low, self.high - self.low, 1.0)
        scaled = (signed_log(self._matrix(df, self.pixels)) - self.low) / span
        # Values outside the training range are clipped, so the model never sees pixels off [0, 1].
        return np.clip(scaled, 0, 1).astype(np.float32).reshape(-1, 1, SIDE, SIDE)

    def decode(self, images: np.ndarray) -> np.ndarray:
        """Return raw feature values with shape (n, 64), in pixel order."""
        flat = np.asarray(images, dtype=np.float64).reshape(len(images), -1)
        return signed_exp(flat * (self.high - self.low) + self.low)
