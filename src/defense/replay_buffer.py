"""Replay buffer of every valid adversarial flow so far, stored as one small file per round.

Saving only each round's new flows keeps disk use in line with the number of flows, and a
resumed run gets exactly the same buffer back by reading the files for the rounds it completed.
"""

from pathlib import Path

import numpy as np


class ReplayBuffer:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def add(self, round_id: int, x: np.ndarray) -> None:
        np.savez_compressed(self.folder / f"round_{round_id:03d}.npz", x=x)

    def load(self, up_to: int, since: int = 0) -> np.ndarray:
        """Return every flow from rounds `since` to `up_to`, inclusive."""
        parts = []
        for r in range(since, up_to + 1):
            path = self.folder / f"round_{r:03d}.npz"
            if path.exists():
                with np.load(path) as data:
                    parts.append(data["x"])
        return np.concatenate(parts) if parts else np.zeros((0, 1, 8, 8), dtype=np.float32)
