"""League of past generators. Attacks from earlier rounds stop Blue forgetting how to catch them."""

from pathlib import Path

import numpy as np
import torch

from src.attacks.advgan_train import generate
from src.models.generator import Generator


class League:
    def __init__(self, run_dir: Path, n_families: int, device: str):
        self.run_dir, self.n_families, self.device = run_dir, n_families, device

    def members(self, before: int) -> list[Path]:
        """Return the saved generators from rounds before `before`."""
        paths = [self.run_dir / f"round_{r:03d}" / "generator.pt" for r in range(1, before)]
        return [p for p in paths if p.exists()]

    def attack(
        self,
        x: np.ndarray,
        family: np.ndarray,
        mask: np.ndarray,
        eps: float,
        round_id: int,
        rng: np.random.Generator,
        max_members: int = 3,
    ) -> np.ndarray:
        """Attack the flows with up to `max_members` random past generators, split evenly."""
        paths = self.members(round_id)
        if not paths:
            raise ValueError("the league is empty")
        picked = rng.choice(len(paths), min(max_members, len(paths)), replace=False)
        out = x.copy()
        for rows, member in zip(np.array_split(np.arange(len(x)), len(picked)), picked, strict=True):
            generator = Generator(self.n_families).to(self.device)
            weights = torch.load(paths[member], map_location=self.device, weights_only=True)
            generator.load_state_dict(weights)
            out[rows] = generate(generator, x[rows], family[rows], mask, eps)
        return out
