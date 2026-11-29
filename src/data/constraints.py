"""Domain rules a perturbed flow must still satisfy, beyond the mask and epsilon.

Two kinds of rule are checked:
  * min <= mean <= max for each packet-length and timing statistic, in raw units;
  * columns that always hold the same quantity (such as "Avg Fwd Segment Size" and "Fwd Packet
    Length Mean") must stay equal.

A flow is only invalid if the perturbation *introduced* the violation. CIC-IDS2017 has some
inconsistent rows, and Red is not responsible for those. These rules are necessary, not
sufficient: passing them does not prove a flow could exist on a real network.
"""

import numpy as np

from src.data.to_image import Encoder

ORDERED = [
    *[tuple(f"{d} Packet Length {s}" for s in ("Min", "Mean", "Max")) for d in ("Fwd", "Bwd")],
    ("Min Packet Length", "Packet Length Mean", "Max Packet Length"),
    *[tuple(f"{d} IAT {s}" for s in ("Min", "Mean", "Max")) for d in ("Flow", "Fwd", "Bwd")],
    *[tuple(f"{d} {s}" for s in ("Min", "Mean", "Max")) for d in ("Active", "Idle")],
]
ALIASES = [
    ("Fwd Packet Length Mean", "Avg Fwd Segment Size"),
    ("Bwd Packet Length Mean", "Avg Bwd Segment Size"),
    ("Total Length of Fwd Packets", "Subflow Fwd Bytes"),
    ("Total Length of Bwd Packets", "Subflow Bwd Bytes"),
]
TOL = 1e-5  # for comparing scaled values


class FlowConstraints:
    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        at = {name: i for i, name in enumerate(encoder.pixels)}
        # A rule needs at least two of its features in the image.
        groups = [[at[n] for n in names if n in at] for names in ORDERED]
        self.ordered = [g for g in groups if len(g) >= 2]
        # Copying a scaled value between aliases is only valid if both use the same scale.
        self.aliases = [
            (at[a], at[b])
            for a, b in ALIASES
            if a in at
            and b in at
            and np.isclose(encoder.low[at[a]], encoder.low[at[b]])
            and np.isclose(encoder.high[at[a]], encoder.high[at[b]])
        ]

    def _order_broken(self, raw: np.ndarray, group: list[int]) -> np.ndarray:
        values = raw[:, group]
        slack = 1e-3 * (1 + np.abs(values).max(axis=1))
        return (np.diff(values, axis=1) < -slack[:, None]).any(axis=1)

    def valid(self, x: np.ndarray, x_adv: np.ndarray) -> np.ndarray:
        """Return True for each row where x_adv breaks no rule that x satisfied."""
        flat, flat_adv = x.reshape(len(x), -1), x_adv.reshape(len(x), -1)
        raw, raw_adv = self.encoder.decode(x), self.encoder.decode(x_adv)
        ok = np.ones(len(x), dtype=bool)
        for group in self.ordered:
            ok &= ~(self._order_broken(raw_adv, group) & ~self._order_broken(raw, group))
        for a, b in self.aliases:
            was_equal = np.abs(flat[:, a] - flat[:, b]) < TOL
            ok &= ~(was_equal & (np.abs(flat_adv[:, a] - flat_adv[:, b]) >= TOL))
        return ok

    def repair(self, x: np.ndarray, x_adv: np.ndarray) -> np.ndarray:
        """Fix violations without leaving the mask or the epsilon ball.

        A group that breaks its ordering goes back to its original values, so its perturbation is
        zero. The second alias then copies the first, whose change is already within budget.
        No feature is in two ordering groups, and the second alias is never in one, so fixing one
        rule cannot break another.
        """
        flat, out = x.reshape(len(x), -1), x_adv.reshape(len(x), -1).copy()
        raw, raw_adv = self.encoder.decode(x), self.encoder.decode(x_adv)
        for group in self.ordered:
            bad = self._order_broken(raw_adv, group) & ~self._order_broken(raw, group)
            out[np.ix_(bad, group)] = flat[np.ix_(bad, group)]
        for a, b in self.aliases:
            was_equal = np.abs(flat[:, a] - flat[:, b]) < TOL
            # Copy the change, not the value: the originals may differ by float rounding.
            out[was_equal, b] = flat[was_equal, b] + (out[was_equal, a] - flat[was_equal, a])
        return np.clip(out, 0, 1).reshape(x.shape)
