"""Referee: checks and scores every attack independently. It never trusts what Red reports."""

from dataclasses import dataclass

import numpy as np
from torch import nn

from src.attacks.advgan_train import realism
from src.attacks.art_attacks import predict_proba
from src.data.constraints import FlowConstraints
from src.eval.metrics import mean_l2, rate
from src.models.detector_cnn import ATTACK, BENIGN
from src.models.discriminator import Discriminator

TOL = 1e-5


@dataclass
class AttackBatch:
    x: np.ndarray
    x_adv: np.ndarray
    family: np.ndarray
    method: np.ndarray  # method name for each row, or "league"
    eps: float

    @classmethod
    def join(cls, parts: list["AttackBatch"]) -> "AttackBatch":
        arrays = {k: np.concatenate([getattr(p, k) for p in parts]) for k in ("x", "x_adv", "family")}
        method = np.concatenate([p.method.astype(object) for p in parts])
        return cls(**arrays, method=method, eps=parts[0].eps)


class Referee:
    def __init__(
        self, mask: np.ndarray, constraints: FlowConstraints, families: list[str], quantile: float
    ):
        self.mask, self.constraints = mask, constraints
        self.families, self.quantile = families, quantile

    def check(
        self, batch: AttackBatch, discriminator: Discriminator | None, real: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Return each rule's pass/fail result per flow, plus the overall result under "valid".

        "plausible" is only reported and never affects "valid". Red trains the discriminator, and
        on CIC-IDS2017 it rejected almost every strong attack. Using it to drop attacks hid Blue's
        weaknesses and ended games early. A flow is plausible if it scores at least as high as the
        lowest `quantile` of `real`, which holds unmodified attack flows.
        """
        delta = (batch.x_adv - batch.x).reshape(len(batch.x), -1)
        fixed = self.mask.ravel() == 0
        checks = {
            "mask": (np.abs(delta[:, fixed]) <= TOL).all(axis=1),
            "budget": np.abs(delta).max(axis=1) <= batch.eps + TOL,
            "range": ((batch.x_adv >= 0) & (batch.x_adv <= 1)).reshape(len(delta), -1).all(axis=1),
            "constraints": self.constraints.valid(batch.x, batch.x_adv),
        }
        checks["valid"] = np.logical_and.reduce(list(checks.values()))
        checks["plausible"] = np.ones(len(delta), dtype=bool)
        if discriminator is not None:
            cutoff = np.quantile(realism(discriminator, real), self.quantile)
            checks["plausible"] = realism(discriminator, batch.x_adv) >= cutoff
        return checks

    def score(
        self,
        batch: AttackBatch,
        model: nn.Module,
        discriminator: Discriminator | None,
        real: np.ndarray,
        round_id: int,
    ) -> tuple[list[dict], dict, np.ndarray]:
        """Return (scoreboard rows, round summary, valid flags).

        An attack evades only if it is valid *and* predicted benign. Rates divide by every attack
        tried, so dropped attacks count against Red.
        """
        checks = self.check(batch, discriminator, real)
        valid = checks["valid"]
        p_attack = predict_proba(model, batch.x_adv)[:, ATTACK]
        fooled = predict_proba(model, batch.x_adv).argmax(axis=1) == BENIGN
        evaded = valid & fooled

        rows = []
        for family in sorted(set(batch.family.tolist())):
            for method in sorted(set(batch.method[batch.family == family])):
                here = (batch.family == family) & (batch.method == method)
                rows.append(
                    {
                        "round": round_id,
                        "family": self.families[family],
                        "method": str(method),
                        "eps": batch.eps,
                        "attempted": int(here.sum()),
                        "valid": int((here & valid).sum()),
                        "evaded": int((here & evaded).sum()),
                    }
                )
        missed = np.flatnonzero(evaded)
        in_family = {f: batch.family == f for f in set(batch.family.tolist())}
        summary = {
            "attempted": len(valid),
            "valid_rate": rate(valid),
            "pass_rates": {k: rate(v) for k, v in checks.items() if k != "valid"},
            "evasion_rate": rate(evaded),
            # Blue's detection rate uses valid attacks only, because dropped ones never reach it.
            "detection_rate": rate(~fooled[valid]),
            "detection_by_family": {
                self.families[f]: rate(~fooled[valid & rows_f])
                for f, rows_f in in_family.items()
                if (valid & rows_f).any()
            },
            "mean_l2": mean_l2(batch.x, batch.x_adv),
            "missed_confidence": np.histogram(p_attack[missed], bins=5, range=(0, 1))[0].tolist(),
            # The most confident misses come first, because they show Blue's worst blind spots.
            "missed_ids": missed[np.argsort(p_attack[missed])][:5].tolist(),
        }
        return rows, summary, valid
