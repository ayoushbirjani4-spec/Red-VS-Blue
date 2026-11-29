"""FGSM, PGD, Boundary and C&W from ART, all restricted to the mutability mask.

ART's FGSM and PGD accept a mask, but Boundary and C&W don't. Running those two unmasked and
restoring the fixed features afterwards would undo most of what they found, so a fragile detector
would look robust. Each one searches inside the mask instead:

  * C&W: `GradientMasked` returns the same values but sends no gradient to fixed features.
  * Boundary: `Pinned` puts the original fixed features back into every query.

C&W and Boundary minimise L2 distance, often by changing a few features a lot. Clipping that to a
small L-infinity budget breaks attacks that work (in one test, detection rose from 0% to 78%). The
benchmark therefore gives them an L2 budget (norm="l2") of eps * sqrt(number of changeable
features). That is the smallest L2 ball containing the whole masked L-infinity ball, so these
attacks can make every change PGD can. ART's L-infinity C&W was tried too, but never evaded even
a fragile detector, so it would have overstated robustness.
"""

import numpy as np
import torch
from art.attacks.evasion import (
    BoundaryAttack,
    CarliniL2Method,
    FastGradientMethod,
    ProjectedGradientDescentPyTorch,
)
from art.estimators.classification import PyTorchClassifier
from torch import nn

from src.models.detector_cnn import ATTACK, BENIGN

ART_METHODS = ("fgsm", "pgd", "boundary", "cw")


class GradientMasked(nn.Module):
    def __init__(self, model: nn.Module, mask: np.ndarray):
        super().__init__()
        self.model = model
        self.register_buffer("mask", torch.as_tensor(mask))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x * self.mask + (x * (1 - self.mask)).detach())


class Pinned(nn.Module):
    def __init__(self, model: nn.Module, x_ref: np.ndarray, mask: np.ndarray):
        super().__init__()
        self.model = model
        self.register_buffer("mask", torch.as_tensor(mask))
        self.register_buffer("fixed", torch.as_tensor(x_ref * (1 - mask)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x.float() * self.mask + self.fixed)


def project(x: np.ndarray, x_adv: np.ndarray, mask: np.ndarray, eps: float) -> np.ndarray:
    """Force the mask, the epsilon budget and the [0, 1] range."""
    delta = np.clip(x_adv - x, -eps, eps) * mask
    return np.clip(x + delta, 0, 1).astype(np.float32)


def l2_budget(mask: np.ndarray, eps: float) -> float:
    return eps * float(np.sqrt(mask.sum()))


def project_l2(x: np.ndarray, x_adv: np.ndarray, mask: np.ndarray, eps: float) -> np.ndarray:
    """Force the mask, the L2 budget and the [0, 1] range."""
    delta = (x_adv - x) * mask
    norm = np.linalg.norm(delta.reshape(len(x), -1), axis=1).reshape(-1, 1, 1, 1)
    delta = delta * np.minimum(1, l2_budget(mask, eps) / np.maximum(norm, 1e-12))
    return np.clip(x + delta, 0, 1).astype(np.float32)


def predict(model: nn.Module, x: np.ndarray, batch: int = 512) -> np.ndarray:
    """Return predicted labels, with the model in eval mode."""
    return predict_proba(model, x, batch).argmax(axis=1)


@torch.no_grad()
def predict_proba(model: nn.Module, x: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    parts = [
        torch.softmax(model(torch.as_tensor(x[i : i + batch], device=device)), dim=1).cpu().numpy()
        for i in range(0, len(x), batch)
    ]
    return np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.float32)


def _classifier(model: nn.Module) -> PyTorchClassifier:
    device = next(model.parameters()).device
    return PyTorchClassifier(
        model.to(device).eval(),
        loss=nn.CrossEntropyLoss(),
        input_shape=(1, 8, 8),
        nb_classes=2,
        clip_values=(0.0, 1.0),
        device_type="gpu" if device.type == "cuda" else "cpu",
    )


def _boundary(
    model: nn.Module, x: np.ndarray, mask: np.ndarray, start: np.ndarray, iters: int
) -> np.ndarray:
    """Decision-based attack: it sees predicted labels, not gradients."""
    out = x.copy()
    for i in range(len(x)):
        pinned = Pinned(model, x[i], mask)
        if predict(pinned, x[i : i + 1])[0] == BENIGN:
            continue  # already evades
        # Start from a benign flow that still evades once this flow's fixed features are put back.
        candidates = start * mask + x[i] * (1 - mask)
        evading = np.flatnonzero(predict(pinned, candidates) == BENIGN)
        if len(evading) == 0:
            continue
        gaps = np.abs(candidates[evading] - x[i]).reshape(len(evading), -1)
        nearest = evading[np.linalg.norm(gaps, axis=1).argmin()]
        attack = BoundaryAttack(
            _classifier(pinned),
            targeted=False,
            max_iter=iters,
            num_trial=10,
            sample_size=10,
            batch_size=64,
            verbose=False,
        )
        out[i] = attack.generate(x[i : i + 1], x_adv_init=candidates[nearest : nearest + 1])[0]
    return out


def run_art_attack(
    method: str,
    model: nn.Module,
    x: np.ndarray,
    mask: np.ndarray,
    eps: float,
    attack_cfg: dict,
    seed: int,
    boundary_start: np.ndarray | None = None,
    norm: str = "linf",
) -> np.ndarray:
    """Return adversarial versions of attack flows `x`, aiming for a benign prediction.

    `norm` sets the budget for the result: "linf" (what the referee enforces), or "l2" for
    benchmarking C&W and Boundary.
    """
    if norm not in ("linf", "l2"):
        raise ValueError(f"unknown norm: {norm}")
    if len(x) == 0:
        return x.copy()
    # ART draws from the global generators, so seed them for repeatable results.
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    target = np.zeros((len(x), 2), dtype=np.float32)
    target[:, BENIGN] = 1.0

    if method == "fgsm":
        attack = FastGradientMethod(_classifier(model), eps=eps, targeted=True, batch_size=512)
        x_adv = attack.generate(x, y=target, mask=mask)
    elif method == "pgd":
        steps = attack_cfg["pgd_steps"]
        attack = ProjectedGradientDescentPyTorch(
            _classifier(model),
            eps=eps,
            eps_step=2.5 * eps / steps,
            max_iter=steps,
            num_random_init=attack_cfg["pgd_restarts"],
            targeted=True,
            batch_size=512,
            verbose=False,
        )
        x_adv = attack.generate(x, y=target, mask=mask)
    elif method == "cw":
        attack = CarliniL2Method(
            _classifier(GradientMasked(model, mask)),
            targeted=True,
            max_iter=attack_cfg["cw_iters"],
            binary_search_steps=attack_cfg["cw_search_steps"],
            learning_rate=0.05,
            batch_size=128,
            verbose=False,
        )
        x_adv = attack.generate(x, y=target)
    elif method == "boundary":
        if boundary_start is None or len(boundary_start) == 0:
            raise ValueError("the boundary attack needs benign flows to start from")
        x_adv = _boundary(model, x, mask, boundary_start, attack_cfg["boundary_iters"])
    else:
        raise ValueError(f"unknown attack method: {method}")
    return (project_l2 if norm == "l2" else project)(x, x_adv, mask, eps)


def detected(model: nn.Module, x: np.ndarray) -> np.ndarray:
    return predict(model, x) == ATTACK
