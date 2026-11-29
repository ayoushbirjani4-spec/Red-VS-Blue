"""Every attack must respect the mask and budget, and the masked versions must really attack."""

import numpy as np
import pytest
import torch
from torch import nn

from src.attacks.art_attacks import (
    ART_METHODS,
    GradientMasked,
    l2_budget,
    predict,
    project,
    project_l2,
    run_art_attack,
)
from src.models.detector_cnn import ATTACK, BENIGN, DefendedDetector, DetectorCNN

CFG = {"pgd_steps": 10, "pgd_restarts": 1, "boundary_iters": 10, "cw_iters": 30, "cw_search_steps": 4}
EPS = 0.1


class Linear(nn.Module):
    """Flags a flow when its pixels sum high enough. Fixed pixels have by far the largest weights,
    so an attack that wastes its search on them fails."""

    def __init__(self, mask: np.ndarray):
        super().__init__()
        weights = torch.as_tensor(np.where(mask > 0, 1.0, 20.0), dtype=torch.float32)
        self.weights = nn.Parameter(weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        score = ((x - 0.5) * self.weights).flatten(1).sum(dim=1) * 5
        return torch.stack([-score, score], dim=1)


@pytest.fixture
def mask() -> np.ndarray:
    m = np.zeros((1, 8, 8), dtype=np.float32)
    m[:, :4] = 1
    return m


def _flows(value: float, n: int = 6) -> np.ndarray:
    """Attack flows just over the boundary: fixed pixels at 0.5 and changeable ones above it."""
    x = np.full((n, 1, 8, 8), 0.5, dtype=np.float32)
    x[:, :, :4] = value
    return x


@pytest.mark.parametrize("method", ART_METHODS)
def test_attack_evades_within_mask_and_budget(method, mask):
    model = Linear(mask).eval()
    x, benign = _flows(0.53), _flows(0.4)
    assert (predict(model, x) == ATTACK).all() and (predict(model, benign) == BENIGN).all()

    x_adv = run_art_attack(method, model, x, mask, EPS, CFG, seed=0, boundary_start=benign)

    assert np.array_equal((x_adv * (1 - mask)), (x * (1 - mask))), "a fixed feature changed"
    assert np.abs(x_adv - x).max() <= EPS + 1e-6
    assert x_adv.min() >= 0 and x_adv.max() <= 1
    assert (predict(model, x_adv) == BENIGN).all(), f"{method} failed on an easy target"


def test_gradient_mask_keeps_values_and_blocks_fixed_gradients(mask):
    torch.manual_seed(0)
    model = DefendedDetector(DetectorCNN((4, 4, 4))).eval()
    wrapped = GradientMasked(model, mask)
    x = torch.rand(3, 1, 8, 8, requires_grad=True)
    torch.testing.assert_close(wrapped(x), model(x))
    grad = torch.autograd.grad(wrapped(x)[:, 0].sum(), x)[0]
    assert grad[:, :, 4:].abs().max() == 0
    assert grad[:, :, :4].abs().max() > 0


def test_threshold_shift_matches_probability_rule():
    torch.manual_seed(1)
    model = DefendedDetector(DetectorCNN((4, 4, 4))).eval()
    x = np.random.default_rng(0).random((200, 1, 8, 8), dtype=np.float32)
    with torch.no_grad():
        p = torch.softmax(model.raw_logits(torch.as_tensor(x)), dim=1)[:, ATTACK].numpy()
    threshold = float(np.median(p))
    model.set_threshold(threshold)
    clear = np.abs(p - threshold) > 1e-5  # skip ties, where float rounding decides
    assert ((predict(model, x) == ATTACK) == (p >= threshold))[clear].all()


def test_l2_budget_contains_the_whole_linf_budget(mask):
    """The L2 budget must never cut off a change the L-infinity budget allows."""
    x = np.full((1, 1, 8, 8), 0.5, dtype=np.float32)
    biggest = x + EPS * mask  # the farthest corner of the masked L-infinity ball
    np.testing.assert_allclose(project_l2(x, biggest, mask, EPS), biggest, atol=1e-6)

    few_large = x.copy()
    few_large[0, 0, 0, 0] += 0.4  # legal in L2 but clipped in L-infinity
    np.testing.assert_allclose(project_l2(x, few_large, mask, EPS), few_large, atol=1e-6)
    assert project(x, few_large, mask, EPS)[0, 0, 0, 0] == pytest.approx(0.6)

    too_big = project_l2(x, x + 0.5, mask, EPS)
    assert np.linalg.norm(too_big - x) <= l2_budget(mask, EPS) + 1e-5
    assert np.abs((too_big - x) * (1 - mask)).max() == 0
