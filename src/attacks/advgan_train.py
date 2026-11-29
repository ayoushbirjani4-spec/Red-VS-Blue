"""Train Red's generator G together with the plausibility discriminator.

    L_G = CE(D(x_adv), benign) + lambda * ||delta||_2 + mu * L_plaus(x_adv)
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.attacks.art_attacks import project
from src.data.pipeline import Split
from src.models.discriminator import Discriminator
from src.models.generator import Generator, perturb


def train_advgan(
    model: nn.Module,
    generator: Generator,
    discriminator: Discriminator,
    attacks: Split,
    mask: np.ndarray,
    eps: float,
    cfg: dict,
    seed: int,
    use_plausibility: bool = True,
) -> dict:
    """Train G (and the discriminator) in place against a frozen detector; return final losses."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(attacks.x), min(cfg["train_samples"], len(attacks.x)), replace=False)
    device = next(model.parameters()).device
    x_all = torch.as_tensor(attacks.x[idx], device=device)
    c_all = torch.as_tensor(attacks.family[idx], device=device)
    m = torch.as_tensor(mask, device=device)

    model.eval()
    generator.to(device).train()
    discriminator.to(device).train()
    opt_g = torch.optim.Adam(generator.parameters(), lr=cfg["lr"])
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=cfg["lr"])
    frozen = [p for p in model.parameters() if p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)

    last = {}
    try:
        for _ in range(cfg["epochs"]):
            order = torch.as_tensor(rng.permutation(len(x_all)), device=device)
            totals = np.zeros(3)
            for batch in order.split(256):
                x, c = x_all[batch], c_all[batch]
                x_adv, delta = perturb(generator(x, c), x, m, eps)

                if use_plausibility:
                    real, fake = discriminator(x), discriminator(x_adv.detach())
                    loss_d = F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                    loss_d = loss_d + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
                    opt_d.zero_grad()
                    loss_d.backward()
                    opt_d.step()

                benign = torch.zeros(len(x), dtype=torch.long, device=device)
                evade = F.cross_entropy(model(x_adv), benign)
                size = delta.flatten(1).norm(dim=1).mean()
                loss = evade + cfg["lambda_l2"] * size
                plaus = torch.zeros((), device=device)
                if use_plausibility:
                    score = discriminator(x_adv)
                    plaus = F.binary_cross_entropy_with_logits(score, torch.ones_like(score))
                    loss = loss + cfg["mu_plaus"] * plaus
                opt_g.zero_grad()
                loss.backward()
                opt_g.step()
                totals += np.array([evade.item(), size.item(), plaus.item()]) * len(x)
            last = dict(zip(("evade", "l2", "plausibility"), totals / len(x_all), strict=True))
    finally:
        for p in frozen:
            p.requires_grad_(True)
    generator.eval()
    discriminator.eval()
    return {k: float(v) for k, v in last.items()}


@torch.no_grad()
def generate(
    generator: Generator, x: np.ndarray, family: np.ndarray, mask: np.ndarray, eps: float
) -> np.ndarray:
    if len(x) == 0:
        return x.copy()
    generator.eval()
    device = next(generator.parameters()).device
    raw = generator(torch.as_tensor(x, device=device), torch.as_tensor(family, device=device))
    x_adv, _ = perturb(
        raw, torch.as_tensor(x, device=device), torch.as_tensor(mask, device=device), eps
    )
    return project(x, x_adv.cpu().numpy(), mask, eps)


@torch.no_grad()
def realism(discriminator: Discriminator, x: np.ndarray) -> np.ndarray:
    """Return the discriminator's score for each flow. Higher looks more real."""
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32)
    discriminator.eval()
    device = next(discriminator.parameters()).device
    return discriminator(torch.as_tensor(x, device=device)).cpu().numpy()
