"""Black-box attack: copy Blue's detector using its predicted labels, then transfer attacks."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.attacks.art_attacks import predict
from src.models.detector_cnn import DetectorCNN


def train_surrogate(
    victim: nn.Module, x: np.ndarray, queries: int, epochs: int, seed: int
) -> DetectorCNN:
    """Train a smaller CNN on the victim's predicted labels. Its gradients are never used."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = x[rng.choice(len(x), min(queries, len(x)), replace=False)]
    device = next(victim.parameters()).device
    labels = torch.as_tensor(predict(victim, x), device=device)
    inputs = torch.as_tensor(x, device=device)

    surrogate = DetectorCNN(width=(16, 32, 64)).to(device).train()
    opt = torch.optim.Adam(surrogate.parameters(), lr=1e-3)
    for _ in range(epochs):
        order = torch.as_tensor(rng.permutation(len(x)), device=device)
        for batch in order.split(128):
            if len(batch) < 2:
                continue  # BatchNorm needs at least two rows
            loss = F.cross_entropy(surrogate(inputs[batch]), labels[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return surrogate.eval()
