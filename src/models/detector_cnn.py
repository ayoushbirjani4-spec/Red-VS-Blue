"""Blue's CNN detector, and the complete defended system that Red has to beat."""

import math

import torch
from torch import nn

from src.models.purifier import Purifier

BENIGN, ATTACK = 0, 1


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()
    )


class DetectorCNN(nn.Module):
    """Three conv blocks, global average pooling, and a linear layer.

    There is no pooling between blocks, so the last feature map is still 8x8 and Grad-CAM gives
    each feature its own pixel.
    """

    def __init__(self, width: tuple[int, int, int] = (32, 64, 128)):
        super().__init__()
        a, b, c = width
        self.features = nn.Sequential(_block(1, a), _block(a, b), _block(b, c))
        self.head = nn.Linear(c, 2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


class DetectorMLP(nn.Module):
    """Baseline that ignores the image layout, to test whether convolutions actually help."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, 2)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


class DefendedDetector(nn.Module):
    """Optional purifier, then the classifier, then the decision threshold.

    Attacks always target this whole module. If they only targeted the classifier, the purifier
    would look like a strong defense just because no attack had accounted for it.

    The threshold is a shift of the attack logit, so "argmax == attack" means exactly
    "P(attack) >= threshold", and every attack that reads logits sees it too.
    """

    def __init__(self, classifier: nn.Module):
        super().__init__()
        self.classifier = classifier
        self.purifier = Purifier()
        self.register_buffer("purifier_on", torch.tensor(False))
        self.register_buffer("bias", torch.tensor(0.0))

    @property
    def threshold(self) -> float:
        return float(torch.sigmoid(self.bias))

    def set_threshold(self, value: float) -> None:
        if not 0 < value < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.bias.fill_(math.log(value / (1 - value)))

    def set_purifier(self, on: bool) -> None:
        self.purifier_on.fill_(on)

    def purify(self, x: torch.Tensor) -> torch.Tensor:
        return self.purifier(x) if bool(self.purifier_on) else x

    def raw_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Logits before the threshold. Training uses these so it can't undo the threshold."""
        return self.classifier(self.purify(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier.embed(self.purify(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.raw_logits(x)
        return torch.stack([logits[:, BENIGN], logits[:, ATTACK] - self.bias], dim=1)
