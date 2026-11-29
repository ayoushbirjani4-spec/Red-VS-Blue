"""Grad-CAM for the 8x8 CNN, with each pixel mapped back to its feature name.

The CNN's last feature map is already 8x8, so nothing is upsampled. Each pixel still draws on its
neighbours (three 3x3 layers give a 7x7 receptive field), so treat a highlighted feature as the
centre of a region, not as proof that this one feature caused the decision.
"""

import numpy as np
import torch

from src.data.to_image import PAD
from src.models.detector_cnn import ATTACK, DefendedDetector, DetectorCNN


def gradcam(model: DefendedDetector, x: np.ndarray) -> tuple[np.ndarray, float]:
    """Return an 8x8 map of evidence for "attack", scaled to [0, 1], and P(attack)."""
    if not isinstance(model.classifier, DetectorCNN):
        raise TypeError("Grad-CAM needs the CNN detector")
    model.eval()
    device = next(model.parameters()).device
    inputs = torch.as_tensor(x.reshape(1, 1, 8, 8), device=device)
    with torch.no_grad():
        purified = model.purify(inputs)
    with torch.enable_grad():
        maps = model.classifier.features(purified).detach().requires_grad_(True)
        logits = model.classifier.head(maps.mean(dim=(2, 3)))
        grads = torch.autograd.grad(logits[0, ATTACK] - logits[0, 1 - ATTACK], maps)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * maps).sum(dim=1))[0].detach().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    # P(attack) before the threshold, so it can be compared with the threshold directly.
    return cam, float(torch.softmax(logits.detach(), dim=1)[0, ATTACK])


def explain(model: DefendedDetector, x: np.ndarray, pixels: list[str], top: int = 5) -> dict:
    cam, p_attack = gradcam(model, x)
    flat = cam.ravel()
    order = [i for i in np.argsort(-flat) if flat[i] > 0 and not pixels[i].startswith(PAD)]
    return {
        "p_attack": p_attack,
        "cam": cam.round(4).tolist(),
        "image": x.reshape(8, 8).round(4).tolist(),
        "top_features": [
            {"feature": pixels[i], "score": round(float(flat[i]), 4)} for i in order[:top]
        ],
    }
