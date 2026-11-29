"""Train detectors: standard (B1), PGD adversarial training (B2), and Blue's fine-tuning."""

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F

from src.attacks.art_attacks import predict
from src.data.pipeline import Split
from src.models.detector_cnn import ATTACK, DefendedDetector
from src.models.purifier import Purifier


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=2)
    return torch.tensor(len(y) / (2 * np.maximum(counts, 1)), dtype=torch.float32)


def pgd_batch(
    model: nn.Module, x: torch.Tensor, mask: torch.Tensor, eps: float, steps: int
) -> torch.Tensor:
    """Masked PGD towards "benign", for use inside a training loop (faster than calling ART)."""
    was_training = model.training
    model.eval()
    target = torch.zeros(len(x), dtype=torch.long, device=x.device)
    delta = torch.empty_like(x).uniform_(-eps, eps) * mask
    for _ in range(steps):
        x_adv = (x + delta).clamp(0, 1).requires_grad_(True)
        grad = torch.autograd.grad(F.cross_entropy(model(x_adv), target), x_adv)[0]
        delta = (x_adv.detach() - x - 2.5 * eps / steps * grad.sign()).clamp(-eps, eps) * mask
    model.train(was_training)
    return (x + delta).clamp(0, 1).detach()


def _freeze_batchnorm(model: nn.Module) -> None:
    """Stop BatchNorm's running averages from updating (its scale and shift still train).

    Fine-tuning batches contain far more adversarial flows than clean traffic. Updating the
    averages on them cut clean accuracy so much that the guardrail undid almost every retrain.
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def _step(classifier_loss: torch.Tensor, opt: torch.optim.Optimizer) -> None:
    opt.zero_grad()
    classifier_loss.backward()
    opt.step()


def train_detector(
    classifier: nn.Module,
    train: Split,
    val: Split,
    cfg: dict,
    seed: int,
    device: str = "cpu",
    pgd: tuple[np.ndarray, float] | None = None,
) -> tuple[DefendedDetector, list[dict]]:
    """Train from scratch, keeping the epoch with the best validation macro-F1.

    Pass `pgd=(mask, eps)` for adversarial training. Only attack flows are perturbed, because Red
    has no reason to change benign traffic. With PGD, the kept epoch is chosen by the mean of
    clean macro-F1 and the detection rate on perturbed validation attacks; clean macro-F1 alone
    would favour the least robust epoch.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = DefendedDetector(classifier).to(device)
    opt = torch.optim.Adam(classifier.parameters(), lr=cfg["lr"])
    weights = class_weights(train.y).to(device)
    x_all, y_all = torch.as_tensor(train.x), torch.as_tensor(train.y)
    epochs = cfg["pgd_epochs"] if pgd else cfg["epochs"]
    m = torch.as_tensor(pgd[0], device=device) if pgd else None
    val_attacks = torch.as_tensor(val.x[val.y == ATTACK][:1000], device=device) if pgd else None

    best, best_score, stale, history = None, -1.0, 0, []
    for epoch in range(epochs):
        model.train()
        order = torch.as_tensor(rng.permutation(len(x_all)))
        for batch in order.split(cfg["batch_size"]):
            if len(batch) < 2:
                continue  # BatchNorm needs at least two rows
            x, y = x_all[batch].to(device), y_all[batch].to(device)
            if pgd and (y == ATTACK).any():
                x = x.clone()
                x[y == ATTACK] = pgd_batch(model, x[y == ATTACK], m, pgd[1], cfg["pgd_steps"])
            _step(F.cross_entropy(model.raw_logits(x), y, weight=weights), opt)

        f1 = float(f1_score(val.y, predict(model, val.x), average="macro"))
        row = {"epoch": epoch, "val_macro_f1": f1}
        score = f1
        if pgd:
            x_adv = pgd_batch(model, val_attacks, m, pgd[1], cfg["pgd_steps"]).cpu().numpy()
            row["val_robust"] = float((predict(model, x_adv) == ATTACK).mean())
            score = (f1 + row["val_robust"]) / 2
        history.append(row)
        if score > best_score:
            best, best_score, stale = copy.deepcopy(model.state_dict()), score, 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
    model.load_state_dict(best)
    return model.eval(), history


def retrain(
    model: DefendedDetector,
    train: Split,
    adversarial: np.ndarray,
    adv_ratio: float,
    epochs: int,
    samples: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> None:
    """Fine-tune in place on clean flows mixed with adversarial ones, which are labelled attack."""
    if len(adversarial) == 0:
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    opt = torch.optim.Adam(model.classifier.parameters(), lr=lr)
    weights = class_weights(train.y).to(device)
    n_adv = int(samples * adv_ratio)
    n_clean = min(samples - n_adv, len(train.x))
    for _ in range(epochs):
        model.train()
        _freeze_batchnorm(model)
        clean = rng.choice(len(train.x), n_clean, replace=False)
        adv = rng.choice(len(adversarial), n_adv, replace=n_adv > len(adversarial))
        x = torch.as_tensor(np.concatenate([train.x[clean], adversarial[adv]]))
        y = torch.as_tensor(np.concatenate([train.y[clean], np.full(n_adv, ATTACK)]))
        for batch in torch.as_tensor(rng.permutation(len(x))).split(batch_size):
            if len(batch) < 2:
                continue
            logits = model.raw_logits(x[batch].to(device))
            _step(F.cross_entropy(logits, y[batch].to(device), weight=weights), opt)
    model.eval()


def train_purifier(
    purifier: Purifier,
    clean: np.ndarray,
    mask: np.ndarray,
    noise: float,
    epochs: int,
    seed: int,
    batch_size: int = 512,
) -> float:
    """Train the purifier in place to remove masked noise; return the last epoch's error."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = next(purifier.parameters()).device
    m = torch.as_tensor(mask, device=device)
    x_all = torch.as_tensor(clean)
    opt = torch.optim.Adam(purifier.parameters(), lr=1e-3)
    purifier.train()
    error = 0.0
    for _ in range(epochs):
        total = 0.0
        for batch in torch.as_tensor(rng.permutation(len(x_all))).split(batch_size):
            x = x_all[batch].to(device)
            noisy = (x + torch.empty_like(x).uniform_(-noise, noise) * m).clamp(0, 1)
            loss = F.mse_loss(purifier(noisy), x)
            _step(loss, opt)
            total += loss.item() * len(x)
        error = total / len(x_all)
    purifier.eval()
    return error
