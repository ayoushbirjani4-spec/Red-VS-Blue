import pytest
import torch

from src.config import load_config, resolve
from src.data.pipeline import build, load
from src.data.synthetic import write_synthetic_zip
from src.defense.adv_train import train_detector
from src.models.detector_cnn import DetectorCNN


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    """Smoke settings with every file in a temporary folder."""
    root = tmp_path_factory.mktemp("rvb")
    raw = write_synthetic_zip(root / "synthetic.zip")
    overrides = {
        "out_dir": str(root / "experiments"),
        "data": {"raw_zip": str(raw), "processed_dir": str(root / "processed")},
    }
    config = load_config(resolve("configs/smoke.yaml"), overrides)
    build(config)
    return config


@pytest.fixture(scope="session")
def data(cfg):
    return load(cfg)


@pytest.fixture(scope="session")
def b1(cfg, data):
    """A trained baseline. Tests must not change it; take a deepcopy first."""
    torch.manual_seed(0)  # before creating the model, because this sets its starting weights
    model, _ = train_detector(DetectorCNN(), data["train"], data["val"], cfg["train"], seed=0)
    return model
