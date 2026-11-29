"""Blue's training and tools, including the guardrail."""

import copy

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from src.agents.tools import AdjustThreshold, BluePlan, BlueToolbox, Explain, Retrain, WriteAlert
from src.attacks.art_attacks import predict, run_art_attack
from src.defense.adv_train import retrain
from src.defense.replay_buffer import ReplayBuffer
from src.defense.threshold import threshold_for_fpr
from src.eval.gradcam import explain
from src.eval.metrics import clean_metrics, sample_attacks
from src.models.detector_cnn import ATTACK, BENIGN


@pytest.fixture
def adversarial(cfg, data, b1):
    flows = sample_attacks(data["train"], 150, 0)
    return run_art_attack("pgd", b1, flows.x, data.mask, 0.1, cfg["attack"], 0)


def _toolbox(cfg, data, model, adversarial) -> BlueToolbox:
    return BlueToolbox(
        model=model,
        data=data,
        cfg=cfg,
        baseline_accuracy=clean_metrics(model, data["val"])["accuracy"],
        adversarial=adversarial,
        batch_x=adversarial[:5],
        batch_family=["dos"] * 5,
        seed=0,
    )


def test_retrain_improves_robustness_and_leaves_batchnorm_averages_alone(cfg, data, b1, adversarial):
    """Regression test: updating BatchNorm's averages here used to ruin clean accuracy."""
    model = copy.deepcopy(b1)
    before = {k: v.clone() for k, v in model.state_dict().items() if "running_" in k}
    assert before
    retrain(
        model, data["train"], adversarial, adv_ratio=0.4, epochs=1, samples=800, lr=5e-4,
        batch_size=64, seed=0,
    )  # fmt: skip
    for key, value in before.items():
        assert torch.equal(model.state_dict()[key], value), key

    drop = (
        clean_metrics(b1, data["val"])["accuracy"] - clean_metrics(model, data["val"])["accuracy"]
    )
    assert drop <= cfg["defense"]["guardrail_drop"]
    flows = sample_attacks(data["test"], 80, 1)

    def detection(m) -> float:
        x_adv = run_art_attack("pgd", m, flows.x, data.mask, 0.1, cfg["attack"], 0)
        return float((predict(m, x_adv) == ATTACK).mean())

    assert detection(model) > detection(b1) + 0.1


def test_guardrail_restores_the_exact_model(cfg, data, b1, adversarial):
    model = copy.deepcopy(b1)
    box = _toolbox(cfg, data, model, adversarial)

    def flag_everything(action, seed):
        with torch.no_grad():
            model.classifier.head.bias[ATTACK] += 100

    box._apply = flag_everything
    [result] = box.run(BluePlan(actions=[AdjustThreshold(value=0.1)]))
    assert result["status"] == "rolled_back"
    for key, value in b1.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), key


def test_actions_are_checked_and_logged(cfg, data, b1, adversarial):
    box = _toolbox(cfg, data, copy.deepcopy(b1), adversarial)
    plan = BluePlan(actions=[Explain(sample_id=99), Explain(sample_id=1), WriteAlert()])
    assert [r["status"] for r in box.run(plan)] == ["rejected", "done", "done"]
    assert "sample 1" in box.alerts[0]
    with pytest.raises(ValidationError):
        Retrain(adv_ratio=0.99, epochs=1)
    with pytest.raises(ValidationError):
        BluePlan.model_validate({"actions": [{"tool": "delete_logs"}]})


def test_threshold_meets_false_positive_target(data, b1):
    model = copy.deepcopy(b1)
    value = threshold_for_fpr(model, data["val"], 0.03)
    assert model.threshold == pytest.approx(0.5)  # measuring must not change the model
    model.set_threshold(value)
    false_alarms = predict(model, data["val"].x[data["val"].y == BENIGN]) == ATTACK
    assert false_alarms.mean() <= 0.03


def test_replay_keeps_every_round_and_can_load_one(tmp_path):
    buffer = ReplayBuffer(tmp_path)
    for r in (1, 2, 3):
        buffer.add(r, np.full((r, 1, 8, 8), r, dtype=np.float32))
    assert len(buffer.load(up_to=2)) == 3
    latest = buffer.load(up_to=3, since=3)
    assert len(latest) == 3 and (latest == 3).all()


def test_gradcam_maps_pixels_to_feature_names(data, b1):
    x = data["test"].x[data["test"].y == ATTACK][0]
    info = explain(b1, x, data.encoder.pixels)
    assert np.shape(info["cam"]) == (8, 8)
    assert 0 <= info["p_attack"] <= 1
    assert all(f["feature"] in data.encoder.pixels for f in info["top_features"])
