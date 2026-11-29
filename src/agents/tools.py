"""Blue's tools, and the guardrail every model-changing tool runs under."""

import copy
from dataclasses import dataclass, field
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, Field

from src.data.pipeline import Dataset
from src.defense.adv_train import retrain, train_purifier
from src.eval.gradcam import explain as gradcam_explain
from src.eval.metrics import clean_metrics
from src.models.detector_cnn import DefendedDetector


class Retrain(BaseModel):
    tool: Literal["retrain"] = "retrain"
    adv_ratio: float = Field(ge=0.1, le=0.7)
    epochs: int = Field(ge=1, le=20)


class AdjustThreshold(BaseModel):
    tool: Literal["adjust_threshold"] = "adjust_threshold"
    cls: Literal["attack"] = "attack"
    value: float = Field(ge=0.05, le=0.95)


class EnablePurifier(BaseModel):
    tool: Literal["enable_purifier"] = "enable_purifier"


class Explain(BaseModel):
    tool: Literal["explain"] = "explain"
    sample_id: int = Field(ge=0)


class WriteAlert(BaseModel):
    tool: Literal["write_alert"] = "write_alert"
    report: str = Field(default="", max_length=2000)


Action = Annotated[
    Retrain | AdjustThreshold | EnablePurifier | Explain | WriteAlert, Field(discriminator="tool")
]


class BluePlan(BaseModel):
    actions: list[Action] = Field(min_length=1, max_length=5)
    rationale: str = ""


@dataclass
class BlueToolbox:
    """Runs Blue's actions on `model`, undoing any that break the guardrail."""

    model: DefendedDetector
    data: Dataset
    cfg: dict
    baseline_accuracy: float
    adversarial: np.ndarray  # replay flows for retraining
    batch_x: np.ndarray  # this round's adversarial flows, indexed by sample_id
    batch_family: list[str]
    seed: int
    purifier_allowed: bool = True
    explanations: list[dict] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)

    def run(self, plan: BluePlan) -> list[dict]:
        return [self._run_one(action, i) for i, action in enumerate(plan.actions)]

    def _run_one(self, action, index: int) -> dict:
        record = action.model_dump()
        if isinstance(action, Explain):
            if action.sample_id >= len(self.batch_x):
                return {**record, "status": "rejected", "detail": "unknown sample_id"}
            found = gradcam_explain(
                self.model, self.batch_x[action.sample_id], self.data.encoder.pixels
            )
            found |= {"sample_id": action.sample_id, "family": self.batch_family[action.sample_id]}
            self.explanations.append(found)
            return {**record, "status": "done"}
        if isinstance(action, WriteAlert):
            self.alerts.append(action.report.strip() or self._default_alert())
            return {**record, "status": "done"}
        if isinstance(action, EnablePurifier) and not self.purifier_allowed:
            return {**record, "status": "rejected", "detail": "the purifier is turned off in this run"}
        if isinstance(action, EnablePurifier) and bool(self.model.purifier_on):
            return {**record, "status": "rejected", "detail": "the purifier is already on"}
        if isinstance(action, Retrain) and len(self.adversarial) == 0:
            return {**record, "status": "rejected", "detail": "no adversarial flows to train on"}
        return {**record, **self._guarded(action, self.seed + index)}

    def _guarded(self, action, seed: int) -> dict:
        before = copy.deepcopy(self.model.state_dict())
        self._apply(action, seed)
        accuracy = clean_metrics(self.model, self.data["val"])["accuracy"]
        result = {"clean_accuracy": accuracy, "status": "kept"}
        if accuracy < self.baseline_accuracy - self.cfg["defense"]["guardrail_drop"]:
            self.model.load_state_dict(before)
            result["status"] = "rolled_back"
        return result

    def _apply(self, action, seed: int) -> None:
        d, train = self.cfg["defense"], self.data["train"]
        if isinstance(action, Retrain):
            retrain(
                self.model,
                train,
                self.adversarial,
                adv_ratio=action.adv_ratio,
                epochs=min(action.epochs, d["max_retrain_epochs"]),
                samples=d["retrain_samples"],
                lr=d["retrain_lr"],
                batch_size=self.cfg["train"]["batch_size"],
                seed=seed,
            )
        elif isinstance(action, AdjustThreshold):
            self.model.set_threshold(action.value)
        elif isinstance(action, EnablePurifier):
            train_purifier(
                self.model.purifier,
                train.x,
                self.data.mask,
                d["purifier_noise"],
                d["purifier_epochs"],
                seed,
            )
            self.model.set_purifier(True)

    def _default_alert(self) -> str:
        if not self.explanations:
            return "Adversarial evasion reported. No flow was explained."
        e = self.explanations[-1]
        verdict = "detected" if e["p_attack"] >= self.model.threshold else "missed"
        features = ", ".join(f["feature"] for f in e["top_features"][:3]) or "none"
        return (
            f"{verdict.capitalize()} {e['family']} flow (sample {e['sample_id']}): "
            f"P(attack) = {e['p_attack']:.2f}, threshold = {self.model.threshold:.2f}. "
            f"Features that pushed most towards attack: {features}."
        )
