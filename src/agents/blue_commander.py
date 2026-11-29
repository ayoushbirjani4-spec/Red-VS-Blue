"""Blue Commander: reads the round report and picks defenses, using fixed rules or an LLM."""

from src.agents.llm import LLMError, ask
from src.agents.tools import (
    AdjustThreshold,
    BluePlan,
    EnablePurifier,
    Explain,
    Retrain,
    WriteAlert,
)

PLANNERS = ("rules", "llm")
MAX_FPR = 0.03
RETRAIN_ABOVE = 0.05  # evasion rate that triggers retraining
PURIFY_ABOVE = 0.30  # evasion rate that also triggers the purifier
DEFAULT_RATIO = 0.4


def rules_plan(report: dict) -> BluePlan:
    actions, reasons = [], []
    evasion = report["evasion_rate"]
    retrains = [a for a in report["last_actions"] if a["tool"] == "retrain"]
    purifier_failed = any(
        a["tool"] == "enable_purifier" and a["status"] == "rolled_back" for a in report["last_actions"]
    )

    if (
        evasion > PURIFY_ABOVE
        and retrains  # try retraining on its own first
        and report["purifier_allowed"]
        and not report["purifier_on"]
        and not purifier_failed
    ):
        actions.append(EnablePurifier())
        reasons.append("evasion stayed high after retraining")
    if evasion > RETRAIN_ABOVE:
        ratio = DEFAULT_RATIO
        if retrains and retrains[-1]["status"] == "rolled_back":
            ratio = max(0.1, retrains[-1]["adv_ratio"] / 2)
            reasons.append("the last retrain was rolled back, so use fewer adversarial flows")
        actions.append(Retrain(adv_ratio=ratio, epochs=report["max_epochs"]))
        reasons.append(f"evasion is {evasion:.0%}")
    if report["clean"]["fpr"] > MAX_FPR and report["suggested_threshold"] > report["threshold"]:
        actions.append(AdjustThreshold(value=report["suggested_threshold"]))
        reasons.append(f"false positives are above {MAX_FPR:.0%}")
    if report["missed_ids"]:
        actions += [Explain(sample_id=report["missed_ids"][0]), WriteAlert()]
    if not actions:
        actions.append(WriteAlert(report=f"No defense needed: evasion was {evasion:.1%}."))
    return BluePlan(actions=actions[:5], rationale="; ".join(reasons) or "Holding steady.")


def plan_blue(planner: str, report: dict) -> tuple[BluePlan, str]:
    """Return a plan and what actually produced it. LLM failures fall back to the rules."""
    if planner not in PLANNERS:
        raise ValueError(f"unknown blue planner: {planner}")
    if planner == "llm":
        # `suggested_threshold` is left out: it is for the rules, and the LLM should decide itself.
        visible = {k: v for k, v in report.items() if k != "suggested_threshold"}
        try:
            return ask("blue_commander.md", visible, BluePlan), "llm"
        except LLMError as error:
            return rules_plan(report), f"fallback:rules ({error})"
    return rules_plan(report), "rules"
