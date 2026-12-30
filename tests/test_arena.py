"""Planners, referee rules, agent isolation, resuming games, and benchmark checks."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.agents import blue_commander, red_strategist
from src.agents.llm import LLMError, extract_json
from src.agents.red_strategist import RED_METHODS, RedPlan, plan_red
from src.arena.graph import Arena
from src.arena.referee import AttackBatch, Referee
from src.attacks.art_attacks import predict, run_art_attack
from src.data.constraints import FlowConstraints
from src.eval.benchmark import _attack_result, attack_warnings
from src.eval.metrics import sample_attacks
from src.models.detector_cnn import ATTACK, DefendedDetector, DetectorCNN

FAMILIES = ["dos", "ddos", "portscan"]


def _plan(planner: str, scoreboard=(), n: int = 3):
    return plan_red(planner, list(scoreboard), [], FAMILIES, n, 0.02, 0.1, np.random.default_rng(0))


def _row(family: str, method: str, evaded: int) -> dict:
    return {
        "family": family, "method": method, "attempted": 100, "valid": 100, "evaded": evaded,
    }  # fmt: skip


# ---- planners --------------------------------------------------------------------------------


def test_red_can_never_use_cw():
    assert "cw" not in RED_METHODS
    plan = RedPlan.model_validate({"targets": [{"family": "dos", "method": "cw"}], "epsilon": 0.05})
    with pytest.raises(ValueError, match="not allowed"):
        plan.check(FAMILIES, 0.02, 0.1, 3)


def test_ucb_tries_everything_then_prefers_what_works():
    tried = {t.method for t in _plan("ucb", n=5)[0].targets}
    assert tried == set(RED_METHODS)
    history = [
        _row(f, m, 90 if (f, m) == ("ddos", "pgd") else 2)
        for f in FAMILIES for m in RED_METHODS for _ in range(20)
    ]  # fmt: skip
    best = _plan("ucb", history, n=1)[0].targets[0]
    assert (best.family, best.method) == ("ddos", "pgd")


def test_league_results_are_not_credited_to_red():
    assert red_strategist._pulls([_row("dos", "league", 100)]) == []


def test_bad_llm_plans_fall_back_and_say_so(monkeypatch):
    over_budget = RedPlan(targets=[{"family": "dos", "method": "pgd"}], epsilon=0.9)
    monkeypatch.setattr(red_strategist, "ask", lambda *a: over_budget)
    plan, source = _plan("llm")
    assert source.startswith("fallback:ucb") and plan.epsilon <= 0.1

    def offline(*args):
        raise LLMError("offline")

    monkeypatch.setattr(red_strategist, "ask", offline)
    assert _plan("llm")[1].startswith("fallback:ucb")


def test_good_llm_plan_is_credited_to_the_llm(monkeypatch):
    good = RedPlan(targets=[{"family": "dos", "method": "pgd"}], epsilon=0.05)
    monkeypatch.setattr(red_strategist, "ask", lambda *a: good)
    assert _plan("llm") == (good, "llm")


def test_llm_json_is_found_inside_other_text():
    assert extract_json('Sure {not json} ```json\n{"a": {"b": 1}}\n``` done') == {"a": {"b": 1}}
    with pytest.raises(LLMError):
        extract_json("no json here")


def test_choosing_an_unconfigured_llm_is_an_error(cfg, data, b1, tmp_path, monkeypatch):
    monkeypatch.delenv("RVB_LLM_BASE_URL", raising=False)
    changed = copy.deepcopy(cfg)
    changed["arena"]["red_planner"] = "llm"
    with pytest.raises(RuntimeError, match="RVB_LLM"):
        Arena(changed, data, tmp_path / "run", b1)


# ---- referee ---------------------------------------------------------------------------------


def test_referee_rejects_every_kind_of_cheating(data):
    referee = Referee(data.mask, FlowConstraints(data.encoder), data.families, 0.05)
    attacks = data["train"].take(np.flatnonzero(data["train"].y == ATTACK)[:4])
    x = np.clip(attacks.x, 0.3, 0.7)  # keep away from the edges, so only intended rules break
    x_adv = x.copy()
    fixed = tuple(np.argwhere(data.mask == 0)[0])
    free = tuple(np.argwhere(data.mask == 1)[0])
    x_adv[(1, *fixed)] += 0.01  # changes a fixed feature
    x_adv[(2, *free)] += 0.2  # goes over the budget
    x_adv[(3, *free)] = 1.2  # leaves the valid range
    batch = AttackBatch(x, x_adv, attacks.family, np.full(4, "pgd"), eps=0.1)
    checks = referee.check(batch, None, x)
    assert checks["mask"].tolist() == [True, False, True, True]
    assert checks["budget"].tolist()[:3] == [True, True, False]
    assert checks["range"].tolist() == [True, True, True, False]
    assert checks["valid"].tolist() == [True, False, False, False]


def test_implausible_attacks_are_reported_but_not_dropped(data, monkeypatch):
    """Regression test: the discriminator used to drop almost every strong attack."""
    referee = Referee(data.mask, FlowConstraints(data.encoder), data.families, 0.05)
    attacks = data["train"].take(np.flatnonzero(data["train"].y == ATTACK)[:4])
    batch = AttackBatch(attacks.x, attacks.x.copy(), attacks.family, np.full(4, "pgd"), eps=0.1)
    monkeypatch.setattr(
        "src.arena.referee.realism",
        lambda _, x: np.zeros(len(x)) if x is batch.x_adv else np.ones(len(x)),
    )
    checks = referee.check(batch, object(), attacks.x)
    assert not checks["plausible"].any()
    assert checks["valid"].all()


def test_dropped_attacks_never_count_as_evasions(data):
    class AlwaysBenign(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return torch.stack([torch.ones(len(x)), torch.zeros(len(x))], dim=1) + self.p

    referee = Referee(data.mask, FlowConstraints(data.encoder), data.families, 0.05)
    attacks = data["train"].take(np.flatnonzero(data["train"].y == ATTACK)[:10])
    x_adv = attacks.x.copy()
    fixed = tuple(np.argwhere(data.mask == 0)[0])
    x_adv[(slice(0, 6), *fixed)] = 1 - x_adv[(slice(0, 6), *fixed)] + 0.3
    batch = AttackBatch(attacks.x, x_adv, attacks.family, np.full(10, "pgd"), eps=0.5)
    rows, summary, valid = referee.score(batch, AlwaysBenign(), None, attacks.x, 1)
    assert valid.sum() == 4
    assert summary["evasion_rate"] == pytest.approx(0.4)
    assert sum(r["evaded"] for r in rows) == 4 and sum(r["attempted"] for r in rows) == 10


# ---- full game -------------------------------------------------------------------------------


def test_arena_refuses_a_broken_baseline(cfg, data, tmp_path):
    broken = DefendedDetector(DetectorCNN())
    with torch.no_grad():
        broken.classifier.head.bias[ATTACK] = 100
    with pytest.raises(RuntimeError, match="doesn't work"):
        Arena(cfg, data, tmp_path / "run", broken).run()


def test_resumed_game_matches_an_uninterrupted_one(cfg, data, b1, tmp_path):
    whole = Arena(cfg, data, tmp_path / "whole", b1).run()

    paused = Arena(cfg, data, tmp_path / "split", b1).run(max_rounds=1)
    assert paused["round"] == 1 and not paused["stop_reason"]
    # Simulate a crash while round 2 was being saved.
    partial = tmp_path / "split" / "round_002"
    partial.mkdir()
    (partial / "state.json").write_text('{"round": 2, "sco', encoding="utf-8")
    resumed = Arena(cfg, data, tmp_path / "split", b1).run()

    assert whole["round"] == resumed["round"] == cfg["arena"]["rounds"]
    assert json.dumps(whole["history"]) == json.dumps(resumed["history"])
    weights = [
        torch.load(tmp_path / run / "round_002/detector.pt", weights_only=True)
        for run in ("whole", "split")
    ]
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])


def test_changed_settings_or_data_cannot_resume_a_game(cfg, data, b1, tmp_path):
    Arena(cfg, data, tmp_path / "run", b1)
    changed = copy.deepcopy(cfg)
    changed["attack"]["eps_max"] = 0.3
    with pytest.raises(RuntimeError, match="different config"):
        Arena(changed, data, tmp_path / "run", b1)

    other_data = copy.copy(data)
    other_data.meta = {**data.meta, "seed": 999}
    with pytest.raises(RuntimeError, match="or data"):
        Arena(cfg, other_data, tmp_path / "run", b1)


def test_agents_never_see_test_benchmark_or_holdout_results(cfg, data, b1, tmp_path, monkeypatch):
    seen = []

    def record_red(planner, scoreboard, blue_actions, *rest):
        seen.append(json.dumps([scoreboard, blue_actions]))
        return plan_red(planner, scoreboard, blue_actions, *rest)

    def record_blue(planner, report):
        seen.append(json.dumps(report))
        return blue_commander.plan_blue(planner, report)

    monkeypatch.setattr("src.arena.graph.plan_red", record_red)
    monkeypatch.setattr("src.arena.graph.plan_blue", record_blue)
    # The arena must also work without the benchmark split, which proves it never uses it.
    hidden = copy.copy(data)
    hidden.splits = {k: v for k, v in data.splits.items() if k != "bench"}
    state = Arena(cfg, hidden, tmp_path / "run", b1).run()

    assert len(seen) == 2 * cfg["arena"]["rounds"]
    assert all("probe" in h for h in state["history"])
    for text in seen:
        for secret in ("probe", "holdout", "pgd_detection", "test_clean", '"bot"'):
            assert secret not in text


def test_epsilon_curriculum_grows_to_the_maximum(cfg, data, b1, tmp_path):
    changed = copy.deepcopy(cfg)
    changed["arena"]["rounds"] = 10
    arena = Arena(changed, data, Path(tmp_path) / "run", b1)
    caps = [arena.eps_cap(r) for r in range(1, 11)]
    assert caps[0] == pytest.approx(0.02) and caps[5] == caps[-1] == pytest.approx(0.15)
    assert caps == sorted(caps)


# ---- benchmark -------------------------------------------------------------------------------


def test_breaking_the_flow_rules_does_not_count_as_robustness(cfg, data, b1):
    """Regression test: attacks that broke the rules used to raise the "valid only" score to 100%."""
    constraints = FlowConstraints(data.encoder)
    flows = sample_attacks(data["bench"], 80, 0)
    x_adv = run_art_attack("pgd", b1, flows.x, data.mask, 0.15, cfg["attack"], 0)
    repaired = constraints.repair(flows.x, x_adv)
    assert constraints.valid(flows.x, x_adv).mean() < 0.5
    assert constraints.valid(flows.x, repaired).all()
    assert np.abs(repaired - flows.x).max() <= 0.15 + 1e-6

    result = _attack_result(b1, flows, x_adv, constraints)
    assert result["robust_repaired"] == pytest.approx((predict(b1, repaired) == ATTACK).mean())
    assert result["robust_repaired"] < 1
    assert "robust_valid_only" not in result
    assert "robust_repaired" not in _attack_result(b1, flows, x_adv, constraints, linf=False)


def test_failed_attacks_are_flagged():
    def check(fgsm, pgd, cw, curve=(0.9, 0.8)):
        robust = {"fgsm": {"robust": fgsm}, "pgd": {"robust": pgd}}
        return attack_warnings(robust, {"cw": {"robust": cw}}, dict(enumerate(curve)))

    assert check(0.6, 0.5, 0.4) == []
    assert "weaker than FGSM" in check(0.3, 0.6, 0.4)[0]
    assert "C&W" in check(0.6, 0.3, 0.8)[0]
    assert "epsilon" in check(0.6, 0.5, 0.4, (0.2, 0.9))[0]
