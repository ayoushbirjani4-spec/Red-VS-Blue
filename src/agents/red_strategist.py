"""Red Strategist: chooses targets, methods and epsilon using random, UCB or LLM planning."""

import math
from collections import defaultdict

import numpy as np
from pydantic import BaseModel, Field

from src.agents.llm import LLMError, ask

# C&W is left out on purpose: the evaluation needs an attack Red has never used.
RED_METHODS = ("fgsm", "pgd", "advgan", "boundary", "transfer")
PLANNERS = ("random", "ucb", "llm")


class Target(BaseModel):
    family: str
    method: str


class RedPlan(BaseModel):
    targets: list[Target] = Field(min_length=1)
    epsilon: float
    rationale: str = ""

    def check(self, families: list[str], eps_min: float, eps_cap: float, n_targets: int) -> None:
        """Raise ValueError if the plan breaks the rules of this round."""
        pairs = [(t.family, t.method) for t in self.targets]
        if len(pairs) > n_targets or len(set(pairs)) != len(pairs):
            raise ValueError("too many targets, or repeated targets")
        for family, method in pairs:
            if family not in families or method not in RED_METHODS:
                raise ValueError(f"target not allowed: {family}/{method}")
        if not eps_min - 1e-9 <= self.epsilon <= eps_cap + 1e-9:
            raise ValueError(f"epsilon {self.epsilon} is outside [{eps_min}, {eps_cap}]")


def _pulls(scoreboard: list[dict]) -> list[tuple[str, str, float]]:
    """Return one (family, method, reward) per past target. League attacks weren't Red's choice."""
    return [
        (row["family"], row["method"], row["evaded"] / row["attempted"])
        for row in scoreboard
        if row["method"] in RED_METHODS and row["attempted"] > 0
    ]


def ucb_scores(pulls: list[tuple[str, str, float]], families: list[str]) -> dict[tuple[str, str], float]:
    """Score every (family, method) pair as the sum of a family UCB1 score and a method UCB1 score.

    With around 35 pairs and 30 choices per run, a bandit over pairs would try each pair about
    once and behave like random search. Scoring families and methods separately needs only about
    a dozen estimates, so it can learn within one run.
    """

    def scores(options, index: int) -> dict[str, float]:
        rewards = defaultdict(list)
        for pull in pulls:
            rewards[pull[index]].append(pull[2])
        total = max(len(pulls), 1)
        return {
            o: np.mean(rewards[o]) + math.sqrt(2 * math.log(total + 1) / len(rewards[o]))
            if rewards[o]
            else 10.0  # always try an unused option before repeating one
            for o in options
        }

    by_family, by_method = scores(families, 0), scores(RED_METHODS, 1)
    return {(f, m): float(by_family[f] + by_method[m]) for f in families for m in RED_METHODS}


def _ucb_plan(
    scoreboard: list[dict], families: list[str], n: int, eps: float, rng: np.random.Generator
) -> RedPlan:
    pulls, chosen = _pulls(scoreboard), []
    for _ in range(min(n, len(families) * len(RED_METHODS))):
        scores = ucb_scores(pulls, families)
        options = [pair for pair in scores if pair not in chosen]
        best = max(scores[pair] for pair in options)
        tied = [pair for pair in options if scores[pair] >= best - 1e-9]
        pair = tied[rng.integers(len(tied))]
        chosen.append(pair)
        # Act as if this choice earned the average reward, so the round's choices are spread out.
        mean = float(np.mean([p[2] for p in pulls])) if pulls else 0.0
        pulls.append((*pair, mean))
    targets = [Target(family=f, method=m) for f, m in chosen]
    return RedPlan(targets=targets, epsilon=eps, rationale="Highest UCB scores at the full budget.")


def _random_plan(families: list[str], n: int, eps_min: float, eps_cap: float, rng) -> RedPlan:
    pairs = [(f, m) for f in families for m in RED_METHODS]
    picks = rng.choice(len(pairs), min(n, len(pairs)), replace=False)
    targets = [Target(family=pairs[i][0], method=pairs[i][1]) for i in picks]
    eps = float(rng.uniform(eps_min, eps_cap))
    return RedPlan(targets=targets, epsilon=eps, rationale="Random choice.")


def _summary(scoreboard: list[dict]) -> list[dict]:
    totals: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(3))
    for row in scoreboard:
        if row["method"] in RED_METHODS:
            counts = [row["attempted"], row["valid"], row["evaded"]]
            totals[(row["family"], row["method"])] += counts
    return [
        {
            "family": f,
            "method": m,
            "attempted": int(a),
            "valid": int(v),
            "evasion_rate": round(e / a, 3) if a else 0.0,
        }
        for (f, m), (a, v, e) in totals.items()
    ]


def plan_red(
    planner: str,
    scoreboard: list[dict],
    blue_last_actions: list[dict],
    families: list[str],
    n_targets: int,
    eps_min: float,
    eps_cap: float,
    rng: np.random.Generator,
) -> tuple[RedPlan, str]:
    """Return a validated plan and the name of what actually produced it.

    If the LLM fails, UCB takes over and the source says so. Those rounds must never be reported
    as LLM decisions.
    """
    if planner not in PLANNERS:
        raise ValueError(f"unknown red planner: {planner}")
    source = planner
    if planner == "llm":
        scores = ucb_scores(_pulls(scoreboard), families)
        report = {
            "families": families,
            "methods": list(RED_METHODS),
            "eps_min": eps_min,
            "eps_cap": eps_cap,
            "n_targets": n_targets,
            "results": _summary(scoreboard),
            "ucb_scores": [
                {"family": f, "method": m, "score": round(s, 3)} for (f, m), s in scores.items()
            ],
            "blue_last_actions": blue_last_actions,
        }
        try:
            plan = ask("red_strategist.md", report, RedPlan)
            plan.check(families, eps_min, eps_cap, n_targets)
            return plan, "llm"
        except (LLMError, ValueError) as error:
            source = f"fallback:ucb ({error})"
    if planner == "random":
        plan = _random_plan(families, n_targets, eps_min, eps_cap, rng)
    else:
        plan = _ucb_plan(scoreboard, families, n_targets, eps_cap, rng)
    plan.check(families, eps_min, eps_cap, n_targets)
    return plan, source
