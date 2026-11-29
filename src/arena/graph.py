"""The self-play arena, run as a LangGraph state graph.

    red_plan -> red_attack -> referee_score -> blue_plan -> blue_defend -> referee_test -> stop_check
        ^                                                                                      |
        +------------------------------------- next round -------------------------------------+

Agents only ever see results on training flows and clean validation flows. referee_test also
checks the test split and the held-out family, but only logs those results in `history`, which
agents can't read. Nothing here touches the benchmark split.
"""

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from langgraph.graph import END, START, StateGraph

from src.agents import llm
from src.agents.blue_commander import MAX_FPR, plan_blue
from src.agents.red_strategist import RedPlan, plan_red
from src.agents.tools import BluePlan, BlueToolbox
from src.arena.league import League
from src.arena.referee import AttackBatch, Referee
from src.arena.state import ArenaState, latest_state, new_state, save_state
from src.attacks.advgan_train import generate, train_advgan
from src.attacks.art_attacks import predict, run_art_attack
from src.attacks.surrogate import train_surrogate
from src.data.constraints import FlowConstraints
from src.data.pipeline import Dataset, Split
from src.defense.replay_buffer import ReplayBuffer
from src.defense.threshold import threshold_for_fpr
from src.eval.metrics import clean_metrics, rate, sample_attacks
from src.models.detector_cnn import ATTACK, BENIGN, DefendedDetector
from src.models.discriminator import Discriminator
from src.models.generator import Generator

MIN_FAMILY_FLOWS = 50  # Red can't target families with fewer training flows than this
CURRICULUM_SHARE = 0.6  # epsilon reaches its maximum after this share of the rounds
PROBE_SEED = 12345  # use the same probe flows every round
NODES = (
    "red_plan",
    "red_attack",
    "referee_score",
    "blue_plan",
    "blue_defend",
    "referee_test",
    "stop_check",
)


class Arena:
    def __init__(
        self, cfg: dict, data: Dataset, run_dir: Path, baseline: DefendedDetector, device: str = "cpu"
    ):
        self.cfg, self.data, self.run_dir, self.device = cfg, data, run_dir, device
        self.a = cfg["arena"]
        if "llm" in (self.a["red_planner"], self.a["blue_planner"]) and not llm.configured():
            raise RuntimeError(
                "An LLM planner was chosen, but RVB_LLM_BASE_URL and RVB_LLM_MODEL aren't set."
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        self._check_config()

        # The no-mask ablation lets Red change everything while training. The benchmark always
        # uses the real mask.
        self.mask = data.mask if self.a["use_mask"] else np.ones_like(data.mask)
        self.constraints = FlowConstraints(data.encoder)
        self.referee = Referee(
            self.mask, self.constraints, data.families, self.a["plausibility_quantile"]
        )
        train = data["train"]
        self.attacks: Split = train.take(np.flatnonzero(train.y == ATTACK))
        self.benign = train.x[train.y == BENIGN]
        val = data["val"]
        self.real_attacks = val.x[val.y == ATTACK]
        counts = np.bincount(self.attacks.family, minlength=len(data.families))
        self.targetable = [f for f, n in zip(data.families, counts, strict=True) if n >= MIN_FAMILY_FLOWS]

        self.model = copy.deepcopy(baseline).to(device)
        torch.manual_seed(self._seed(0, 0))
        self.generator = Generator(len(data.families)).to(device)
        self.discriminator = Discriminator().to(device)
        self.replay = ReplayBuffer(run_dir / "replay")
        self.league = League(run_dir, len(data.families), device)
        self.batch: AttackBatch | None = None
        self.summary: dict = {}
        self.toolbox: BlueToolbox | None = None
        self.sources: dict[str, str] = {}

    def _check_config(self) -> None:
        """Refuse to resume a run with different settings or data, which would mix two experiments."""
        path = self.run_dir / "config.json"
        # The output path doesn't affect results. The round count does: it sets the curriculum.
        current = {
            "config": {k: v for k, v in self.cfg.items() if k != "out_dir"},
            "data": self.data.fingerprint(),
            "synthetic": self.data.synthetic,
        }
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != current:
                raise RuntimeError(
                    f"{self.run_dir} was made with a different config or data; use a new run name"
                )
        else:
            path.write_text(json.dumps(current, indent=1), encoding="utf-8")

    def _seed(self, round_id: int, step: int) -> int:
        """Return a seed that depends only on the run, round and step, so resuming repeats exactly."""
        return int(np.random.SeedSequence([self.cfg["seed"], round_id, step]).generate_state(1)[0]) >> 1

    def _rng(self, round_id: int, step: int) -> np.random.Generator:
        return np.random.default_rng(self._seed(round_id, step))

    def eps_cap(self, round_id: int) -> float:
        low, high = self.cfg["attack"]["eps_min"], self.cfg["attack"]["eps_max"]
        ramp = max(math.ceil(self.a["rounds"] * CURRICULUM_SHARE) - 1, 0)
        progress = 1.0 if ramp == 0 else min((round_id - 1) / ramp, 1.0)
        return low + (high - low) * progress

    # ---- graph nodes -------------------------------------------------------------------------

    def red_plan(self, state: ArenaState) -> dict:
        r = state["round"] + 1
        plan, self.sources["red"] = plan_red(
            self.a["red_planner"],
            state["scoreboard"],
            state["blue_actions"],
            self.targetable,
            self.a["targets_per_round"],
            self.cfg["attack"]["eps_min"],
            self.eps_cap(r),
            self._rng(r, 1),
        )
        return {"red_plan": plan.model_dump()}

    def red_attack(self, state: ArenaState) -> dict:
        r = state["round"] + 1
        plan = RedPlan.model_validate(state["red_plan"])
        rng, acfg = self._rng(r, 2), self.cfg["attack"]
        # G trains at the curriculum's current limit, even when the plan uses a smaller epsilon.
        train_advgan(
            self.model,
            self.generator,
            self.discriminator,
            self.attacks,
            self.mask,
            self.eps_cap(r),
            acfg["advgan"],
            self._seed(r, 3),
            self.a["use_plausibility"],
        )
        use_league = self.a["league_fraction"] > 0 and bool(self.league.members(r))
        n_fresh = self.a["attacks_per_round"]
        if use_league:
            n_fresh = round(n_fresh * (1 - self.a["league_fraction"]))
        per_target = max(n_fresh // len(plan.targets), 1)

        parts = []
        for i, target in enumerate(plan.targets):
            family = self.data.families.index(target.family)
            n = per_target
            if target.method == "boundary":
                n = min(n, self.a["boundary_samples"])
            pool = np.flatnonzero(self.attacks.family == family)
            flows = self.attacks.take(rng.choice(pool, min(n, len(pool)), replace=False))
            x_adv = self._attack(target.method, flows, plan.epsilon, r, 10 + i, rng)
            parts.append(self._as_batch(flows, x_adv, target.method, plan.epsilon))
        if use_league:
            # Small families and the boundary cap can shrink the fresh attacks, so size the league
            # from the real count to keep its share at `league_fraction`.
            share = self.a["league_fraction"]
            n = max(round(sum(len(p.x) for p in parts) * share / (1 - share)), 1)
            flows = self.attacks.take(rng.choice(len(self.attacks.x), min(n, len(self.attacks.x))))
            x_adv = self.league.attack(flows.x, flows.family, self.mask, plan.epsilon, r, rng)
            parts.append(self._as_batch(flows, x_adv, "league", plan.epsilon))
        self.batch = AttackBatch.join(parts)
        return {}

    def _as_batch(self, flows: Split, x_adv: np.ndarray, method: str, eps: float) -> AttackBatch:
        x_adv = self.constraints.repair(flows.x, x_adv)
        return AttackBatch(flows.x, x_adv, flows.family, np.full(len(flows.x), method), eps)

    def _attack(self, method: str, flows: Split, eps: float, r: int, step: int, rng) -> np.ndarray:
        acfg, seed = self.cfg["attack"], self._seed(r, step)
        if method == "advgan":
            return generate(self.generator, flows.x, flows.family, self.mask, eps)
        if method == "transfer":
            surrogate = train_surrogate(
                self.model, self.data["train"].x, acfg["surrogate_queries"], acfg["surrogate_epochs"], seed
            )
            return run_art_attack("pgd", surrogate, flows.x, self.mask, eps, acfg, seed)
        start = None
        if method == "boundary":
            start = self.benign[rng.choice(len(self.benign), min(200, len(self.benign)), replace=False)]
        return run_art_attack(method, self.model, flows.x, self.mask, eps, acfg, seed, start)

    def referee_score(self, state: ArenaState) -> dict:
        r = state["round"] + 1
        disc = self.discriminator if self.a["use_plausibility"] else None
        rows, self.summary, valid = self.referee.score(
            self.batch, self.model, disc, self.real_attacks, r
        )
        self.replay.add(r, self.batch.x_adv[valid])
        return {"scoreboard": state["scoreboard"] + rows}

    def blue_plan(self, state: ArenaState) -> dict:
        s = self.summary
        report = {
            "round": state["round"] + 1,
            "evasion_rate": s["evasion_rate"],
            "detection_by_family": s["detection_by_family"],
            "missed_confidence": s["missed_confidence"],
            "missed_ids": s["missed_ids"],
            "clean": clean_metrics(self.model, self.data["val"]),
            "baseline_accuracy": state["baseline_accuracy"],
            "guardrail_drop": self.cfg["defense"]["guardrail_drop"],
            "threshold": self.model.threshold,
            "suggested_threshold": threshold_for_fpr(self.model, self.data["val"], MAX_FPR),
            "purifier_on": bool(self.model.purifier_on),
            "purifier_allowed": self.a["allow_purifier"],
            "max_epochs": self.cfg["defense"]["max_retrain_epochs"],
            "last_actions": state["blue_actions"],
        }
        plan, self.sources["blue"] = plan_blue(self.a["blue_planner"], report)
        return {"blue_plan": plan.model_dump()}

    def blue_defend(self, state: ArenaState) -> dict:
        r = state["round"] + 1
        since = 1 if self.a["use_replay"] else r  # the no-replay ablation uses this round only
        self.toolbox = BlueToolbox(
            model=self.model,
            data=self.data,
            cfg=self.cfg,
            baseline_accuracy=state["baseline_accuracy"],
            adversarial=self.replay.load(up_to=r, since=since),
            batch_x=self.batch.x_adv,
            batch_family=[self.data.families[f] for f in self.batch.family],
            seed=self._seed(r, 50),
            purifier_allowed=self.a["allow_purifier"],
        )
        return {"blue_actions": self.toolbox.run(BluePlan.model_validate(state["blue_plan"]))}

    def referee_test(self, state: ArenaState) -> dict:
        r = state["round"] + 1
        row = {
            "round": r,
            "eps_cap": self.eps_cap(r),
            "epsilon": state["red_plan"]["epsilon"],
            "red_source": self.sources["red"],
            "blue_source": self.sources["blue"],
            "red_plan": state["red_plan"],
            "blue_plan": state["blue_plan"],
            "blue_actions": state["blue_actions"],
            **{k: v for k, v in self.summary.items() if k not in ("missed_ids",)},
            "val_after": clean_metrics(self.model, self.data["val"]),
            "threshold": self.model.threshold,
            "purifier_on": bool(self.model.purifier_on),
            "explanations": self.toolbox.explanations,
            "alerts": self.toolbox.alerts,
            "probe": self.probe(),
        }
        return {"history": state["history"] + [row]}

    def probe(self) -> dict:
        """Measure progress on the test split and held-out family. Only logged, never used to plan."""
        acfg, n = self.cfg["attack"], self.a["probe_samples"]
        flows = sample_attacks(self.data["test"], n, PROBE_SEED)
        unseen = sample_attacks(self.data["holdout"], n, PROBE_SEED)
        x_adv = run_art_attack(
            "pgd", self.model, flows.x, self.data.mask, acfg["eps_eval"], acfg, PROBE_SEED
        )
        return {
            "test_clean": clean_metrics(self.model, self.data["test"]),
            "pgd_detection": rate(predict(self.model, x_adv) == ATTACK),
            "holdout_detection": rate(predict(self.model, unseen.x) == ATTACK),
        }

    def stop_check(self, state: ArenaState) -> dict:
        r, a = state["round"] + 1, self.a
        full = self.eps_cap(r) >= self.cfg["attack"]["eps_max"] - 1e-9
        # Evasion is naturally low while epsilon is small, so those rounds don't count by default.
        counts = full or not a["stop_requires_full_curriculum"]
        low = counts and self.summary["evasion_rate"] < a["stop_evasion"]
        streak = state["low_streak"] + 1 if low else 0
        reason = ""
        if streak >= a["stop_patience"]:
            reason = f"evasion stayed below {a['stop_evasion']:.0%} for {streak} rounds"
        elif r >= a["rounds"]:
            reason = f"reached the {a['rounds']}-round limit"

        folder = self.run_dir / f"round_{r:03d}"
        folder.mkdir(exist_ok=True)
        update = {
            "round": r,
            "low_streak": streak,
            "stop_reason": reason,
            "detector_path": f"{folder.name}/detector.pt",
            "generator_path": f"{folder.name}/generator.pt",
        }
        torch.save(self.model.state_dict(), folder / "detector.pt")
        torch.save(self.generator.state_dict(), folder / "generator.pt")  # this also adds it to the league
        torch.save(self.discriminator.state_dict(), folder / "discriminator.pt")
        save_state({**state, **update}, folder / "state.json")  # must be written last
        return update

    # ---- running -----------------------------------------------------------------------------

    def build_graph(self):
        graph = StateGraph(ArenaState)
        for name in NODES:
            graph.add_node(f"{name}_node", getattr(self, name))
        graph.add_edge(START, "red_plan_node")
        for a, b in zip(NODES[:-1], NODES[1:], strict=True):
            graph.add_edge(f"{a}_node", f"{b}_node")
        graph.add_conditional_edges(
            "stop_check_node", lambda s: END if s["stop_reason"] else "red_plan_node"
        )
        return graph.compile()

    def restore(self) -> ArenaState:
        """Load the latest complete round, or start from the baseline if there isn't one."""
        state = latest_state(self.run_dir)
        if state is None:
            clean = clean_metrics(self.model, self.data["val"])
            if clean["macro_f1"] < self.a["min_baseline_f1"]:
                raise RuntimeError(
                    f"The baseline's validation macro-F1 is {clean['macro_f1']:.3f}, below the minimum of "
                    f"{self.a['min_baseline_f1']}. Evading a detector that doesn't work proves nothing, "
                    "so train it for longer first."
                )
            return new_state(clean["accuracy"], "replay")
        folder = self.run_dir / f"round_{state['round']:03d}"
        for name in ("model", "generator", "discriminator"):
            file = folder / ("detector.pt" if name == "model" else f"{name}.pt")
            weights = torch.load(file, map_location=self.device, weights_only=True)
            getattr(self, name).load_state_dict(weights)
        return state

    def run(self, max_rounds: int | None = None) -> ArenaState:
        """Play until the stopping rule triggers, or pause after `max_rounds` more rounds."""
        state = self.restore()
        if state["stop_reason"]:
            return state
        graph, start = self.build_graph(), state["round"]
        limit = {"recursion_limit": (self.a["rounds"] + 1) * len(NODES) + 5}
        for update in graph.stream(state, limit, stream_mode="values"):
            if update["round"] > state["round"]:
                state = update
                h = state["history"][-1]
                print(
                    f"round {h['round']:2d}  eps={h['epsilon']:.3f}  valid={h['valid_rate']:.0%}  "
                    f"evasion={h['evasion_rate']:.1%}  val_f1={h['val_after']['macro_f1']:.3f}  "
                    f"pgd_detection={h['probe']['pgd_detection']:.1%}  red={h['red_source']}",
                    flush=True,
                )
                if max_rounds and state["round"] - start >= max_rounds:
                    break
        return state
