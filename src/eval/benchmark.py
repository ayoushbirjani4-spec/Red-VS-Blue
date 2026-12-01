"""Train and benchmark the baselines, self-play variants and ablations, over several seeds.

    python -m src.eval.benchmark --config configs/cpu.yaml --suite cic_cpu --seeds 0 1 2

Each variant saves its result when it finishes, and unfinished games continue from their last
complete round, so an interrupted run can be continued by repeating the same command.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.agents import llm
from src.arena.graph import Arena
from src.attacks.advgan_train import generate, train_advgan
from src.attacks.art_attacks import predict, run_art_attack
from src.config import load_config, resolve
from src.data.constraints import FlowConstraints
from src.data.pipeline import Dataset, Split, load
from src.defense.adv_train import train_detector
from src.eval.metrics import clean_metrics, detection_by_family, mean_l2, rate, sample_attacks
from src.models.detector_cnn import ATTACK, BENIGN, DefendedDetector, DetectorCNN, DetectorMLP
from src.models.detector_vit import DetectorViT
from src.models.discriminator import Discriminator
from src.models.generator import Generator

BENCH_SEED = 2024  # every model and training seed faces the same flows
EPS_CURVE = (0.02, 0.05, 0.10, 0.15, 0.30)
TOLERANCE = 0.03
CW_TOLERANCE = 0.10

BASELINES = ("b1", "b2")
SELF_PLAY = {
    "b3_random": {"red_planner": "random"},
    "b3_ucb": {"red_planner": "ucb"},
    "ours_llm": {"red_planner": "llm", "blue_planner": "llm"},
}
# Each ablation changes one thing about b3_ucb.
ABLATIONS = {
    "no_replay": {"use_replay": False},
    "no_mask": {"use_mask": False},
    "no_plausibility": {"use_plausibility": False},
    "no_purifier": {"allow_purifier": False},
}
ARENA_VARIANTS = SELF_PLAY | ABLATIONS


def device_name() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _attack_result(
    model: DefendedDetector,
    flows: Split,
    x_adv: np.ndarray,
    constraints: FlowConstraints,
    linf: bool = True,
) -> dict:
    """Score one attack. For L-infinity attacks, also score it after repair (see `_repaired`)."""
    caught = predict(model, x_adv) == ATTACK
    result = {
        "robust": rate(caught),
        "valid": rate(constraints.valid(flows.x, x_adv)),  # before repair
        "l2": mean_l2(flows.x, x_adv),
        "n": len(flows.x),
    }
    if linf:
        result["robust_repaired"] = rate(_repaired(model, flows, x_adv, constraints))
    return result


def _repaired(
    model: DefendedDetector, flows: Split, x_adv: np.ndarray, constraints: FlowConstraints
) -> np.ndarray:
    """Return whether each flow is caught after repairing the attack to follow the flow rules.

    The benchmark attacks ignore the flow rules, and on CIC-IDS2017 almost none of their results
    follow them. Counting only the attacks that happen to would make any model look robust. Repair
    keeps the L-infinity budget and mask, but can exceed an L2 budget, so it isn't used for L2
    attacks. An attack that planned around the rules would be stronger, so this rate can still be
    too high.
    """
    return predict(model, constraints.repair(flows.x, x_adv)) == ATTACK


def evaluate(model: DefendedDetector, data: Dataset, cfg: dict, seed: int) -> dict:
    """Benchmark one model. Every attack targets the whole defended system.

    FGSM, PGD and AdvGAN get an L-infinity budget of `eps_eval`. Boundary and C&W get the L2 budget
    that contains it (see art_attacks.py).
    """
    acfg, e, mask, eps = cfg["attack"], cfg["eval"], data.mask, cfg["attack"]["eps_eval"]
    constraints = FlowConstraints(data.encoder)
    bench, holdout = data["bench"], data["holdout"]
    flows = sample_attacks(bench, e["attack_samples"], BENCH_SEED)

    def art(method: str, target: Split, budget: float = eps) -> np.ndarray:
        norm = "l2" if method in ("boundary", "cw") else "linf"
        rng = np.random.default_rng(BENCH_SEED)
        benign = data["train"].x[data["train"].y == BENIGN]
        start = benign[rng.choice(len(benign), min(500, len(benign)), replace=False)]
        return run_art_attack(method, model, target.x, mask, budget, acfg, BENCH_SEED, start, norm)

    # A generator trained against this exact model. Sharing one across models would be unfair.
    train = data["train"]
    attacks = train.take(np.flatnonzero(train.y == ATTACK))
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    generator = Generator(len(data.families)).to(device)
    disc = Discriminator().to(device)
    train_advgan(model, generator, disc, attacks, mask, eps, acfg["advgan"], seed)

    adv = {m: art(m, flows) for m in ("fgsm", "pgd")}
    adv["advgan"] = generate(generator, flows.x, flows.family, mask, eps)
    robust = {m: _attack_result(model, flows, x, constraints) for m, x in adv.items()}
    caught_all = np.logical_and.reduce([predict(model, x) == ATTACK for x in adv.values()])
    caught_repaired = np.logical_and.reduce(
        [_repaired(model, flows, x, constraints) for x in adv.values()]
    )

    few = sample_attacks(bench, e["boundary_samples"], BENCH_SEED)
    robust["boundary"] = _attack_result(model, few, art("boundary", few), constraints, linf=False)
    some = sample_attacks(bench, e["cw_samples"], BENCH_SEED)
    unseen = {"cw": _attack_result(model, some, art("cw", some), constraints, linf=False)}
    held = sample_attacks(holdout, e["holdout_samples"], BENCH_SEED)
    unseen["holdout_clean"] = {"robust": rate(predict(model, held.x) == ATTACK), "n": len(held.x)}
    unseen["holdout_pgd"] = _attack_result(model, held, art("pgd", held), constraints)

    curve = {str(b): rate(predict(model, art("pgd", flows, b)) == ATTACK) for b in EPS_CURVE}
    return {
        "clean": clean_metrics(model, data["test"]),
        "clean_by_family": detection_by_family(model, data["test"], data.families),
        "bench_clean_detection": rate(predict(model, flows.x) == ATTACK),
        "robust": robust,
        # A flow counts only if the model catches its FGSM, PGD and AdvGAN versions.
        "worst_case": {
            "robust": rate(caught_all),
            "robust_repaired": rate(caught_repaired),
            "n": len(flows.x),
        },
        "unseen": unseen,
        "pgd_curve": curve,
        "warnings": attack_warnings(robust, unseen, curve),
        "threshold": model.threshold,
        "purifier_on": bool(model.purifier_on),
    }


def attack_warnings(robust: dict, unseen: dict, curve: dict[str, float]) -> list[str]:
    """Look for signs that attacks failed, which would make a model look more robust than it is.

    C&W's budget contains PGD's, so a well-tuned C&W shouldn't do much worse than PGD. C&W uses
    fewer flows, so that check allows extra margin.
    """
    found = []
    if robust["pgd"]["robust"] > robust["fgsm"]["robust"] + TOLERANCE:
        found.append("PGD was weaker than FGSM")
    if unseen["cw"]["robust"] > robust["pgd"]["robust"] + CW_TOLERANCE:
        found.append("C&W was much weaker than PGD despite its larger budget")
    values = list(curve.values())
    if any(b > a + TOLERANCE for a, b in zip(values[:-1], values[1:], strict=True)):
        found.append("detection improved as epsilon grew")
    return found


def _config_key(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k not in ("out_dir", "seed")}


def baseline(cfg: dict, data: Dataset, folder: Path, name: str = "b1") -> DefendedDetector:
    """Load a trained baseline from `folder`, or train it and save it there."""
    device, path = device_name(), folder / name / "detector.pt"
    if path.exists():
        model = DefendedDetector(DetectorCNN()).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model.eval()
    torch.manual_seed(cfg["seed"])
    pgd = (data.mask, cfg["attack"]["eps_eval"]) if name == "b2" else None
    model, history = train_detector(
        DetectorCNN(), data["train"], data["val"], cfg["train"], cfg["seed"], device, pgd
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    (path.parent / "training.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    torch.save(model.state_dict(), path)
    return model


def play(cfg: dict, data: Dataset, folder: Path, name: str) -> tuple[DefendedDetector, dict]:
    """Play (or resume) one arena variant from this seed's B1."""
    cfg = copy.deepcopy(cfg)
    cfg["arena"] |= ARENA_VARIANTS[name]
    arena = Arena(cfg, data, folder / name, baseline(cfg, data, folder), device_name())
    state = arena.run()
    history = state["history"]
    return arena.model, {
        "rounds": state["round"],
        "stop_reason": state["stop_reason"],
        "purifier_used": any(h["purifier_on"] for h in history),
        "rollbacks": sum(a["status"] == "rolled_back" for h in history for a in h["blue_actions"]),
        "llm_fallbacks": sum(
            h[k].startswith("fallback") for h in history for k in ("red_source", "blue_source")
        ),
    }


def compare_architectures(cfg: dict, data: Dataset, folder: Path, include_vit: bool) -> None:
    """Compare clean accuracy for the CNN, MLP and ViT. This shows whether the image layout helps."""
    path = folder / "architectures.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    models = {"mlp": DetectorMLP} | ({"vit": DetectorViT} if include_vit else {})
    if "cnn" not in done:
        done["cnn"] = clean_metrics(baseline(cfg, data, folder), data["test"])
    for name, make in models.items():
        if name in done:
            continue
        torch.manual_seed(cfg["seed"])
        model, _ = train_detector(
            make(), data["train"], data["val"], cfg["train"], cfg["seed"], device_name()
        )
        done[name] = clean_metrics(model, data["test"])
        print(f"  {name}: clean macro-F1 {done[name]['macro_f1']:.4f}", flush=True)
    path.write_text(json.dumps(done, indent=1), encoding="utf-8")


def run_suite(cfg: dict, suite: Path, seeds: list[int], variants: list[str], vit: bool) -> None:
    data = load(cfg)
    fingerprint = data.fingerprint()
    for seed in seeds:
        seed_cfg = {**cfg, "seed": seed}
        folder = suite / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        stamp = {"data": fingerprint, "synthetic": data.synthetic, "config": _config_key(cfg)}
        stamp_path = folder / "suite.json"
        if stamp_path.exists():
            if json.loads(stamp_path.read_text(encoding="utf-8")) != stamp:
                raise RuntimeError(f"{folder} was made with other data or settings; use a new suite")
        else:
            stamp_path.write_text(json.dumps(stamp, indent=1), encoding="utf-8")

        for name in variants:
            path = folder / name / "result.json"
            if path.exists():
                print(f"seed {seed} {name}: already done", flush=True)
                continue
            if name == "ours_llm" and not llm.configured():
                print("ours_llm: skipped, because no LLM is configured", flush=True)
                continue
            print(f"seed {seed} {name}: running", flush=True)
            began, info = time.time(), {}
            if name in BASELINES:
                model = baseline(seed_cfg, data, folder, name)
            else:
                model, info = play(seed_cfg, data, folder, name)
            result = evaluate(model, data, seed_cfg, seed) | {
                "variant": name,
                "seed": seed,
                "synthetic": data.synthetic,
                "seconds": round(time.time() - began, 1),
                "arena": info,
            }
            path.write_text(json.dumps(result, indent=1), encoding="utf-8")
            print(
                f"  clean F1 {result['clean']['macro_f1']:.4f}, FPR {result['clean']['fpr']:.2%}, "
                f"PGD {result['robust']['pgd']['robust']:.1%}, "
                f"C&W {result['unseen']['cw']['robust']:.1%}, {result['seconds']:.0f}s"
                + (f", WARNING: {'; '.join(result['warnings'])}" if result["warnings"] else ""),
                flush=True,
            )
        compare_architectures(seed_cfg, data, folder, vit)


# ---- combining results -----------------------------------------------------------------------

COLUMNS = {
    "Clean F1": ("clean", "macro_f1"),
    "FPR": ("clean", "fpr"),
    "FGSM": ("robust", "fgsm", "robust"),
    "PGD": ("robust", "pgd", "robust"),
    "AdvGAN": ("robust", "advgan", "robust"),
    "Boundary (L2)": ("robust", "boundary", "robust"),
    "Worst case": ("worst_case", "robust"),
    "Worst case (repaired)": ("worst_case", "robust_repaired"),
    "C&W (L2, unseen)": ("unseen", "cw", "robust"),
    "Held-out family": ("unseen", "holdout_clean", "robust"),
    "Held-out + PGD": ("unseen", "holdout_pgd", "robust"),
}


def load_results(suite: Path) -> dict[str, list[dict]]:
    """Return results by variant. Raises if the seeds used different data or settings."""
    stamps = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(suite.glob("seed_*/suite.json"))]
    if any(s != stamps[0] for s in stamps[1:]):
        raise RuntimeError("the seeds in this suite used different data or settings")
    results: dict[str, list[dict]] = {}
    for name in (*BASELINES, *ARENA_VARIANTS):
        paths = sorted(suite.glob(f"seed_*/{name}/result.json"))
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        if rows:
            results[name] = rows
    return results


def lookup(result: dict, path: tuple[str, ...]) -> float:
    for key in path:
        result = result[key]
    return result


def summarise(suite: Path) -> dict:
    results = load_results(suite)
    if not results:
        raise FileNotFoundError(f"no results in {suite}")
    table = {}
    for name, rows in results.items():
        cells = {}
        for column, path in COLUMNS.items():
            values = np.array([lookup(r, path) for r in rows], dtype=float)
            # One seed says nothing about spread, so its standard deviation is None, not 0.
            std = float(values.std(ddof=1)) if len(values) > 1 else None
            cells[column] = {"mean": float(values.mean()), "std": std}
        table[name] = {
            "seeds": [r["seed"] for r in rows],
            "cells": cells,
            "warnings": sorted({w for r in rows for w in r["warnings"]}),
            "purifier_used": [bool(r["arena"].get("purifier_used")) for r in rows],
            "llm_fallbacks": sum(r["arena"].get("llm_fallbacks", 0) for r in rows),
        }
    first = next(iter(results.values()))[0]
    counts = {m: r["n"] for m, r in (first["robust"] | first["unseen"]).items()}
    arch: dict[str, list[float]] = {}
    for path in sorted(suite.glob("seed_*/architectures.json")):
        for name, metrics in json.loads(path.read_text(encoding="utf-8")).items():
            arch.setdefault(name, []).append(metrics["macro_f1"])
    summary = {"synthetic": first["synthetic"], "flows": counts, "table": table, "architectures": arch}
    (suite / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (suite / "summary.md").write_text(to_markdown(summary), encoding="utf-8")
    return summary


def _cell(cell: dict) -> str:
    text = f"{cell['mean'] * 100:.1f}"
    return text if cell["std"] is None else f"{text} ± {cell['std'] * 100:.1f}"


def to_markdown(summary: dict) -> str:
    lines = []
    if summary["synthetic"]:
        lines += ["> **SYNTHETIC DATA.** These numbers test the code. They are not research results.", ""]
    lines += [
        "All values are percentages (mean ± sample standard deviation across seeds). Except for clean "
        "F1 and FPR (lower FPR is better), each column is the share of attack flows detected. "
        "Worst case means caught under FGSM, PGD and AdvGAN. Repaired attacks follow the flow rules, but "
        "weren't planned around them, so real detection could be lower.",
        "",
        "| Variant | Seeds | " + " | ".join(COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 2) + "|",
    ]
    for name, row in summary["table"].items():
        cells = " | ".join(_cell(row["cells"][c]) for c in COLUMNS)
        lines.append(f"| {name} | {len(row['seeds'])} | {cells} |")
    flows = ", ".join(f"{k} {v}" for k, v in summary["flows"].items())
    lines += ["", f"Attack flows per seed: {flows}.", ""]
    for name, row in summary["table"].items():
        if row["warnings"]:
            lines.append(f"- **{name}**: unreliable attack results ({'; '.join(row['warnings'])}).")
        if row["llm_fallbacks"]:
            lines.append(
                f"- **{name}**: {row['llm_fallbacks']} agent decisions came from a fallback, not the LLM."
            )
    ucb = summary["table"].get("b3_ucb")
    if ucb and "no_purifier" in summary["table"] and not any(ucb["purifier_used"]):
        lines.append("- **no_purifier** tests nothing here: b3_ucb never turned the purifier on.")
    if summary["architectures"]:
        parts = [f"{k} {np.mean(v) * 100:.2f}" for k, v in summary["architectures"].items()]
        lines += ["", f"Clean macro-F1 by architecture (mean across seeds): {', '.join(parts)}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--suite", required=True, help="name of the results folder")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    names = [*BASELINES, *ARENA_VARIANTS]
    parser.add_argument("--variants", nargs="+", choices=names, default=names)
    parser.add_argument("--vit", action="store_true", help="also train the ViT (slow on a CPU)")
    parser.add_argument("--summary-only", action="store_true", help="only rebuild the summary")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows can't print "±" to a file otherwise
    cfg = load_config(args.config)
    suite = resolve(cfg["out_dir"]) / args.suite
    if not args.summary_only:
        run_suite(cfg, suite, args.seeds, args.variants, args.vit)
    print(to_markdown(summarise(suite)))


if __name__ == "__main__":
    main()
