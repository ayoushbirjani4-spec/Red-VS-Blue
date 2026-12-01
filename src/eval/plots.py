"""Make the report figures from a finished suite.

    python -m src.eval.plots --config configs/cpu.yaml --suite cic_cpu
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from src.attacks.art_attacks import predict, run_art_attack
from src.config import load_config, resolve
from src.data.pipeline import Dataset, load
from src.eval.benchmark import BENCH_SEED, device_name, load_results
from src.eval.gradcam import explain
from src.eval.metrics import sample_attacks
from src.models.detector_cnn import ATTACK, BENIGN, DefendedDetector, DetectorCNN

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# Each variant keeps its colour in every figure, even when some variants are missing.
COLORS = {
    "b1": "#2a78d6",
    "b2": "#eb6834",
    "b3_random": "#1baf7a",
    "b3_ucb": "#eda100",
    "ours_llm": "#e87ba4",
}
LABELS = {
    "b1": "B1: no defense",
    "b2": "B2: PGD training",
    "b3_random": "B3: random planner",
    "b3_ucb": "B3: UCB planner",
    "ours_llm": "Ours: LLM planner",
}
RED, BLUE = "#e34948", "#2a78d6"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "font.size": 10,
    }
)


def _save(fig, path: Path, synthetic: bool) -> None:
    if synthetic:
        fig.text(
            0.5, 0.5, "SYNTHETIC DATA", fontsize=34, color=MUTED, alpha=0.18,
            ha="center", va="center", rotation=20,
        )  # fmt: skip
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load_detector(path: Path) -> DefendedDetector:
    device = device_name()
    model = DefendedDetector(DetectorCNN()).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def final_detector(folder: Path) -> DefendedDetector | None:
    """Load a variant's final model: the only one for a baseline, or the last round's in a game."""
    paths = [folder / "detector.pt", *sorted(folder.glob("round_*/detector.pt"), reverse=True)]
    return next((load_detector(p) for p in paths if p.exists()), None)


def arms_race(suite: Path, variant: str, out: Path, synthetic: bool) -> None:
    """Show every seed as a faint line, with their mean on top for rounds every seed played."""
    runs = []
    for folder in sorted(suite.glob(f"seed_*/{variant}")):
        states = sorted(folder.glob("round_*/state.json"))
        if states:
            runs.append(json.loads(states[-1].read_text(encoding="utf-8"))["history"])
    if not runs:
        return
    series = {
        "Red: evasion rate": (RED, lambda h: h["evasion_rate"]),
        "Blue: detection rate (valid attacks)": (BLUE, lambda h: h["detection_rate"]),
    }
    fig, (top, low) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    for label, (color, get) in series.items():
        for history in runs:
            rounds = [h["round"] for h in history]
            top.plot(rounds, [100 * get(h) for h in history], color=color, alpha=0.25, lw=1)
        shared = min(len(h) for h in runs)
        mean = np.nanmean([[100 * get(h) for h in run[:shared]] for run in runs], axis=0)
        rounds = np.arange(1, shared + 1)
        top.plot(rounds, mean, color=color, lw=2, marker="o", ms=5, label=label)
    top.set(ylim=(-2, 102), ylabel="% of attacks")
    top.set_title(f"Arms race, {LABELS.get(variant, variant)} ({len(runs)} seed(s); bold = mean)")
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2)
    longest = max(runs, key=len)
    low.step([h["round"] for h in longest], [h["eps_cap"] for h in longest], color=MUTED, where="mid")
    low.set(xlabel="Round", ylabel="Maximum ε", ylim=(0, None))
    low.set_xticks([h["round"] for h in longest])
    _save(fig, out / f"arms_race_{variant}.png", synthetic)


def robust_bars(results: dict[str, list[dict]], out: Path, synthetic: bool) -> None:
    methods = {
        "FGSM": ("robust", "fgsm"),
        "PGD": ("robust", "pgd"),
        "AdvGAN": ("robust", "advgan"),
        "Boundary\n(L2)": ("robust", "boundary"),
        "C&W (L2,\nunseen)": ("unseen", "cw"),
        "Held-out\nfamily": ("unseen", "holdout_clean"),
        "Held-out\n+ PGD": ("unseen", "holdout_pgd"),
    }
    names = [n for n in LABELS if n in results]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        values = [[100 * r[a][b]["robust"] for r in results[name]] for a, b in methods.values()]
        mean = [np.mean(v) for v in values]
        sd = [np.std(v, ddof=1) if len(v) > 1 else 0 for v in values]
        # Rates can't leave 0-100%, so neither can the error bars.
        err = [[min(s, m) for s, m in zip(sd, mean, strict=True)],
               [min(s, 100 - m) for s, m in zip(sd, mean, strict=True)]]  # fmt: skip
        x = np.arange(len(methods)) + (i - (len(names) - 1) / 2) * width
        ax.bar(
            x, mean, width, yerr=err, color=COLORS[name], edgecolor=SURFACE, linewidth=1.5,
            label=LABELS[name], error_kw={"ecolor": MUTED, "lw": 1},
        )  # fmt: skip
        for xi, m, e in zip(x, mean, err[1], strict=True):
            ax.text(xi, m + e + 1, f"{m:.0f}", ha="center", va="bottom", fontsize=7, color=MUTED)
    ax.set_xticks(np.arange(len(methods)), list(methods))
    ax.set(ylabel="Attack flows detected (%)", ylim=(0, 110))
    ax.set_title("Detection rate by attack (error bars: standard deviation across seeds)", pad=26)
    ax.legend(ncols=len(names), loc="lower left", bbox_to_anchor=(0, 1), fontsize=9)
    _save(fig, out / "robust_by_method.png", synthetic)


def eps_curve(results: dict[str, list[dict]], out: Path, synthetic: bool) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in (n for n in LABELS if n in results):
        eps = [float(e) for e in results[name][0]["pgd_curve"]]
        mean = 100 * np.mean([list(r["pgd_curve"].values()) for r in results[name]], axis=0)
        ax.plot(eps, mean, color=COLORS[name], lw=2, marker="o", ms=6, label=LABELS[name])
    ax.set(xlabel="PGD budget ε", ylabel="Attack flows detected (%)", ylim=(-2, 102))
    ax.set_title("Detection as Red's budget grows")
    ax.legend(loc="best")
    _save(fig, out / "eps_curve.png", synthetic)


def gradcam_examples(
    model: DefendedDetector, data: Dataset, cfg: dict, out: Path, n: int = 3
) -> None:
    """Show attacked flows that the final detector still caught."""
    acfg = cfg["attack"]
    flows = sample_attacks(data["bench"], 100, BENCH_SEED)
    x_adv = run_art_attack("pgd", model, flows.x, data.mask, acfg["eps_eval"], acfg, BENCH_SEED)
    caught = np.flatnonzero(predict(model, x_adv) == ATTACK)
    if len(caught) == 0:
        print("no attacked flow was caught, so there is no Grad-CAM figure")
        return
    _, first = np.unique(flows.family[caught], return_index=True)  # one per family where possible
    picks = caught[np.sort(first)][:n]
    fig, axes = plt.subplots(len(picks), 2, figsize=(9, 3.4 * len(picks)), squeeze=False)
    for (left, right), i in zip(axes, picks, strict=True):
        info = explain(model, x_adv[i], data.encoder.pixels)
        left.imshow(info["image"], cmap="Greys", vmin=0, vmax=1)
        left.set_title(f"{data.families[flows.family[i]]} under PGD, P(attack) = {info['p_attack']:.2f}")
        image = right.imshow(info["cam"], cmap="Blues", vmin=0, vmax=1)
        right.set_title("Evidence for attack (Grad-CAM)")
        top = [f"{f['feature']} ({f['score']:.2f})" for f in info["top_features"]]
        right.set_xlabel("\n".join(["Top pixels:", *top]) if top else "No positive evidence", loc="left")
        for ax in (left, right):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        fig.colorbar(image, ax=right, shrink=0.8)
    fig.tight_layout()
    _save(fig, out / "gradcam.png", data.synthetic)


def tsne(
    before: DefendedDetector, after: DefendedDetector, data: Dataset, cfg: dict, out: Path, n: int = 250
) -> None:
    """Compare embeddings before and after self-play. Each model faces attacks made against it."""
    acfg = cfg["attack"]
    attacks = sample_attacks(data["bench"], n, BENCH_SEED)
    benign_rows = np.flatnonzero(data["bench"].y == BENIGN)
    rng = np.random.default_rng(BENCH_SEED)
    benign = data["bench"].x[rng.choice(benign_rows, min(n, len(benign_rows)), replace=False)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, model, title in ((axes[0], before, "Before (B1)"), (axes[1], after, "After self-play")):
        x_adv = run_art_attack(
            "pgd", model, attacks.x, data.mask, acfg["eps_eval"], acfg, BENCH_SEED
        )
        groups = {"Benign": benign, "Attack (clean)": attacks.x, "Attack (PGD)": x_adv}
        with torch.no_grad():
            inputs = torch.as_tensor(np.concatenate(list(groups.values())), device=device_name())
            embedding = model.embed(inputs).cpu().numpy()
        points = TSNE(random_state=0, perplexity=min(30, (len(embedding) - 1) / 3)).fit_transform(embedding)
        start = 0
        styles = (("#2a78d6", "o"), ("#eb6834", "^"), ("#1baf7a", "s"))
        for (label, x), (color, marker) in zip(groups.items(), styles, strict=True):
            part = points[start : start + len(x)]
            ax.scatter(
                part[:, 0], part[:, 1], s=22, c=color, marker=marker, alpha=0.75,
                edgecolors=SURFACE, linewidths=0.5, label=label,
            )  # fmt: skip
            start += len(x)
        ax.set(title=title, xticks=[], yticks=[])
    axes[0].legend(loc="best")
    fig.suptitle("Detector embeddings (t-SNE). Distances between clusters aren't meaningful.", x=0.5)
    _save(fig, out / "tsne.png", data.synthetic)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--suite", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    suite = resolve(cfg["out_dir"]) / args.suite
    results = load_results(suite)
    if not results:
        raise SystemExit(f"no results in {suite}")
    out = suite / "figures"
    out.mkdir(exist_ok=True)
    data = load(cfg)

    for name in ("b3_random", "b3_ucb", "ours_llm"):
        arms_race(suite, name, out, data.synthetic)
    robust_bars(results, out, data.synthetic)
    eps_curve(results, out, data.synthetic)

    first_seed = sorted(suite.glob("seed_*"))[0]
    before = final_detector(first_seed / "b1")
    # Use the LLM run if there is one, and UCB otherwise.
    games = (final_detector(first_seed / name) for name in ("ours_llm", "b3_ucb", "b3_random"))
    after = next((m for m in games if m is not None), None)
    if after is not None:
        gradcam_examples(after, data, cfg, out)
        if before is not None:
            tsne(before, after, data, cfg, out)


if __name__ == "__main__":
    main()
