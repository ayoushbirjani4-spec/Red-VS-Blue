"""Streamlit dashboard: live game scoreboard, Grad-CAM viewer and benchmark results.

    streamlit run dashboard/app.py

It only reads files in experiments/, so it's safe to open while a game is running.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.arena.state import latest_state  # noqa: E402
from src.config import load_config, resolve  # noqa: E402

RED, BLUE, MUTED = "#e34948", "#2a78d6", "#8a8983"
EXPERIMENTS = resolve(load_config()["out_dir"])
REFRESH_SECONDS = 10

st.set_page_config(page_title="Red vs. Blue", layout="wide")


def read_json(path: Path) -> dict | None:
    """Return None if the file is missing or still being written."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def find_games() -> dict[str, Path]:
    folders = {p.parent for p in EXPERIMENTS.rglob("config.json")}
    newest_first = sorted(folders, key=lambda p: p.stat().st_mtime, reverse=True)
    return {p.relative_to(EXPERIMENTS).as_posix(): p for p in newest_first}


def synthetic_warning(synthetic: bool | None) -> None:
    if synthetic is None:
        st.warning("This run doesn't record which data it used, so don't treat it as a real result.")
    elif synthetic:
        st.warning("**Synthetic data.** These numbers only show that the code runs.")


def percent(value: float | None) -> str:
    return "–" if value is None or value != value else f"{value:.1%}"  # NaN != NaN


def line_chart(x: list, series: dict[str, tuple[list, str]], y_title: str) -> go.Figure:
    fig = go.Figure()
    for name, (y, color) in series.items():
        fig.add_scatter(
            x=x, y=y, name=name, mode="lines+markers", line={"color": color, "width": 2},
            marker={"size": 8}, hovertemplate="%{y:.1%}",
        )  # fmt: skip
    fig.update_layout(
        height=340, hovermode="x unified", margin={"l": 10, "r": 10, "t": 10, "b": 10},
        legend={"orientation": "h", "y": 1.12}, xaxis={"title": "Round", "dtick": 1},
        yaxis={"title": y_title, "tickformat": ".0%", "range": [-0.02, 1.02]},
    )  # fmt: skip
    return fig


def heatmap(grid: list[list[float]], names: list[str], scale: str) -> go.Figure:
    labels = [names[r * 8 : (r + 1) * 8] for r in range(8)] if names else None
    hover = "%{customdata}: %{z:.2f}<extra></extra>" if labels else "%{z:.2f}<extra></extra>"
    fig = go.Figure(
        go.Heatmap(z=grid, customdata=labels, hovertemplate=hover, colorscale=scale, zmin=0, zmax=1)
    )
    fig.update_layout(height=320, margin={"l": 0, "r": 0, "t": 0, "b": 0})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return fig


def scoreboard_table(scoreboard: list[dict]) -> pd.DataFrame:
    """Evasion rate for each (family, method) pair across all rounds so far."""
    rows = pd.DataFrame(scoreboard)
    totals = rows.groupby(["family", "method"])[["attempted", "evaded"]].sum()
    rates = totals["evaded"] / totals["attempted"]
    return rates.unstack("method").map(percent)


def actions_table(actions: list[dict]) -> pd.DataFrame:
    """Show each action on one short row, with its settings in a single column."""
    rows = []
    for action in actions:
        accuracy = action.get("clean_accuracy")
        hidden = ("tool", "status", "clean_accuracy", "report")
        settings = ", ".join(f"{k}={v}" for k, v in action.items() if k not in hidden)
        rows.append(
            {
                "action": action["tool"],
                "settings": settings or "–",
                "result": action["status"].replace("_", " "),
                "clean accuracy": percent(accuracy),
            }
        )
    return pd.DataFrame(rows)


def pixel_names(config: dict | None) -> list[str]:
    if not config:
        return []
    meta = read_json(resolve(config["config"]["data"]["processed_dir"]) / "meta.json")
    return meta["pixels"] if meta else []


@st.fragment(run_every=REFRESH_SECONDS)
def game_page(folder: Path) -> None:
    config = read_json(folder / "config.json")
    synthetic_warning(config.get("synthetic") if config else None)
    state = latest_state(folder)
    if state is None:
        st.info("The first round is still running. This page refreshes automatically.")
        return

    history, last = state["history"], state["history"][-1]
    if state["stop_reason"]:
        status = f"Finished: {state['stop_reason']}."
    elif config:
        status = f"{state['round']} of up to {config['config']['arena']['rounds']} rounds complete."
    else:
        status = f"{state['round']} rounds complete."
    st.caption(status)
    fallbacks = sum(
        h[k].startswith("fallback") for h in history for k in ("red_source", "blue_source")
    )
    if fallbacks:
        st.warning(f"{fallbacks} agent decisions came from a fallback, not the LLM.")

    tiles = st.columns(5)
    tiles[0].metric("Red evasion", percent(last["evasion_rate"]))
    tiles[1].metric("Blue detection", percent(last["detection_rate"]))
    tiles[2].metric("Valid attacks", percent(last["valid_rate"]))
    tiles[3].metric("Clean macro-F1", f"{last['val_after']['macro_f1']:.3f}")
    tiles[4].metric("Round ε", f"{last['epsilon']:.3f}")

    st.caption(
        "Blue detection covers valid attacks only, before Blue's response. Clean macro-F1 is measured "
        "afterwards, on validation flows."
    )

    rounds = [h["round"] for h in history]
    left, right = st.columns(2)
    with left:
        st.subheader("Arms race")
        arms = {
            "Red evasion": ([h["evasion_rate"] for h in history], RED),
            "Blue detection": ([h["detection_rate"] for h in history], BLUE),
        }
        st.plotly_chart(line_chart(rounds, arms, "Share of attacks"), key="arms")
    with right:
        st.subheader("Independent checks")
        checks = {
            "PGD detection (test split)": ([h["probe"]["pgd_detection"] for h in history], BLUE),
            "Held-out family": ([h["probe"]["holdout_detection"] for h in history], MUTED),
        }
        st.plotly_chart(line_chart(rounds, checks, "Detected"), key="checks")
        st.caption("The agents never see these results.")

    st.subheader("Evasion rate by attack family and method")
    table = scoreboard_table(state["scoreboard"])
    st.dataframe(table)
    st.caption("Totals for all rounds. Rejected attacks count as failures; – means not tried.")

    st.subheader("Round details")
    chosen = st.selectbox("Round", rounds[::-1], key=f"round-{folder}")
    row = history[rounds.index(chosen)]
    red, blue = st.columns(2)
    with red:
        st.markdown(f"**Red's plan** (from: {row['red_source']})")
        st.dataframe(pd.DataFrame(row["red_plan"]["targets"]), hide_index=True)
        st.caption(row["red_plan"]["rationale"])
    with blue:
        st.markdown(f"**Blue's actions** (from: {row['blue_source']})")
        st.dataframe(actions_table(row["blue_actions"]), hide_index=True)
        st.caption(row["blue_plan"]["rationale"])
    for alert in row["alerts"]:
        st.info(alert)

    if row["explanations"]:
        st.subheader("Why the detector decided this way (Grad-CAM)")
        names = pixel_names(config)
        for i, info in enumerate(row["explanations"]):
            image, cam, top = st.columns(3)
            image.markdown(f"**{info['family']}**, P(attack) = {info['p_attack']:.2f}")
            image.plotly_chart(heatmap(info["image"], names, "Greys"), key=f"image-{chosen}-{i}")
            cam.markdown("**Evidence for attack**")
            cam.plotly_chart(heatmap(info["cam"], names, "Blues"), key=f"cam-{chosen}-{i}")
            top.markdown("**Top features**")
            top.dataframe(pd.DataFrame(info["top_features"]), hide_index=True)
        st.caption(
            "Each pixel also draws on its neighbours, so read highlights as regions, not as "
            "proof that one feature caused the decision."
        )


def benchmark_page() -> None:
    suites = {p.parent.name: p for p in sorted(EXPERIMENTS.glob("*/summary.json"))}
    if not suites:
        st.info("No benchmark results yet. Run `python -m src.eval.benchmark` first.")
        return
    name = st.sidebar.selectbox("Suite", list(suites))
    summary = read_json(suites[name])
    if summary is None:
        st.info("The summary is being written. Refresh the page in a moment.")
        return
    synthetic_warning(summary.get("synthetic"))
    st.markdown((suites[name].parent / "summary.md").read_text(encoding="utf-8"))
    for figure in sorted((suites[name].parent / "figures").glob("*.png")):
        st.image(str(figure))


st.title("Red vs. Blue")
page = st.sidebar.radio("Page", ["Game", "Benchmark"])
if page == "Benchmark":
    benchmark_page()
else:
    games = find_games()
    if not games:
        st.info("No games yet. Run `python run_selfplay.py --name my_run` first.")
    else:
        game_page(games[st.sidebar.selectbox("Game", list(games))])
