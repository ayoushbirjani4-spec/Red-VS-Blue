"""The arena's shared state. It is plain JSON data, so any round can be saved, inspected and resumed."""

import json
from pathlib import Path
from typing import TypedDict


class ArenaState(TypedDict):
    round: int  # last completed round; 0 means only the baseline exists
    baseline_accuracy: float
    scoreboard: list[dict]  # one row per (round, family, method); both agents read this
    history: list[dict]  # one row per round, for plots and the dashboard; agents never see it
    red_plan: dict
    blue_plan: dict
    blue_actions: list[dict]
    detector_path: str
    generator_path: str
    replay_path: str
    low_streak: int  # consecutive counted rounds with evasion below the stop level
    stop_reason: str


def new_state(baseline_accuracy: float, replay_path: str) -> ArenaState:
    return ArenaState(
        round=0,
        baseline_accuracy=baseline_accuracy,
        scoreboard=[],
        history=[],
        red_plan={},
        blue_plan={},
        blue_actions=[],
        detector_path="",
        generator_path="",
        replay_path=replay_path,
        low_streak=0,
        stop_reason="",
    )


def save_state(state: ArenaState, path: Path) -> None:
    path.write_text(json.dumps(state, indent=1), encoding="utf-8")


def latest_state(run_dir: Path) -> ArenaState | None:
    """Return the newest complete round, skipping any that were cut off while being saved.

    Each round's state.json is written last, so a readable one means the round's other files exist.
    """
    for path in sorted(run_dir.glob("round_*/state.json"), reverse=True):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
    return None
