"""Play one Red vs. Blue game. Repeat the same command to resume an interrupted one.

    python run_selfplay.py --config configs/cpu.yaml --name my_run --red ucb

For the full comparison of baselines and ablations, use: python -m src.eval.benchmark
"""

import argparse
import json

from src.agents.blue_commander import PLANNERS as BLUE_PLANNERS
from src.agents.red_strategist import PLANNERS as RED_PLANNERS
from src.arena.graph import Arena
from src.config import load_config, resolve
from src.data.pipeline import load
from src.eval.benchmark import baseline, device_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--config", default=None)
    parser.add_argument("--name", required=True, help="name of this run's folder in experiments/")
    parser.add_argument("--red", choices=RED_PLANNERS)
    parser.add_argument("--blue", choices=BLUE_PLANNERS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-rounds", type=int, help="pause after this many rounds (resumable)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.red:
        cfg["arena"]["red_planner"] = args.red
    if args.blue:
        cfg["arena"]["blue_planner"] = args.blue
    if args.seed is not None:
        cfg["seed"] = args.seed

    data = load(cfg)
    if data.synthetic:
        print("NOTE: this is synthetic data. Its results only show that the code runs.")
    folder = resolve(cfg["out_dir"]) / args.name
    arena = Arena(cfg, data, folder / "game", baseline(cfg, data, folder), device_name())
    state = arena.run(args.max_rounds)
    print(state["stop_reason"] or "paused; run the same command to continue")
    if state["history"]:
        print(json.dumps(state["history"][-1]["val_after"], indent=2))


if __name__ == "__main__":
    main()
