"""Selects each agent's hypers from the sweep, by the reward of its last guesses.

The usual selection (mean_ewm_reward over the run) would mostly measure how
fast a setting learns to collect the morels of the cue steps, which every
agent does and which is not what E154 asks. This one scores a setting by the
average reward of its go steps alone, the steps on which the agent enters a
room: 1 for an agent that always knows the prize's room, -0.2 for one that
tries the rooms in turn. Over the last fifth of the run only, the stage with
cycles of up to 16 cues, averaged over the setting's 10 seeds; the setting
with the highest score is selected.

The sweep is the whole 4M-step run, so this picks the setting that ends up
following the prize best, if any does. It is still a selection on reward, made
on the sweep's seeds (seed_offset 1,000,000) and reported on 30 others.

Run from the repo root once every sweep job has finished (it reads the runs'
npz files; no process_data.py needed):
    python experiments/E154-shell-game/foragax-sweep/select_hypers.py
For each condition and agent it writes the selected setting to
experiments/E154-shell-game/foragax/<condition>/5/<agent>.json, the eval
config. An agent with fewer than --min-seeds finished runs of a setting is
reported and left unselected (pass --min-seeds to select on a partial sweep).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE.parent))

import experiment.ExperimentModel as Experiment  # noqa: E402
import make_configs  # noqa: E402

GO = 1  # object_collected_id >= 1 on a go step (src/environments/ShellGame.py)
STAGES = 5


def go_reward(path):
    """Average reward of the go steps in the last stage of a run."""
    with np.load(path) as data:
        rewards, outcome = data["rewards"], data["object_collected_id"]
    last = len(outcome) - len(outcome) // STAGES
    go = outcome[last:] >= GO
    return float(rewards[last:][go].mean()) if go.any() else np.nan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "results/E154-shell-game/foragax-sweep"))
    parser.add_argument("--min-seeds", type=int, default=10)
    args = parser.parse_args()
    results = Path(args.results)

    for condition in make_configs.CONDITIONS:
        directory = f"{make_configs.ENV_ID}-{condition}"
        print(f"\n{condition}")
        print(f"  {'agent':<32}{'setting':>8}{'seeds':>6}{'go reward':>11}   entropy_coef, actor alpha, critic lr_scale")
        for agent in make_configs.AGENTS:
            sweep_path = make_configs.sweep_dir(condition) / f"{agent}.json"
            exp = Experiment.load(str(sweep_path.relative_to(ROOT)))
            settings = exp.numPermutations()
            scores = {}
            data = results / directory / str(make_configs.FOV) / agent / "data"
            for path in data.glob("*.npz"):
                scores.setdefault(int(path.stem) % settings, []).append(go_reward(path))
            means = {
                setting: float(np.nanmean(values))
                for setting, values in scores.items()
                if len(values) >= args.min_seeds and not np.all(np.isnan(values))
            }
            if not means:
                print(f"  {agent:<32}  no setting with {args.min_seeds} finished runs: not selected")
                continue
            best = max(means, key=lambda setting: means[setting])
            hypers = exp.get_hypers(best)

            config = json.loads(sweep_path.read_text())
            hypers["environment"] = config["metaParameters"]["environment"]
            hypers["experiment"] = {**config["metaParameters"]["experiment"], "seed_offset": 0}
            config["metaParameters"] = hypers
            make_configs.write(make_configs.eval_dir(condition) / f"{agent}.json", config)
            print(
                f"  {agent:<32}{best:>8}{len(scores[best]):>6}{means[best]:>11.3f}   "
                f"{hypers['entropy_coef']}, {hypers['optimizer_actor']['alpha']}, "
                f"{hypers['optimizer_critic']['lr_scale']}"
            )


if __name__ == "__main__":
    main()
