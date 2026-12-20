"""First-guess accuracy of every E154 eval run: the measure the reward hides.

At the end of each cycle the agent enters a room. With four rooms a guess is
right a quarter of the time; an agent that follows the prize is always right.
The average reward mixes this with the morels of the cue steps, which every
agent collects, so the difference between agents shrinks as cycles get longer.
This reads the outcome of every step (object_collected_id in each run's npz,
see src/environments/ShellGame.py) and reports, per condition and agent:

    first_guess       share of go phases whose first guess was right
    first_guess_late  the same over the last tenth of the run
    reward            average reward over the run
    best, guessing    the average reward of an agent that knows the prize's
                      room, and of one that collects the morels and guesses

Means over seeds, with the standard error. Run from the repo root once runs
have finished (no process_data.py needed):
    python experiments/E154-shell-game/foragax/accuracy.py
It writes accuracy.csv (one row per condition and agent) and seeds.csv (one row
per run) next to the results, under results/E154-shell-game/foragax/.

On the sweep, where an agent's runs are 27 settings x 10 seeds:
    python experiments/E154-shell-game/foragax/accuracy.py --sweep
reads results/E154-shell-game/foragax-sweep and reports each agent at its best
setting, the one with the highest first_guess_late (run index % 27 is the
setting, as PyExpUtils numbers them). The best of 27 is picked on the same runs
it is reported on, so it flatters every agent a little; "setting" is the
permutation index of that setting.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

FIRST_RIGHT, FIRST_WRONG = 1, 2  # as in src/environments/ShellGame.py
FOOD_REWARD, PRIZE_REWARD, PENALTY = 0.1, 1.0, -1.0  # its defaults


def best_reward(swaps):
    return (swaps * FOOD_REWARD + PRIZE_REWARD) / (swaps + 1)


def guessing_reward(swaps):
    return (swaps * FOOD_REWARD + PRIZE_REWARD + 1.5 * PENALTY) / (swaps + 2.5)


def first_guess(outcome):
    right = (outcome == FIRST_RIGHT).sum()
    wrong = (outcome == FIRST_WRONG).sum()
    return right / (right + wrong) if right + wrong else np.nan


def run_row(path):
    with np.load(path) as data:
        outcome, rewards = data["object_collected_id"], data["rewards"]
    late = len(outcome) - len(outcome) // 10
    return {
        "first_guess": first_guess(outcome),
        "first_guess_late": first_guess(outcome[late:]),
        "reward": float(np.mean(rewards)),
    }


def mean_se(values):
    values = np.array([v for v in values if not np.isnan(v)])
    if len(values) == 0:
        return np.nan, np.nan
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return values.mean(), se


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "results/E154-shell-game/foragax"))
    parser.add_argument("--sweep", action="store_true", help="read the sweep; best setting per agent")
    parser.add_argument("--settings", type=int, default=27, help="settings per agent in the sweep")
    args = parser.parse_args()
    results = Path(args.results + "-sweep" if args.sweep else args.results)
    settings = args.settings if args.sweep else 1

    seeds, summary = [], []
    for condition in sorted(p for p in results.glob("ForagaxShellGame-v1-*") if p.is_dir()):
        match = re.search(r"-k(\d+)$", condition.name)
        if match is None:
            continue
        swaps = int(match.group(1))
        for agent in sorted(p for p in condition.glob("*/*") if (p / "data").is_dir()):
            by_setting = {}
            for path in sorted(agent.glob("data/*.npz"), key=lambda p: int(p.stem)):
                row = run_row(path)
                setting = int(path.stem) % settings
                by_setting.setdefault(setting, []).append(row)
                seeds.append({"condition": condition.name, "agent": agent.name, "run": path.stem, "setting": setting, **row})
            if not by_setting:
                continue

            def late(setting):
                value = mean_se([row["first_guess_late"] for row in by_setting[setting]])[0]
                return -np.inf if np.isnan(value) else value

            setting = max(by_setting, key=late)
            rows = by_setting[setting]
            line = {"condition": condition.name, "agent": agent.name, "setting": setting, "seeds": len(rows)}
            for key in ("first_guess", "first_guess_late", "reward"):
                line[key], line[f"{key}_se"] = mean_se([row[key] for row in rows])
            line["best"], line["guessing"] = best_reward(swaps), guessing_reward(swaps)
            summary.append(line)

    if not summary:
        sys.exit(f"No runs under {results}")
    for name, rows in (("seeds.csv", seeds), ("accuracy.csv", summary)):
        with open(results / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    previous = None
    for line in summary:
        if line["condition"] != previous:
            previous = line["condition"]
            print(f"\n{previous}  (best {line['best']:.3f}, guessing {line['guessing']:.3f})")
            print(f"  {'agent':<34}{'seeds':>6}{'first guess':>14}{'late':>14}{'reward':>16}")
        print(
            f"  {line['agent']:<34}{line['seeds']:>6}"
            f"{line['first_guess']:>8.3f} ±{line['first_guess_se']:.3f}"
            f"{line['first_guess_late']:>8.3f} ±{line['first_guess_late_se']:.3f}"
            f"{line['reward']:>9.4f} ±{line['reward_se']:.4f}"
        )
    print(f"\nWrote {results / 'accuracy.csv'} and {results / 'seeds.csv'}")


if __name__ == "__main__":
    main()
