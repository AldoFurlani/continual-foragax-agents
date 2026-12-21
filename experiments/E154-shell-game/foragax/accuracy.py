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

On the growing conditions (-grow16), whose longest cycle doubles every fifth of
the run (1 cue, then up to 2, 4, 8, 16), it also reports
    by stage   first-guess accuracy over each fifth of the run (by_stage.csv)
    by swaps   first_guess_late by the number of cues the cycle had, at 1, 2,
               4, 8, 12 and 16 in the table; every length in by_swaps.csv
An agent that applies each swap to the room it remembers is as good at 16
swaps as at 1; one that reads the answer off a summary of recent cues is not.
For these conditions "best" and "guessing" are those of the last stage.

Means over seeds, with the standard error. Run from the repo root once runs
have finished (no process_data.py needed):
    python experiments/E154-shell-game/foragax/accuracy.py
Every run's npz is read whole, which for the sweep is about 6000 files of 4M
steps: run it inside a job with several cores (salloc), not on a login node.
It reads with --jobs processes and names each agent on stderr as it starts.
It writes accuracy.csv (one row per condition and agent) and seeds.csv (one row
per run) next to the results, under results/E154-shell-game/foragax/.

On the sweep, where an agent's runs are 27 settings x 10 seeds:
    python experiments/E154-shell-game/foragax/accuracy.py --sweep
reads results/E154-shell-game/foragax-sweep and reports each agent at its best
setting, the one with the highest first_guess_late (run index % 27 is the
setting, as PyExpUtils numbers them), and "learned", the number of its
settings whose first_guess_late is above 0.5. The best of 27 is picked on the
same runs it is reported on, so it flatters every agent a little: the eval's
30 new seeds are the figure to quote. "setting" is the permutation index.
"""

import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

FIRST_RIGHT, FIRST_WRONG = 1, 2  # as in src/environments/ShellGame.py
FOOD_REWARD, PRIZE_REWARD, PENALTY = 0.1, 1.0, -1.0  # its defaults
STAGES = 5  # of a grow16 run: the longest cycle doubles at each


def best_reward(swaps):
    return (swaps * FOOD_REWARD + PRIZE_REWARD) / (swaps + 1)


def guessing_reward(swaps):
    return (swaps * FOOD_REWARD + PRIZE_REWARD + 1.5 * PENALTY) / (swaps + 2.5)


def first_guess(outcome):
    right = (outcome == FIRST_RIGHT).sum()
    wrong = (outcome == FIRST_WRONG).sum()
    return right / (right + wrong) if right + wrong else np.nan


def run_row(path, lengths):
    """A run's measures, and its late first-guess accuracy at each cycle
    length in ``lengths`` (the go step's biome_id is its cycle's length)."""
    with np.load(path) as data:
        outcome, rewards, step = data["object_collected_id"], data["rewards"], data["biome_id"]
    late = len(outcome) - len(outcome) // 10
    row = {
        "first_guess": first_guess(outcome),
        "first_guess_late": first_guess(outcome[late:]),
        "reward": float(np.mean(rewards)),
    }
    by_length = {n: first_guess(outcome[late:][step[late:] == n]) for n in lengths}
    fifth = len(outcome) // STAGES
    by_stage = [first_guess(outcome[i * fifth : (i + 1) * fifth]) for i in range(STAGES)]
    return row, by_length, by_stage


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
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1  # pyright: ignore[reportAttributeAccessIssue]
    parser.add_argument("--jobs", type=int, default=cores, help="processes reading runs (default: the cores this job has)")
    args = parser.parse_args()
    results = Path(args.results + "-sweep" if args.sweep else args.results)
    settings = args.settings if args.sweep else 1

    seeds, summary, by_swaps, by_stage = [], [], [], []
    pool = ProcessPoolExecutor(max_workers=args.jobs) if args.jobs > 1 else None
    for condition in sorted(p for p in results.glob("ForagaxShellGame-v1-*") if p.is_dir()):
        match = re.search(r"-(k|grow)(\d+)$", condition.name)
        if match is None:
            continue
        growing, high = match.group(1) == "grow", int(match.group(2))
        swaps = (1 + high) / 2 if growing else high  # the mean cycle length (last stage)
        lengths = range(1, high + 1) if growing else []
        for agent in sorted(p for p in condition.glob("*/*") if (p / "data").is_dir()):
            by_setting, lengths_of, stages_of = {}, {}, {}
            paths = sorted(agent.glob("data/*.npz"), key=lambda p: int(p.stem))
            print(f"reading {condition.name} {agent.name}: {len(paths)} runs", file=sys.stderr, flush=True)
            every = [list(lengths)] * len(paths)
            rows = pool.map(run_row, paths, every, chunksize=4) if pool else map(run_row, paths, every)
            for path, (row, by_length, stages) in zip(paths, rows, strict=True):
                setting = int(path.stem) % settings
                by_setting.setdefault(setting, []).append(row)
                lengths_of.setdefault(setting, []).append(by_length)
                stages_of.setdefault(setting, []).append(stages)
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
            line["learned"] = sum(late(s) > 0.5 for s in by_setting)
            line["settings"] = len(by_setting)
            summary.append(line)
            if growing:
                stage_line = {"condition": condition.name, "agent": agent.name, "setting": setting}
                for i in range(STAGES):
                    stage_line[f"stage{i + 1}"], stage_line[f"stage{i + 1}_se"] = mean_se(
                        [run[i] for run in stages_of[setting]]
                    )
                by_stage.append(stage_line)
            for n in lengths:
                mean, se = mean_se([run[n] for run in lengths_of[setting]])
                by_swaps.append(
                    {"condition": condition.name, "agent": agent.name, "setting": setting,
                     "swaps": n, "first_guess_late": mean, "first_guess_late_se": se}
                )

    if not summary:
        sys.exit(f"No runs under {results}")
    for name, rows in (
        ("seeds.csv", seeds),
        ("accuracy.csv", summary),
        ("by_swaps.csv", by_swaps),
        ("by_stage.csv", by_stage),
    ):
        if not rows:
            continue
        with open(results / name, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    previous = None
    for line in summary:
        if line["condition"] != previous:
            previous = line["condition"]
            print(f"\n{previous}  (best {line['best']:.3f}, guessing {line['guessing']:.3f})")
            print(f"  {'agent':<34}{'seeds':>6}{'first guess':>14}{'late':>14}{'reward':>16}" + ("   learned" if settings > 1 else ""))
        print(
            f"  {line['agent']:<34}{line['seeds']:>6}"
            f"{line['first_guess']:>8.3f} ±{line['first_guess_se']:.3f}"
            f"{line['first_guess_late']:>8.3f} ±{line['first_guess_late_se']:.3f}"
            f"{line['reward']:>9.4f} ±{line['reward_se']:.4f}"
            + (f"{line['learned']:>7}/{line['settings']}" if settings > 1 else "")
        )
    previous = None
    for line in by_stage:
        if line["condition"] != previous:
            previous = line["condition"]
            print(f"\n{previous}: first-guess accuracy by stage (longest cycle 1, 2, 4, 8, 16 cues)")
            print(f"  {'agent':<34}" + "".join(f"{'stage ' + str(i + 1):>9}" for i in range(STAGES)))
        cells = "".join(f"{line[f'stage{i + 1}']:>9.3f}" for i in range(STAGES))
        print(f"  {line['agent']:<34}{cells}")

    shown = (1, 2, 4, 8, 12, 16)
    table = {(r["condition"], r["agent"], r["swaps"]): r["first_guess_late"] for r in by_swaps}
    for condition in sorted({r["condition"] for r in by_swaps}):
        print(f"\n{condition}: late first-guess accuracy by number of swaps in the cycle")
        print(f"  {'agent':<34}" + "".join(f"{n:>8}" for n in shown))
        for agent in sorted({r["agent"] for r in by_swaps if r["condition"] == condition}):
            cells = "".join(f"{table.get((condition, agent, n), np.nan):>8.3f}" for n in shown)
            print(f"  {agent:<34}{cells}")
    print(f"\nWrote accuracy.csv, seeds.csv, by_swaps.csv and by_stage.csv under {results}")


if __name__ == "__main__":
    main()
