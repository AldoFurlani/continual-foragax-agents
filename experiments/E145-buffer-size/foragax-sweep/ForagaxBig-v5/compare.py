"""Which sweep agents look competitive at 1M steps, before paying for a 10M eval.

Usage, from the repo root:
    python experiments/E145-buffer-size/foragax-sweep/ForagaxBig-v5/compare.py [agents...]

For every agent with sweep results (or just those named), takes its best
configuration -- highest reward averaged over the whole run and over seeds,
what process_hypers.sh selects on -- and prints that configuration's reward
over the whole 1M steps and over the last 200K, each +- a 95% CI over seeds.
Agents are sorted by the last-200K reward; compare against DRQN_LN_HINT_B100K,
the GRU DRQN.

Reads the raw per-run npz files, not the sweep parquet: process_data.py's
dedup keeps only one configuration per agent there.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

from experiment import ExperimentModel  # noqa: E402

SWEEP = Path(__file__).resolve().parent.relative_to(ROOT) / "9"
# Results mirror the experiment path without its leading "experiments/".
RESULTS = Path("results") / SWEEP.relative_to("experiments")
TAIL = 200_000
SWEPT = ("optimizer.alpha", "epsilon")


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        out |= flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
    return out


def ci(x):
    return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


def summarise(agent, results_root):
    exp = ExperimentModel.load(str(ROOT / SWEEP / f"{agent}.json"))
    n_configs = exp.numPermutations()
    data_dir = results_root / RESULTS / agent / "data"

    whole, tail = defaultdict(list), defaultdict(list)
    for path in sorted(data_dir.glob("*.npz")):
        idx = int(path.stem)
        rewards = np.load(path)["rewards"]
        whole[idx % n_configs].append(rewards.mean())
        tail[idx % n_configs].append(rewards[-TAIL:].mean())
    if not whole:
        return None

    best = max(whole, key=lambda c: float(np.mean(whole[c])))
    hypers = flatten(exp.getPermutation(best)["metaParameters"])
    return {
        "agent": agent,
        "runs": sum(len(v) for v in whole.values()),
        "expected": n_configs * max(len(v) for v in whole.values()),
        "config": ", ".join(f"{k.split('.')[-1]}={hypers[k]}" for k in SWEPT if k in hypers),
        "seeds": len(whole[best]),
        "whole": (np.mean(whole[best]), ci(whole[best])),
        "tail": (np.mean(tail[best]), ci(tail[best])),
    }


def main():
    parser = argparse.ArgumentParser(description="Best sweep configuration per agent at 1M steps.")
    parser.add_argument("agents", nargs="*", help="default: every agent with a sweep config")
    parser.add_argument("--results", default=str(ROOT), help="where slurm.py's --save_path pointed")
    args = parser.parse_args()

    agents = args.agents or sorted(p.stem for p in (ROOT / SWEEP).glob("*.json"))
    rows = [r for a in agents if (r := summarise(a, Path(args.results))) is not None]
    if not rows:
        sys.exit(f"No sweep results under {Path(args.results) / RESULTS}")
    rows.sort(key=lambda r: -r["tail"][0])

    width = max(len(r["agent"]) for r in rows)
    print(f"{'agent':<{width}}  {'runs':>9}  {'seeds':>5}  {'reward, whole 1M':>18}  {'reward, last 200K':>18}  best config")
    for r in rows:
        runs = f"{r['runs']}/{r['expected']}"
        whole = f"{r['whole'][0]:.4f} +- {r['whole'][1]:.4f}"
        tail = f"{r['tail'][0]:.4f} +- {r['tail'][1]:.4f}"
        print(f"{r['agent']:<{width}}  {runs:>9}  {r['seeds']:>5}  {whole:>18}  {tail:>18}  {r['config']}")


if __name__ == "__main__":
    main()
