"""Compare full-run reward on shared seeds, keeping the E149 and E152 PPO labels distinct."""
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

folder = Path(__file__).resolve().parent
results = folder.parents[3] / "results"
agents = [
    ("E149-input-traces", "ActorCriticConv", "PPO (E149)"),
    ("E152-matched-ppo", "ActorCriticConv", "PPO (matched)"),
    ("E151-encoder-credit", "BPTTActorCriticConv_T1-frozen-matched", "Frozen T=1"),
    ("E142-bptt", "BPTTActorCriticConv_T2-frozen", "Frozen T=2"),
    ("E142-bptt", "BPTTActorCriticConv_T2", "Learned T=2"),
]
scores: pl.DataFrame | None = None
for experiment, agent, label in agents:
    path = results / experiment / "foragax" / folder.name / "data.parquet"
    runs = (pl.scan_parquet(path)
            .filter((pl.col("alg") == agent) & (pl.col("sample_type") == "every"))
            .select("seed", pl.col("mean_reward").alias(label)).unique().collect())
    if runs.is_empty() or runs[label].null_count():
        raise ValueError(f"Missing scores for {label}")
    scores = runs if scores is None else scores.join(runs, on="seed", validate="1:1")

if scores is None or scores.height < 2:
    raise ValueError("Need at least two shared seeds")
out = folder / "plots"
out.mkdir(exist_ok=True)
scores.sort("seed").write_csv(out / "paired_seeds.csv")
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
for _, _, label in agents:
    y = scores[label].to_numpy()
    se = y.std(ddof=1) / scores.height**0.5
    print(f"{label}: {y.mean():.5f} ± {se:.5f}")
    ax.barh(label, y.mean(), xerr=se, capsize=3,
            color="#db8649" if label == "PPO (matched)" else "#457797")
ax.invert_yaxis()
ax.set_xlabel(f"Big · average reward over 10M steps (± SE, {scores.height} shared seeds)")
fig.savefig(out / "average_reward.pdf")
