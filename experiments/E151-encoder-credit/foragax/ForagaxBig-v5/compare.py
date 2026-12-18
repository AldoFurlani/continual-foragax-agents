"""Compare E151 with E142 on shared seeds using full-run mean rewards."""
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

folder = Path(__file__).resolve().parent
results = folder.parents[3] / "results"
baseline = results / "E142-bptt" / "foragax" / folder.name
controls = results / folder.parents[1].name / "foragax" / folder.name
agents = [
    (baseline, "BPTTActorCriticConv_T2-frozen", "Frozen T=2"),
    (controls, "BPTTActorCriticConv_T2-frozen-detached", "Frozen T=2, detached"),
    (controls, "BPTTActorCriticConv_T1-frozen-matched", "Frozen T=1, matched"),
    (baseline, "BPTTActorCriticConv_T2", "Learned T=2"),
    (controls, "RealTimeActorCriticConv-paired", "RTRL, paired"),
]
scores: pl.DataFrame | None = None
for directory, agent, label in agents:
    runs = (pl.scan_parquet(directory / "data.parquet")
            .filter((pl.col("alg") == agent) & (pl.col("sample_type") == "every"))
            .select("seed", pl.col("mean_reward").alias(label)).unique().collect())
    if runs.is_empty():
        raise ValueError(f"No processed runs for {agent}")
    scores = runs if scores is None else scores.join(runs, on="seed", validate="1:1")

if scores is None:
    raise ValueError("No agents to compare")
n = scores.height
if n < 2:
    raise ValueError("Need at least two shared seeds to estimate standard errors")
out = folder / "plots"
out.mkdir(exist_ok=True)
scores.sort("seed").write_csv(out / "paired_seeds.csv")
labels = scores.columns[1:]
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
for i, label in enumerate(labels):
    y = scores[label].to_numpy()
    ax.barh(i, y.mean(), xerr=y.std(ddof=1) / n**0.5, capsize=3,
            color="#457797" if i in (0, 3) else "#db8649")
    print(f"{label}: {y.mean():.5f} ± {y.std(ddof=1) / n**0.5:.5f}")
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlabel(f"Big · average reward over 10M steps (± SE, {n} shared seeds)")
fig.savefig(out / "average_reward.pdf")
