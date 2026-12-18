# E151 — Temporal credit in the Big observation encoder

Run from the continual-foragax-agents root on Vulcan with the project environment active.

```bash
base=experiments/E151-encoder-credit/foragax/ForagaxBig-v5
bash "$base/slurm.sh"
# After training
sbatch "$base/process_data_job.sh"
# After processing, with E142's Big data.parquet available
python "$base/compare.py"
```

Default runs cover seeds 0–29, 10M steps each. For a smaller pilot use
`RUNS=10 bash "$base/slurm.sh" detached matched paired`. Any subset of those
names can be submitted. The comparison uses shared seeds across all five agents
and writes average_reward.pdf and paired_seeds.csv under plots/. Each score
is the run's mean_reward.

The E142 Big T=2 parquet records Adam actor alpha 0.0001 and critic scale 1.
The local E142 JSON has alpha 0.0003. E151 uses the recorded value, with 128
steps per rollout, four epochs, eight minibatches and entropy coefficient 0.1.

| E151 control | Compare with | Interpretation |
|---|---|---|
| detached | E142 frozen T=2 | Both recompute the second carry within each pair. Detaching blocks the second loss's gradient through the first observation for both actor and critic. |
| matched | E151 detached | Frozen T=1 shuffles individual steps and uses every stored carry. The difference includes both grouping and carry refresh during PPO updates. |
| paired | E142 learned T=2 | RTRL shuffles the same adjacent pairs as T=2 but uses each step's stored carry and derivative traces. Both train the RTU. |

The paired RTRL control changes sample grouping only relative to ordinary RTRL
at these hyperparameters. It does not propagate gradients between the two CNN
evaluations. The detached comparison is the direct test of temporal encoder credit.
