# Training-budget comparison (Issue #41)

The default `python -m miae01_dqn.summary` report is unchanged: it still reports
the archived 2.5M-decision / 10M-nominal-frame runs. The training-budget
comparison is opt-in and only reads runs selected explicitly on the command line.

## Command

```bash
python -m miae01_dqn.summary \
    --runs-dir runs \
    --output-dir docs/evidence/issue-41 \
    --seeds 1,2,3 \
    --budget-run runs/pong-budget-5m-seed1 \
    --budget-run runs/pong-budget-5m-seed2 \
    --budget-run runs/pong-budget-5m-seed3 \
    --budget-points 10M,20M
```

- `--budget-run RUN` selects one run directory (or a directory name under
  `--runs-dir`). Repeat it for every run to include.
- `--budget-points FRAMES` sets exactly two nominal-frame points. Values accept
  `10M`/`20M` or exact integers; the default is `10M,20M`.
- No budget selection means no comparison section, CSV or summary key, so the
  archived Issue #28 output and the existing summary command are unchanged by
  default.
- The main table is pinned to the archived 10M nominal-frame budget. A real 20M
  run added under `runs/` cannot displace it, and runs passed with
  `--budget-run` are also excluded from main-table selection.

## Pairing rule

Both points are read **from the same run** for each seed. The later point must
be a later evaluation on that run's trajectory; runs are never combined across
different training attempts for one pair. The paired difference is

```text
mean(30-game return at the later point) - mean(30-game return at the earlier point)
```

Each point is validated before it can contribute:

- an exact `evaluations.json` round at the requested `at_frame`;
- exactly 30 raw episode scores, all finite;
- the recorded mean and population standard deviation match the raw scores;
- the recorded mean/std are numeric and finite, and no mean/std computation
  overflows into a non-finite value;
- the run itself passes the normal complete-run validation used by the summary
  (status `complete`, configured agent-step/frame budget reached, final
  evaluation at the final frame).

A point with 29 scores, a missing frame, a duplicate frame, an invalid
mean/std, or an unfinished run is reported as missing/incomplete and does not
produce a paired difference.

If the same seed is selected more than once, **all** of that seed's runs are
marked `duplicate_seed` and excluded from the aggregate; duplicates are never
treated as independent pairs and never overwrite each other in
`per_seed_paired_differences`.

## Reported values

`summary.json` gains `training_budget_comparison` with:

- `requested_points`, the two nominal frames;
- one entry per selected run: seed, capacity, frames, status, error, hardware
  from `environment.json`, `duplicate_seed`, per-point games/mean/population
  std/raw scores, and `paired_difference`;
- `requested_seeds`, `paired_seeds`, `missing_paired_seeds`,
  `duplicate_seeds`, `n_pairs`, `per_seed_paired_differences`;
- `mean_paired_difference` and `sample_std_paired_difference` (`ddof=1` over the
  paired differences);
- unique `hardware` records and warning messages for missing/incomplete points.

`training_budget_comparison.csv` contains one row per selected run with both
point means, the paired difference and the duplicate-seed flag. `summary.md`
gains a "训练预算对比" section with the per-seed table, actual hardware, the
aggregate sample standard deviation, and explicit lists of duplicate seeds and
requested seeds that have no complete pair.

When a valid pair exists, the report also includes the later-point mean across
paired seeds, its distances to 9.3 and 18.9, and
`training_budget_learning_curve.png` drawn from those runs' evaluation histories.

A requested seed that has no complete pair is listed in `missing_paired_seeds`
and in the warnings, even when the other seeds do pair successfully.

When only one seed has a complete pair, the mean difference is still reported,
`sample_std_paired_difference` is `null`, and both the warnings and Markdown state
that the sample standard deviation cannot be computed.

## Archived runs

Each run finished 5M decisions and 1,246,875 updates on the RTX 4070 Ti SUPER,
with a 200k replay capacity and 20 evaluations of 30 games each. The selected
2.5M and 5M points are the tenth and twentieth evaluations. All 60 round
means were independently recomputed from the raw scores. For seeds 2 and 3,
the first ten score vectors matched their respective 2.5M archives. Seed 1's
2.5M comparison point comes from its 4070 extension run.

| Seed | 2.5M mean | 5M mean | Paired gain | Raw records |
| --- | ---: | ---: | ---: | --- |
| 1 | −14.867 | 17.933 | 32.800 | [evaluations](../runs/pong-budget-5m-seed1/evaluations.json) · [verification](../runs/pong-budget-5m-seed1/verification.json) |
| 2 | −13.767 | 18.100 | 31.867 | [evaluations](../runs/pong-budget-5m-seed2/evaluations.json) · [verification](../runs/pong-budget-5m-seed2/verification.json) |
| 3 | −14.867 | 10.033 | 24.900 | [evaluations](../runs/pong-budget-5m-seed3/evaluations.json) · [verification](../runs/pong-budget-5m-seed3/verification.json) |

Seed 1 used launch commit `fdce4db`. Seeds 2 and 3 used local runtime
`e63c69a` with periodic checkpointing. The archived scientific settings are
identical across the runs. On the same GPU, the checkpoint-enabled runtime
matched all 53 comparable training metric rows from the first 16,000
decisions of the seed 1 archive, including the window covering 875 updates.
The comparison uses actual probe rows through decision 16,000 and excludes
wall-clock throughput and evaluation records. [Probe metrics](evidence/issue-41/compatibility-training-metrics.jsonl) · [Seed 1 metrics](../runs/pong-budget-5m-seed1/metrics.jsonl)
Seeds 2 and 3 finished without resuming. Their final weights and full replay
checkpoints are stored outside Git, with weight SHA-256 values in the run
verification records. For these two runs, the archived config uses a relative
log directory for reproduction. Each verification record preserves the
SHA-256 of its original runtime config. [Frozen plan](evidence/issue-41/plan.json) · [Runtime check](evidence/issue-41/compatibility.json) · [Archive checksums](evidence/issue-41/SHA256SUMS)
