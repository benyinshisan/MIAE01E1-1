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
    --budget-run runs/seed1_cap200k_budget20m \
    --budget-run runs/seed2_cap200k_budget20m \
    --budget-run runs/seed3_cap200k_budget20m \
    --budget-points 10M,20M
```

- `--budget-run RUN` selects one run directory (or a directory name under
  `--runs-dir`). Repeat it for every run to include.
- `--budget-points FRAMES` sets exactly two nominal-frame points. Values accept
  `10M`/`20M` or exact integers; the default is `10M,20M`.
- No budget selection means no comparison section, CSV or summary key, so the
  archived Issue #28 output and the existing summary command are unchanged by
  default.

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
- the run itself passes the normal complete-run validation used by the summary
  (status `complete`, configured agent-step/frame budget reached, final
  evaluation at the final frame).

A point with 29 scores, a missing frame, a duplicate frame, or an unfinished run
is reported as missing/incomplete and does not produce a paired difference.

## Reported values

`summary.json` gains `training_budget_comparison` with:

- `requested_points`, the two nominal frames;
- one entry per selected run: seed, capacity, frames, status, error, hardware
  from `environment.json`, per-point games/mean/population std/raw scores, and
  `paired_difference`;
- `paired_seeds`, `n_pairs`, `per_seed_paired_differences`;
- `mean_paired_difference` and `sample_std_paired_difference` (`ddof=1` over the
  paired differences);
- unique `hardware` records and warning messages for missing/incomplete points.

`training_budget_comparison.csv` contains one row per selected run with both
point means and the paired difference. `summary.md` gains a
"训练预算对比" section with the per-seed table, actual hardware and the aggregate
sample standard deviation.

When only one seed has a complete pair, the mean difference is still reported,
`sample_std_paired_difference` is `null`, and both the warnings and Markdown state
that the sample standard deviation cannot be computed.
