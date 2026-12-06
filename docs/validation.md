# Validation evidence

Author: 陈博文 (2260031814).

## Automated regression suite

The full implementation has executable coverage for all eight modules. These
results accompany the cross-test Issues for the team's independent review;
see `full-implementation.md` for the review assignments.

On 2026-11-15, `python -m pytest -q` completed with **57 passed** in 34.12 seconds,
with no skipped or expected-failure tests, on the machine listed below.

After the Windows JSON-lock regression was added, a **new conda environment**
was created directly from `environment.yml`, followed by the documented CPU
PyTorch install and `pip install -e .`. With no shared dependency directory on
PYTHONPATH, the complete suite passed **58 tests in 35.13 seconds**. Verified
versions: Python 3.12.16, torch 2.4.1+cpu, NumPy 2.5.4, Gymnasium 1.0.0. This
provides the clean-install evidence requested by Issue #13.

After adding the zero-epsilon boundary tests identified while reviewing the
concurrent Agent PR #22, the same clean environment passed **60 tests in
34.83 seconds**, again without skips or expected failures. The paper-default
optimizer calculation is unchanged.

The new environment also completed `--smoke --seed 1 --device cpu`: 5,000 steps,
1,187 updates, 5 completed episodes, training wall time 69.17 seconds, final
logged 69.2 SPS, RSS 0.43 GiB, and all required output files. This CPU result was
measured while the separate full GPU run was active. The reported throughput
describes that concurrent workload.

## Issue #14: two 5,000-step smoke runs

Machine: Windows, NVIDIA RTX 3080 Laptop GPU, Python 3.12.16,
torch 2.4.1+cu121, Gymnasium 1.0.0, ALE 0.10.1, NumPy 2.5.4.
Run configuration and full metadata are stored beside each result.

| Evidence | smoke_seed1_a | smoke_seed1_b |
|---|---:|---:|
| Seed / steps / frames | 1 / 5,000 / 20,000 | 1 / 5,000 / 20,000 |
| Gradient updates | 1,187 | 1,187 |
| Completed training episodes | 5 | 5 |
| Training wall time, seconds | 16.6424 | 16.5522 |
| Final logged SPS | 304.4 | 286.9 |
| Process RSS, GiB | 1.15 | 1.15 |
| Mean of observed training episode returns | -20.2 | -20.2 |
| Final two-game evaluation mean | -21.0 | -21.0 |

Online and target model tensors matched **exactly** between the two runs, as
did episode/update counters and evaluation results. Wall clocks naturally differ.
Both runs produced events, configuration, results and a learning curve. Model
checkpoints used for this local comparison are excluded from Git.

These smoke-profile runs use reduced warm-up, capacity and evaluation count to
verify initialization, updates, evaluation, logging and repeatability.

## Issue #15: first full seed

The full local-GPU run uses
seed 1, 200,000 replay capacity, 2,500,000 agent steps and 30-game evaluation
every 1,000,000 training frames. Source implementation commit: `0a39511`.

The initial attempt (`seed1_cap200k_full`) reached about 504k steps before a
Windows file-reader lock prevented replacing progress.json. Its partial logs,
two evaluations and failure report are retained as debugging evidence.
Commit `d3b95ba` adds bounded retry for atomic JSON
replacement, with a regression test that simulates the lock (6 Runner tests
passed). The full seed was restarted from initialization as
`seed1_cap200k_complete`, using unchanged training hyperparameters.

The restarted run completed on **2026-11-16** on the local RTX 3080 Laptop GPU.
The recorded implementation is `d3b95ba`; the later zero-epsilon protection leaves
this run's default epsilon 0.01 calculation unchanged.

| Full-run evidence | Verified value |
|---|---:|
| Agent steps / nominal raw frames | 2,500,000 / 10,000,000 |
| Gradient updates | 621,875 |
| Completed training episodes | 1874 |
| Evaluation rounds / games per round | 10 / 30 |
| Final raw return mean | 8.466667 |
| Final population standard deviation | 7.894020 |
| Human-normalized score | 97.222% |
| Training-loop wall time, including evaluation | 11688.96 seconds (3.247 hours) |
| Recorded experiment clock | 11690.27 seconds |
| Last logged training SPS | 238.82 |
| Peak sampled process RSS | 6.277 GiB |
| JSON metric records checked | 11882 |

Artifact verification checked the full step sequence, episode/update counters,
all ten evaluation frame labels, each 30-game score vector, recomputed mean,
population standard deviation and normalization, finite scalar logs, and the
TensorBoard event stream. The saved policy and target parameters are finite;
the local checkpoint's SHA256 is recorded in `verification.json`.

See [the signed implementation report](implementation-report.md) for the ten-round
table and plots. Evidence is stored in
[`runs/seed1_cap200k_complete`](../runs/seed1_cap200k_complete/), including
`result.json`, `evaluations.json`, `metrics.jsonl`, events, configuration,
environment metadata, `curves.png`, `evaluation_curve.png` and `verification.json`.
The checkpoint is retained locally; logs and figures are versioned.

The run uses the frozen project counting convention. The paper and released-code
comparison, including the warm-up schedule, is documented in
[paper-code-audit.md](paper-code-audit.md).

## Issue #24: seeds 2 and 3

Author: 2260031685 沈坤龙.

Seeds 2 and 3 use the same frozen protocol as seed 1: 200,000 replay capacity,
2,500,000 agent steps (10,000,000 nominal frames), one 30-game evaluation every
1,000,000 nominal frames, and evaluation epsilon 0.05. The resolved `config.json`
differs from the reference run only in `run.seed` and `run.run_name`. Seed 3's
production code is unchanged from `a7f8c7c`; launch commit `83f057f` only added
run artifacts.

| Evidence | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| Source commit at launch | `d3b95ba` | `7a73983` | `83f057f` (code `a7f8c7c`) |
| Agent steps / nominal frames | 2,500,000 / 10,000,000 | 2,500,000 / 10,000,000 | 2,500,000 / 10,000,000 |
| Gradient updates | 621,875 | 621,875 | 621,875 |
| Evaluation rounds × games | 10 × 30 | 10 × 30 | 10 × 30 |
| Final raw return mean | 8.466667 | −13.766667 | −14.866667 |
| Final population std | 7.894020 | 4.152777 | 3.242770 |
| Human-normalized | 97.222% | 23.111% | 19.444% |
| Wall clock (s) | 11,690.27 | 3,566.22 | 2,217.70 |
| Peak sampled RSS (GiB) | 6.277 | 6.273 | 6.503 |

All three final score vectors contain 30 games; the recorded means and
population standard deviations were recomputed from `evaluations.json`. Seed 3
also loads its checkpoint for a one-game replay (raw score −16.0, validation seed
20,003). Checkpoints stay outside Git; SHA-256 values are recorded in each run's
`verification.json` (seed 3:
`aaed2754db34bfba3fc4209f56c5dc98501cc3dd46eb7f762cdddac0e38dcf38`).

The three-seed table is generated by `python -m miae01_dqn.summary` and stored in
[`docs/evidence/issue-28/summary.md`](evidence/issue-28/summary.md): the mean of
the three seed means is **−6.722**, the sample standard deviation is **13.165**
(`ddof=1`), and the human-normalized score is **46.6%**. The large spread is why
the report keeps the per-seed rows next to the pooled value.

## Issue #40: full checkpoint/resume (local only)

Author: 2260031685 沈坤龙.

This worktree adds opt-in full training checkpoints; `--save-checkpoints` still
writes only the legacy final `agent.pt`. `--checkpoint-every-steps N` writes an
atomic, validated `checkpoint.pt`; `--resume-from` (alias `--resume`) continues
from a run directory or checkpoint file. The contract, copy rules and limits are
in [checkpoint-resume.md](checkpoint-resume.md).

Local verification used the worktree with
`PYTHONPATH=$PWD ../MIAE01E1-1/.venv/bin/python`, Python 3.12.16,
torch 2.4.1+cu121, NumPy 2.5.5, gymnasium 1.0.0 and ale-py 0.10.1 on CPU:

| Check | Result |
|---|---|
| `pytest -q tests/test_checkpoint_resume.py` | 9 passed |
| Full `pytest -q` | 112 passed, 1 skipped |
| Interrupted vs uninterrupted | identical non-SPS metrics, evaluations, policy/target, replay arrays/RNGs, trainer counters, evaluator RNG and final ALE state |
| Actual CLI entry | interrupted run copied to a new directory; `--resume`/`--resume-from` completed it (the store_true `smoke` default is filtered) |
| Later checkpoint lost | resumes from the previous boundary and reproduces the uninterrupted final state |
| `--save-checkpoints` alone | `agent.pt` only; no multi-GB `checkpoint.pt` |
| Restored returns deque | `maxlen=100`; final mean over the last 100 of 150 episodes is identical |

The skip is the pre-existing CUDA-unavailable guard. TensorBoard events are
append-only, so they may retain scalars written after the last checkpoint;
`metrics.jsonl` is the exact log. No Colab or online execution was performed or
is claimed.

## Issue #44: full CPU replay on 2026-12-05

An independent replay at `3d9465e` used the original frozen protocol and the
4070 seed 1 retraining weight. The Q tool verified the weight and configuration
SHA-256 before replay. All 64 openings reproduced the 256 fork records and
branch traces byte for byte. The replay returned 30 valid pairs, nine with the
winning action ranked higher, with the original Wilson interval and verdict.
The model and new replay output remain outside Git. [Frozen protocol and reproduction command](evidence/issue-44/summary.md)

## Issue #28: frozen result index

Baseline regeneration, the opt-in #41 comparison and the #50 archive checks
were repeated on 2026-12-03 in a local CPU environment after combining the
reviewed #50 and #52 changes. The commands wrote new outputs to temporary
directories for comparison with the archive.

The default command
`python -m miae01_dqn.summary --runs-dir runs --output-dir <tmp> --seeds 1,2,3`
exited 0. The three per-seed CSV files were byte-identical to
[`evidence/issue-28`](evidence/issue-28/summary.md), and `summary.json` differed
only in generation time and output path. The three seed means remain
8.467, −13.767 and −14.867; the mean is −6.722 and the sample standard
deviation is 13.165 (`ddof=1`). A seed 1-only run also exited 0 with a null
sample standard deviation, and requesting a missing seed 4 produced explicit
missing-seed warnings.

The opt-in command from [training-budget-comparison.md](training-budget-comparison.md)
exited 0 with three complete pairs. It reproduced the archived paired gains
32.800, 31.867 and 24.900, mean 29.856, sample standard deviation 4.317, and a
5M-decision mean of 15.356. The CSV was byte-identical to the archived
[#41 output](evidence/issue-41/summary.md).

The [#44 Q-value entry](evidence/issue-44/summary.md) documents the frozen
protocol, checkpoint SHA-256, 256 replay-verified forks, 30 valid pairs and the
reproduction command. Its rerun needs the external seed 1 checkpoint, so only
the entry point and archived arithmetic were checked here.

For #50, `tools/verify_pong_imitation_evidence.py --root docs/evidence/pong-imitation`
exited 0 and recomputed the 258/300 formal win rate plus the equal-budget search
counts. The archive also passes `sha256sum -c SHA256SUMS`, including the
[21–2 replay](evidence/pong-imitation/demo/pong-challenger-win-21-2.mp4), its
[replay metadata](evidence/pong-imitation/demo/replay.json), and the
[equal-budget search table](evidence/pong-imitation/README.md) with the
[raw search](evidence/pong-imitation/search/search.json),
[failure pools](evidence/pong-imitation/search/failure-pools.json) and
[nine-game replay check](evidence/pong-imitation/formal/formal-replay-check.json).

The [matched-budget chart](evidence/issue-28/pong-search-matched-budget.png)
shows 24 unique failures from uniform search and 37 from proxy-ranked search
at the shared budget of 19,172 frames. Only trials that finish within the budget
count. The two arms share development and candidate-generation costs. To
regenerate the chart from the verified archive:

```bash
python -m tools.verify_pong_imitation_evidence --search-plot docs/evidence/issue-28/pong-search-matched-budget.png
```

The opt-in summary integration verifies the same archive checksums and
recomputes the failure pools and spend windows:

```bash
python -m miae01_dqn.summary --runs-dir runs --output-dir docs/evidence/issue-28 \
    --seeds 1,2,3 --failure-search-root docs/evidence/pong-imitation
```

It writes the positive `failure_search` block to `summary.json`, the
[matched-budget chart](evidence/issue-28/pong-search-matched-budget.png) and the
per-trial [replay list](evidence/issue-28/pong-search-trials.csv); the archived
Issue #28 summary was generated with this flag. The scenario plan is
[scenarios.json](evidence/pong-imitation/search/scenarios.json), and the
standalone verifier CLI is
`python -m tools.verify_pong_imitation_evidence --search-plot <png>`.
The replay CSV labels `executed_prefix_json` (the actual joint action prefix as
JSON) and `continuation_seed`; a blank `status` means no status was recorded.
The default baseline command is unchanged and marks `failure_search`
unavailable only because `--failure-search-root` was not selected.

### Issue #27 capacity ablation (2026-12-06)

Six runs completed on the RTX 4070 Ti SUPER used for the archive: replay
capacities 50k and 100k, seeds 1, 2 and 3. Every run used the same 2.5M
decisions / 10M nominal frames, 30-game evaluations every 1M frames and
evaluation epsilon 0.05 as the 200k reference; only `algo.replay_capacity`
changed. Each run has a `verification.json` with the frozen command, source
commit, `agent.pt` SHA-256 and the maximum `rss_bytes` sample from its
TensorBoard events.

| Capacity | Seeds | Final mean | Paired difference vs 200k | Mean wall clock | Mean peak RSS |
|---:|---|---:|---|---:|---:|
| 50,000 | 1, 2, 3 | -2.978 | +3.744 (per seed: -6.400, +7.400, +10.233) | 3832.6 s | 2.32 GiB |
| 100,000 | 1, 2, 3 | -8.311 | -1.589 (per seed: -13.967, +2.467, +6.733) | 3814.7 s | 3.64 GiB |

The 200k reference is -6.722 +/- 13.165 across the three seed means. The
per-seed differences are not a monotonic capacity effect: seed 1 prefers the
200k buffer, while seeds 2 and 3 score higher at both smaller capacities. The
combined learning curves are archived as
[capacity_ablation_learning_curve.png](evidence/issue-28/capacity_ablation_learning_curve.png)
with the underlying
[capacity_ablation_learning_curve.csv](evidence/issue-28/capacity_ablation_learning_curve.csv);
each run also has its own `curves.png` and `evaluations.json`. The archived
[summary](evidence/issue-28/summary.md) now contains both
`capacity_ablation` rows and `warnings` is empty. Regenerate it with the same
default command:

```bash
python -m miae01_dqn.summary --runs-dir runs --output-dir docs/evidence/issue-28 \
    --seeds 1,2,3 --failure-search-root docs/evidence/pong-imitation
```

The six run directories are `runs/seed{1,2,3}_cap{50k,100k}_complete/`.
