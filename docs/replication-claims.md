# Replication claims and experiment scope

We reproduce the Pong case from Mnih et al. (2015) using the Gymnasium ALE benchmark.
The [deviation table](deviations.md) records differences in scale, preprocessing and
training schedules. The [paper and code audit](paper-code-audit.md) explains how the
released Torch7 driver's decision counter relates to the paper's frame terminology.

## Claim 1. Above-human Pong play

[Extended Data Table 2](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=11)
reports a DQN mean of 18.9, a professional human score of 9.3 and a random-policy score
of −20.7. We test whether a DQN trained from Atari frames and game rewards exceeds
9.3 after 2.5 million agent decisions, equivalent to 10 million nominal emulator
frames, with a 200,000-transition replay capacity.

| Seed | Launch commit | GPU | Final 30-game mean | Archived evidence |
|---|---|---|---:|---|
| 1 | `d3b95ba` | RTX 3080 Laptop | +8.467 | [configuration](../runs/seed1_cap200k_complete/config.json), [environment](../runs/seed1_cap200k_complete/environment.json), [evaluations](../runs/seed1_cap200k_complete/evaluations.json), [checkpoint record](../runs/seed1_cap200k_complete/verification.json) |
| 2 | `7a73983` | RTX 4070 Ti SUPER | −13.767 | [configuration](../runs/seed2_cap200k_complete/config.json), [environment](../runs/seed2_cap200k_complete/environment.json), [evaluations](../runs/seed2_cap200k_complete/evaluations.json), [checkpoint record](../runs/seed2_cap200k_complete/verification.json) |
| 3 | `83f057f` | RTX 4070 Ti SUPER | −14.867 | [configuration](../runs/seed3_cap200k_complete/config.json), [environment](../runs/seed3_cap200k_complete/environment.json), [evaluations](../runs/seed3_cap200k_complete/evaluations.json), [checkpoint record](../runs/seed3_cap200k_complete/verification.json) |

All three archived environment records list Torch 2.4.1+cu121, NumPy 2.5.4,
Gymnasium 1.0.0 and ALE 0.10.1. Seed 2 and seed 3 verification records also list
Python 3.12.16. Report missing environment details as unrecorded when they cannot be
recovered from the corresponding run.

**Verdict: not supported under our reduced-scale Pong setting.** The
[three-seed summary](evidence/issue-28/summary.md) reports −6.722 ± 13.165,
with sample standard deviation across seed means. The DQN reference is 25.622
raw points higher, and normalized performance is 46.6% versus the paper's 132.0%.
All three archived seeds exceed the paper's random-policy baseline. The same-seed
4070 retrain in [#38](https://github.com/benyinshisan/MIAE01E1-1/issues/38) is a
separate reproducibility check. The archived checkpoint retrieval and independent
hash checks are tracked in [#24](https://github.com/benyinshisan/MIAE01E1-1/issues/24).

## Claim 2. Q-values distinguish actions before a Pong point

[Extended Data Figure 2b](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=9)
shows a Pong state in which the up action retains a high predicted value while the
down action's value drops before it would lose the point. In our test, both branches
start from the same state and differ in the first action. A fixed greedy policy then
continues each branch until a point or a timeout. Among pairs with one win and one
loss, report how often the Q-value ranks the winning action higher. Report the number
of eligible and excluded cases, ties, and the exact weights used. Any verdict applies
to the checked checkpoints and the predeclared sampling procedure.
[Issue #44](https://github.com/benyinshisan/MIAE01E1-1/issues/44)

**Verdict on the 4070 seed 1 retrain: not supported.** In 30 one-win,
one-loss cases, nine winning actions had higher Q-values and 21 had lower
values. The 30 cases came from 28 openings. The [Q-value evidence](evidence/issue-44/summary.md)
contains the frozen protocol, 256 verified forks, the raw branch traces and
the opening-level sensitivity analysis.

## Extension. Effect of training duration

Fix the learning configuration, replay capacity at 200,000, seeds 1–3 and the
evaluation protocol. Compare the 2.5 million-decision result with a predeclared later point
from the same training trajectory for each seed. The later point is 5 million
decisions. Report per-seed paired differences, actual hardware, and the
remaining distances to 9.3 and 18.9. This extension tests the
effect of additional training under the project recipe. The opt-in summary
comparison is implemented and documented in
[training-budget-comparison.md](training-budget-comparison.md); the default
Issue #28 report remains unchanged.
[Issue #41](https://github.com/benyinshisan/MIAE01E1-1/issues/41)

**All three seed means exceed the published human benchmark at 5M decisions.**
Their mean was 15.356 ± 4.610 raw points, 6.056 above the published human score
and 3.544 below the paper's DQN mean. The within-run gain was 29.856 ± 4.317
points. Both spreads are sample standard deviations across the three seeds.
Seed 1 used the original runtime; seeds 2 and 3 used the checkpoint-enabled
runtime. The compatibility run matched 53 training metrics over the first
16,000 seed 1 decisions, and the first ten evaluation vectors for seeds 2 and
3 matched their previous runs exactly. The human-score comparison describes
these three observed seed means; seed 3 was 0.733 points above the reference.
The main replication claim still uses the archived 2.5M setting. [Budget comparison](evidence/issue-41/summary.md) · [Runtime and verification](training-budget-comparison.md)
