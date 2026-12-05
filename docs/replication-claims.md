# Replication claims and experiment scope

We reproduce the Pong case from Mnih et al. (2015) using the Gymnasium ALE benchmark.
The [deviation table](deviations.md) records item-level differences in game scope, budget
and counting units, replay, warm-up, exploration, target updates and evaluation, each with
the paper setting, project setting and reason. The [paper and code audit](paper-code-audit.md)
explains how the released Torch7 driver's decision counter relates to the paper's frame
terminology.

**Source and licence.** The reference is the released Torch7 DQN 3.0 source at
`google-deepmind/dqn` commit `9d9b1d1` (2017-04-06). Its `dqn/LICENSE` permits
academic use, reproduction and distribution only for evaluating and reviewing claims
made in the Nature paper; commercial use is prohibited. This project does not
redistribute that source. The implementation is written for this project; its Atari
wrappers and replay buffer adapt `cleanrl` at `fe8d8a0` (MIT). The per-file
derivation for `envs.py`, `buffer.py`, `agent.py`, `trainer.py`, `network.py`,
`config.py`, `evaluator.py` and `runner.py` is in
[README §6](../README.md#6-starting-code-credits-and-license), with licence texts
in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Claim 1. Above-human Pong play

[Extended Data Table 2](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=11)
reports a DQN mean of 18.9, a professional human score of 9.3 and a random-policy score
of −20.7. We test whether a DQN trained from Atari frames and game rewards exceeds
9.3 after 2.5 million agent decisions, equivalent to 10 million nominal emulator
frames, with a 200,000-stored-observation replay capacity (the project's counting
unit; see deviation A3).

| Seed | Launch commit | GPU | Final 30-game mean | Archived evidence |
|---|---|---|---:|---|
| 1 | `d3b95ba` | RTX 3080 Laptop | +8.467 | [configuration](../runs/seed1_cap200k_complete/config.json), [environment](../runs/seed1_cap200k_complete/environment.json), [evaluations](../runs/seed1_cap200k_complete/evaluations.json), [checkpoint record](../runs/seed1_cap200k_complete/verification.json) |
| 2 | `7a73983` | RTX 4070 Ti SUPER | −13.767 | [configuration](../runs/seed2_cap200k_complete/config.json), [environment](../runs/seed2_cap200k_complete/environment.json), [evaluations](../runs/seed2_cap200k_complete/evaluations.json), [checkpoint record](../runs/seed2_cap200k_complete/verification.json) |
| 3 | `83f057f` | RTX 4070 Ti SUPER | −14.867 | [configuration](../runs/seed3_cap200k_complete/config.json), [environment](../runs/seed3_cap200k_complete/environment.json), [evaluations](../runs/seed3_cap200k_complete/evaluations.json), [checkpoint record](../runs/seed3_cap200k_complete/verification.json) |

All three archived environment records list Torch 2.4.1+cu121, NumPy 2.5.4,
Gymnasium 1.0.0 and ALE 0.10.1. Seed 2 and seed 3 verification records also list
Python 3.12.16. Report missing environment details as unrecorded when they cannot be
recovered from the corresponding run.

These three rows are archived 2.5M-decision training runs, not retrains. Each run
directory holds `metrics.jsonl` and `events.out.tfevents.*` training logs. Checkpoints
are deliberately kept outside Git; the verification records give their SHA-256
prefixes `d69c13b9`, `74445663` and `aaed2754`. The
[three-seed summary](evidence/issue-28/summary.md) was regenerated on
2026-12-05 from the archived evaluations.

**Verdict: not supported under our reduced-scale Pong setting.** The
[three-seed summary](evidence/issue-28/summary.md) reports −6.722 ± 13.165,
with sample standard deviation across seed means. The DQN reference is 25.622
raw points higher, and normalized performance is 46.6% versus the paper's 132.0%.
All three archived seeds exceed the paper's random-policy baseline. The same-seed
4070 retrain in [#38](https://github.com/benyinshisan/MIAE01E1-1/issues/38) is a
separate reproducibility check, not a fourth seed: it lives in
`runs/seed1_cap200k_retrain` in the original training checkout, not in this archive,
and its checkpoint SHA-256 prefix is `df0cf1ff`. It is used for the #38 comparison and
the #44 Q test only. The archived checkpoint retrieval and independent hash checks are
tracked in [#24](https://github.com/benyinshisan/MIAE01E1-1/issues/24).

## Claim 2. Q-values distinguish actions before a Pong point

[Extended Data Figure 2b](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=9)
shows a Pong state in which the up action retains a high predicted value while the
down action's value drops before it would lose the point. In our test, both branches
start from the same state and differ in the first action. A fixed greedy policy then
continues each branch until a point or a timeout. Among pairs with one win and one
loss, report how often the Q-value ranks the winning action higher. Report the number
of eligible and excluded cases, ties, and the exact weights used. Any verdict applies
to the single frozen checkpoint and the predeclared sampling procedure.
[Issue #44](https://github.com/benyinshisan/MIAE01E1-1/issues/44)

**Verdict on the single frozen 4070 seed 1 retrain checkpoint: not supported.**
The exact weights are checkpoint SHA-256
`df0cf1ffb1ffe19671c3df10e739821c8262e59129c9f45d379a59d45aab9ec2`, run on CPU
with one thread. Of 64 opening seeds, 256 fork observations passed replay
verification; 958 duplicate forks were skipped. In 30 one-win, one-loss cases
from 28 openings, nine winning actions had higher Q-values and 21 had lower
values, with zero ties. The remaining 226 cases had the same next-point outcome;
there were zero timeouts and zero replay mismatches. The protocol was frozen on
2026-11-29T19:30Z. The [Q-value evidence](evidence/issue-44/summary.md) contains
the frozen protocol, the raw branch traces and the opening-level sensitivity
analysis. This verdict
does not extend to the archived 3080 policy, seeds 2–3, or the 5M checkpoints.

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

**All three observed seed means exceed the published human benchmark at 5M decisions.**
Their mean was 15.356 ± 4.610 raw points, 6.056 above the published human score
and 3.544 below the paper's DQN mean. The within-run gain was 29.856 ± 4.317
points. Both spreads are sample standard deviations across the three seeds; this
is a description of these three runs, not a population estimate.
The runs are `runs/pong-budget-5m-seed{1,2,3}`. Seed 1 launched at `fdce4db`;
seeds 2 and 3 used the checkpoint-enabled runtime at `e63c69a`. All three used
NumPy 2.5.5 on an RTX 4070 Ti SUPER, and each 2.5M comparison point is the tenth
evaluation of that same 5M-decision trajectory. The compatibility run matched 53
training metrics over the first 16,000 seed 1 decisions, and the first ten
evaluation vectors for seeds 2 and 3 matched their previous runs exactly. The
human-score comparison describes these three observed seed means; seed 3 was
0.733 points above the reference. The budget summary was generated on
2026-12-03T04:47Z. The main replication claim still uses the archived 2.5M
setting. [Budget comparison](evidence/issue-41/summary.md) · [Runtime and verification](training-budget-comparison.md)
