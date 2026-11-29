# Pong results and discrepancy analysis

## Main result

The archived three-seed replication yielded **−6.722 ± 13.165** raw points
on Pong, compared with **18.9 ± 1.3** for DQN in Extended Data Table 2.
Our mean was **25.622 raw points lower**. Using the paper's random (−20.7)
and human (9.3) baselines, the human-normalized results were **46.6%** and
**132.0%**, an **85.4 percentage-point** gap, or approximately **64.7% lower**
relative to the paper's normalized result. The reported spreads describe
different variation. Ours is the sample standard deviation of three seed-level
means, each calculated from 30 games. The paper reports a standard deviation
across evaluation games. The three seed means, +8.467, −13.767 and −14.867,
each exceed the published random baseline and fall below the human baseline.
**Verdict: the above-human claim is not supported under our reduced-scale Pong
setting.** [Paper, Extended Data Table 2 and Figure 3](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf)
· [Three-seed summary](evidence/issue-28/summary.md) · [Per-seed rows](evidence/issue-28/per_seed.csv)

## Contributors to the gap

**Training budget and schedule.** We used 2.5 million agent decisions, reported
as 10 million nominal emulator frames with action repeat four. The paper states
50 million frames for its main result, and the released code reports decision
steps and scaled frame counts separately. Our warm-up, exploration and target
update schedules also differ from the released code. The three-seed mean rose
from −19.46 at 5M nominal frames to −11.30 at 9M and −6.72 at 10M. Seeds 2 and 3
both fell between 9M and 10M, so the late rise in the aggregate hides divergent
individual runs. The matched later-budget evaluation isolates the effect of
additional training under our recipe. [Paper/code counting audit](paper-code-audit.md)
· [Per-seed learning curves](evidence/issue-28/learning_curve_per_seed.csv)
· [Budget experiment #41](https://github.com/benyinshisan/MIAE01E1-1/issues/41)

**Replay capacity.** Our 200k replay capacity retains one fifth as many entries
as the paper's one-million-entry buffer. This changes the history available for
sampling. Its effect on Pong score is unmeasured without a capacity comparison
at fixed seeds, training budget and evaluation protocol. [Deviation table](deviations.md)
· [Capacity experiment #27](https://github.com/benyinshisan/MIAE01E1-1/issues/27)

**Seed 1 reproducibility.** Seed 1 scored +8.467 in the RTX 3080 Laptop archive
and −14.867 when retrained on an RTX 4070 Ti SUPER, a difference of 23.333 raw
points using unrounded averages. On the 4070, the archived and current software
recipes produced identical evaluation score vectors and final checkpoint hashes.
A fixed-input check also found small Q-value differences between compute
backends before learning. The evidence establishes backend sensitivity in the
forward calculation and rules out the tested version changes on the 4070. The
cause of the archived score remains unresolved without the original checkpoint
or the original environment. As a sensitivity check, substituting the 4070
rerun for the archived seed 1 changes the mean from −6.722 to −14.500, leaving
the above-human verdict unchanged. This alternative aggregation describes the
available 4070 records. [Cross-GPU investigation #38](https://github.com/benyinshisan/MIAE01E1-1/issues/38)
· [Archived per-seed rows](evidence/issue-28/per_seed.csv)

## Action-value claim from Extended Data Figure 2b

**Verdict: not supported on the tested checkpoint.** The test replayed 256
unique Pong fork observations over 64 opening seeds using the 4070 Ti SUPER
seed 1 retrain. Both branches used the same greedy continuation policy after
their first action. In 226 cases the branches had the same next-point outcome.
The 30 one-win, one-loss comparisons yielded nine higher Q-values for the
winning action, 21 lower values, and zero ties. Those pairs came from 28
distinct openings. The opening-level bootstrap interval for the fraction of
winning actions ranked higher was 14.29% to 46.67% in a post-hoc sensitivity
analysis.

The result applies to the checkpoint with SHA-256 prefix `df0cf1ff`, which
scored −14.867 in its final 30-game evaluation, and to the specified sampling
procedure. It compares next-point outcomes under a fixed continuation policy.
The DQN Q-value estimates discounted return, which can involve later points.
A next-point ranking mismatch therefore has a narrower interpretation than
incorrect long-horizon value estimation. The result leaves the behavior of the
archived 3080 policy and other seeds open.
[Paper, Extended Data Figure 2b](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=9)
· [Paired experiment, raw evidence and sensitivity analysis](evidence/issue-44/summary.md)

## Training-budget extension

In a local RTX 4070 Ti SUPER run with a 200k replay buffer, seed 1 scored
−14.867 after 2.5 million decisions and +17.933 after 5 million decisions.
Both values average 30 evaluation games from their corresponding checkpoints
on the same training trajectory. The gain was 32.800 points.
The first ten evaluation score vectors exactly matched the earlier 4070 seed 1
retrain. The final extension score was 8.633 points above the published human
baseline and 0.967 points below the paper's DQN score.

This result shows that additional training recovered much of the score gap
for this seed under our recipe. The result covers one of three planned seeds.
Seed 2 and seed 3 are pending, and the verdict for the archived three-seed
experiment at 2.5 million decisions still applies to that setting.
[Budget comparison](evidence/issue-41/summary.md)
· [Raw evaluations](../runs/pong-budget-5m-seed1/evaluations.json)
