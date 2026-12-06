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
sampling. A fixed-seed, fixed-budget comparison is now archived: at 50k the
three per-seed differences against 200k are -6.400, +7.400 and +10.233 (mean
+3.744); at 100k they are -13.967, +2.467 and +6.733 (mean -1.589). The spread
is large and the effect is not monotonic, so this does not support a simple
"larger buffer is better" claim. [Deviation table](deviations.md)
· [Capacity experiment #27](https://github.com/benyinshisan/MIAE01E1-1/issues/27)
· [Archived summary](evidence/issue-28/summary.md)

**Seed 1 reproducibility.** Seed 1 scored +8.467 in the RTX 3080 Laptop archive
and −14.867 when retrained on an RTX 4070 Ti SUPER, a difference of 23.333 raw
points using unrounded averages. On the 4070 retrain, the two tested software
recipes (`d3b95ba` with NumPy 2.5.4 and `d1af1f5`) produced identical evaluation
score vectors and final checkpoint hashes. This rules out those tested version
changes for that retrain, not the 3080 archive. A fixed-input check also found
small Q-value differences between compute backends before learning. The evidence
establishes backend sensitivity in the forward calculation. The cause of the
archived score remains unresolved. The original laptop checkpoint is preserved
and was used in the December 6 single-player replay study; its historical
backend flags were not fully recorded. The newer four-game TF32 comparison
is documented in [the course report](course-report.md#4-reproducibility-and-numerical-sensitivity).
As a sensitivity check, substituting the 4070
rerun for the archived seed 1 changes the mean from −6.722 to −14.500, leaving
the above-human verdict unchanged. This alternative aggregation describes the
available 4070 records. [Cross-GPU investigation #38](https://github.com/benyinshisan/MIAE01E1-1/issues/38)
· [Archived per-seed rows](evidence/issue-28/per_seed.csv)

## Action-value claim from Extended Data Figure 2b

**Verdict: not supported on the single tested checkpoint.** The test replayed
256 unique Pong fork observations over 64 opening seeds using the 4070 Ti SUPER
seed 1 retrain, with 958 duplicate forks skipped. Both branches used the same
greedy continuation policy after their first action. In 226 cases the branches
had the same next-point outcome; there were zero timeouts and zero replay
mismatches. The 30 one-win, one-loss comparisons yielded nine higher Q-values
for the winning action, 21 lower values, and zero ties. Those pairs came from
28 distinct openings. The opening-level bootstrap interval for the fraction of
winning actions ranked higher was 14.29% to 46.67% in a post-hoc sensitivity
analysis.

The result applies to the checkpoint with SHA-256 prefix `df0cf1ff`, which
scored −14.867 in its final 30-game evaluation, and to the specified sampling
procedure. The comparison ran on CPU with one thread. It compares next-point
outcomes under a fixed continuation policy.
The DQN Q-value estimates discounted return, which can involve later points.
A next-point ranking mismatch therefore has a narrower interpretation than
incorrect long-horizon value estimation. The result leaves the behavior of the
archived 3080 policy and other seeds open.
[Paper, Extended Data Figure 2b](https://storage.googleapis.com/deepmind-media/dqn/DQNNaturePaper.pdf#page=9)
· [Paired experiment, raw evidence and sensitivity analysis](evidence/issue-44/summary.md)

## Training-budget extension

On the local RTX 4070 Ti SUPER with a 200k replay buffer, all three seeds
improved between 2.5M and 5M decisions. Each pair compares two 30-game
evaluations from the same trajectory. Seed gains were 32.800, 31.867 and
24.900 points, giving a mean gain of 29.856 ± 4.317 across seeds. Mean score
at 5M was 15.356 ± 4.610, 6.056 above the published human baseline and 3.544
below the paper's DQN score. Seed 3 reached 10.033, only 0.733 above the
human baseline, showing variation in the benefit across seeds. [Budget comparison](evidence/issue-41/summary.md) · [Raw evaluations by run](training-budget-comparison.md#archived-runs)

The extension uses 4070 runs for all three seeds: `runs/pong-budget-5m-seed1`
at launch commit `fdce4db` and seeds 2–3 at `e63c69a`, all with NumPy 2.5.5.
Its 2.5M seed 1 value comes from that run's own trajectory. The 3080 seed 1
archive remains in the main replication table, whose scope is 2.5M decisions.
The 5M comparison uses three seed means and the published human reference as a
fixed benchmark; it is descriptive of these three observed runs, not an
estimate of expected performance or uncertainty for other runs.
