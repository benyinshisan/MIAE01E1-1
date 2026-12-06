# DQN on Pong: Reproduction, Training Budget and Adversarial Play

MIAE01 - Machine Learning Programming and Tools, 2026-2027

Project team: 陈博文 2260031814; 沈坤龙 2260031685; 黄俊皓 2260032112.

Report preparation and December 6 experiments: 陈博文 2260031814.

## Abstract

We reproduce the Nature DQN architecture and learning procedure on Atari Pong through an eight-module implementation. Under the project's reduced setting of 2.5 million agent decisions and a 200,000-entry replay buffer, the three archived training seeds achieve a mean raw score of -6.722 with a sample standard deviation of 13.165. The published professional-human reference is 9.3. The above-human claim is therefore **not supported under our reduced-scale setting**. A controlled training-budget extension improves three matched trajectories by 29.856 ± 4.317 points when training continues from 2.5M to 5M decisions. All three final means exceed the published human reference. A separate next-point probe finds that only 9 of 30 eligible action pairs rank the winning action higher by Q-value. We extend the study to two-player Pong, where a frozen DQN faces a learned pixel-geometry challenger. Complete-state action interventions establish that changing the left paddle can alter the target's decisions before the ball path changes and can reverse the next point in individual cases. The evidence separates this local causal effect from an average advantage of rapid direction changes. We provide model fingerprints, raw outcomes, declared budgets, executable checks and a completed 4,500-game cross-target study. Indago-assisted challengers win 90.7%, 88.7% and 97.7% against the three frozen targets, but their gain over equal-cost ordinary learning remains inconclusive.

## 1. Replication questions and evidence

Mnih et al. [1] combine convolutional value approximation, experience replay and a target network to learn Atari control from pixels and reward. Our replication focuses on Pong, rather than aggregating across the original 49 games. Two paper-linked questions organize the analysis.

**RQ1: Human-level Pong performance.** Extended Data Table 2 reports DQN 18.9 ± 1.3, a professional human 9.3 and a random policy -20.7. We compare the final evaluation of each reduced-budget training run with those references. The prespecified decision concerns the human baseline; merely exceeding random play is a different result.

**RQ2: Value estimates and subsequent performance.** Extended Data Figure 2b motivates an operational next-point diagnostic. From the same emulator state, we compare UP and DOWN followed by a fixed greedy policy, then ask whether the action winning the next point had the larger Q-value. This measures a local ranking property. DQN estimates discounted long-horizon return, so the probe is narrower than a full test of value calibration.

The controlled extension changes training duration within each trajectory. The challenger extension asks a separate question: can a common process discover useful legal actions against different frozen policies and learn when to execute them? Single-player score, next-point outcome and two-player match victory retain separate definitions throughout the report.

## 2. Implementation and experimental setup

The package separates configuration, environment, replay, network, agent, trainer, evaluator and runner. The network takes four 84 × 84 grayscale frames. Its convolution layers use 32 filters of size 8 with stride 4, 64 of size 4 with stride 2, and 64 of size 3 with stride 1, followed by 512 hidden units and six Pong action values. The six-action model has 1,687,206 parameters. The trainer repeats each selected action for up to four emulator frames and stores uint8 observations.

The agent uses clipped TD derivatives and centered RMSProp. Its gradient first and second moments use decay 0.95, the learning rate is 0.00025, and epsilon 0.01 is inside the square root. The gradient reduction follows the released implementation's sum convention. The optimizer's moment estimates do not introduce an additional velocity-momentum update. The evaluation environment has independent random state and uses raw rewards. Training clips reward to [-1, 1]. Architectural inspiration from SB3 NatureCNN and adaptations of CleanRL/SB3 wrappers and replay logic are credited in `THIRD_PARTY_NOTICES.md`; the original Torch7 implementation [2] supplies a numerical reference.

**Table 1. Reproduction configuration and counting units.**

| Setting | Project value | Interpretation |
|---|---|---|
| Training budget | 2,500,000 decisions | 10M nominal raw frames |
| Replay capacity | 200,000 stacks | About 5.6 GB for the observation array |
| Warm-up | 12,500 decisions | Epsilon already decays during collection |
| Exploration | 1.0 to 0.1 over 250,000 decisions | Fixed at 0.1 thereafter |
| Optimization | Batch 32, discount 0.99 | One update per four decisions |
| Target copying | Every 10,000 updates | Approximately 40,000 decisions |
| Evaluation | 30 games every 1M nominal training frames | Epsilon 0.05, final evaluation reported |
| Game limit | 18,000 real frames | Termination and truncation recorded separately |

### 2.1 Deviations and provenance

The reference source is CleanRL revision `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`; the repository is a separate eight-module implementation with the adapted files listed in `THIRD_PARTY_NOTICES.md`. The original laptop integration is recorded in the signed training retrospective. The December 6 work starts from project commit `ef5875a2be3d971a5f5288c4eb586ba094061dce`; the paired duration runs record their individual source revisions and compatibility check. This avoids attributing all historical results to the latest source. The delivery change inventory is in `docs/development-log-20261206.md`.

The project's frame interpretation differs from the released Torch7 driver's perceived-state counters. The driver uses warm-up 50,000, exploration duration 1M after warm-up and target copying every 10,000 perceived states. The project instead uses the clocks in the table above. Its warm-up epsilon declines to approximately 0.955, whereas the paper describes uniform-random warm-up. We retain these settings when comparing archived runs; changing them retrospectively would define a different experiment.

**Table 2. Principal deviations from the reference setting.**

| Item | Original reference | This study and experimental consequence |
|---|---|---|
| Coverage | 49 games | One game; conclusions concern Pong |
| Replay | 1M recent observations | 200k full frame stacks; altered data diversity |
| Budget | Paper and released code use different frame/state counters | Explicit decision and nominal-frame counts, with actual evaluation frames logged |
| Checkpoint choice | Main-result selection not fully specified | Final scheduled evaluation, avoiding selection by the best observed score |
| Seeds and uncertainty | Published score variability across evaluation games | Mean and sample SD across three training-seed means |
| Hardware | GPU implementation | Archived seed 1 on RTX 3080 Laptop; seeds 2/3 on RTX 4070 Ti SUPER |
| Human comparison | Published professional tester | Reused reference value of 9.3 |

The complete deviation inventory is `docs/deviations.md`, with each original value, project value and reason. Additional schedule differences are material: the project warm-up is 12.5k decisions with decaying epsilon, exploration reaches 0.1 after 250k decisions, and target copying occurs every 10k updates. These preserve the original project contract and archived trajectories, but differ from the released driver's 50k-state warm-up, subsequent 1M-state exploration decay and 10k-state target period. The convolutional architecture, action repeat, input processing, discount, minibatch, training reward clipping and raw-score evaluation were checked separately and retained.

The primary archive used PyTorch 2.4.1, Gymnasium 1.0.0 and ALE 0.10.1. The original Windows seed 1 used Python 3.12.16 and NumPy 2.5.4. The 5M extension records NumPy 2.5.5 on RTX 4070 Ti SUPER. The December 6 independent Linux verification used Python 3.12.2, PyTorch 2.4.1+cpu and NumPy 2.5.5. The full per-run records, rather than a single environment label, specify each experiment.

## 3. Primary reproduction results

**Table 3. Published and archived Pong scores.**

| Condition | Seed 1 | Seed 2 | Seed 3 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| Archived 2.5M decisions | 8.467 | -13.767 | -14.867 | -6.722 ± 13.165 |
| Paper DQN | - | - | - | 18.9 ± 1.3 across games |
| Published human | - | - | - | 9.3 |
| Published random | - | - | - | -20.7 |

The raw-score gap from the paper is 25.622 points. With human-normalized score defined as 100 × (score - random)/(human - random), our aggregate reaches 46.6%, compared with 132.0% for the published DQN, a difference of 85.4 percentage points. Each of our seed means exceeds random play and remains below the human reference. Figure 1 shows the large variation among archived learning trajectories.

![Figure 1. Archived 2.5M learning curves. Each point averages 30 evaluation games.](report-figures/main-learning.png)

The cross-seed standard deviation includes hardware and platform differences: seed 1 was trained on the laptop, while seeds 2 and 3 used another host. It is therefore descriptive variability across the archived experiments. It does not isolate random initialization. The spread also shows why reporting only the original +8.467 seed would give a substantially different impression of reproduction performance.

### 3.1 Controlled training-budget extension

The extension compares evaluations at 2.5M and 5M decisions within the same three training trajectories, all on RTX 4070 Ti SUPER with capacity 200k. Thus the baseline below is the midpoint of those trajectories, not a substitution of the laptop's original seed 1. Effective configurations and compatibility checks are archived with Issue #41.

**Table 4. Within-trajectory training-duration comparison.**

| Seed | 2.5M midpoint | 5M final | Paired gain |
|---|---:|---:|---:|
| 1 | -14.867 | 17.933 | 32.800 |
| 2 | -13.767 | 18.100 | 31.867 |
| 3 | -14.867 | 10.033 | 24.900 |
| Mean ± sample SD | -14.500 ± 0.635 | 15.356 ± 4.610 | 29.856 ± 4.317 |

All three paired gains are positive, and all three final point estimates exceed 9.3. The final mean remains 3.544 points below the published DQN. This controlled comparison supports training duration as a consequential factor under our schedule. It leaves replay capacity and scheduling differences as separate factors. Three trajectories describe a practically large gain, while providing limited information about the distribution over all possible seeds.

![Figure 2. Within-trajectory change from 2.5M to 5M decisions, with the published human reference.](report-figures/budget-pairs.png)

### 3.2 Fixed-budget replay-capacity comparison

The team's newly merged capacity archive contains six additional 2.5M-decision runs, with capacities 50k and 100k and seeds 1–3. Recalculation from the final 30-game vectors agrees with every archived mean and population standard deviation. All runs complete 621,875 updates and ten evaluation rounds. The table includes the original 200k reference; spreads are sample standard deviations across seed means or paired differences.

**Table 5. Archived capacity comparison at a fixed decision budget.**

| Capacity | Seed 1 | Seed 2 | Seed 3 | Mean ± SD | Difference from 200k ± SD |
|---|---:|---:|---:|---:|---:|
| 50k | 2.067 | -6.367 | -4.633 | -2.978 ± 4.454 | 3.744 ± 8.899 |
| 100k | -5.500 | -11.300 | -8.133 | -8.311 ± 2.904 | -1.589 ± 10.930 |
| 200k | 8.467 | -13.767 | -14.867 | -6.722 ± 13.165 | Reference |

The scores do not increase monotonically with capacity. The smaller buffers reduce recorded mean peak RSS from about 6.35 GiB at 200k to 2.32 GiB at 50k and 3.64 GiB at 100k. This is a fixed-decision-budget comparison, with an important matching qualification: the 200k seed-1 reference was trained on the original RTX 3080 Laptop, whereas all six new runs use RTX 4070 Ti SUPER. NumPy versions and checkpoint cadence also differ from some reference runs. The seed-indexed differences therefore describe these archives rather than a pure capacity effect across all three pairs. The within-trajectory duration comparison avoids this hardware mismatch. The configuration audit is preserved in `docs/evidence/course-delivery-20261206/capacity-handoff-audit.json`; the original learning curves remain in Issue #28 evidence.

### 3.3 Next-point Q-value diagnostic

The Q probe uses one independently frozen 4070 seed-1 checkpoint, 64 opening families and a fixed greedy continuation. It collects 256 unique, replay-verified forks. Thirty pairs from 28 families produce one winning and one losing action; the other 226 pairs have the same next-point outcome. The winning action has the larger Q-value in 9/30 eligible pairs. The descriptive Wilson interval is [0.167, 0.479]. A post-hoc family-cluster bootstrap gives [0.143, 0.467].

The result does not support the operational local-ranking question on this checkpoint. Eligibility conditions on a branch-outcome difference, and the horizon concerns the next point rather than complete discounted return. The diagnostic identifies concrete decision counterexamples for this policy and continuation rule. It complements, rather than replaces, the score-based reproduction result.

## 4. Reproducibility and numerical sensitivity

The original laptop seed 1 completed 2.5M decisions in 11,688.96 seconds of training and evaluation. A separately archived 5880 rerun of the original implementation completed the same nominal budget in 4,695.26 seconds and scored -6.167. Its comparison spans operating system, Python and numerical backend differences. A fixed-input probe reproduced the first 1,000 actions and 1,001 observations across the tested backends, while detecting small Q-value differences before learning began. These measurements separate reproducible early observations from later training divergence.

The new weight handoff supplies the exact three 5M target files and student 29102. Every digest matches a record that existed in Git before receipt. Strict weights-only loading, parameter shapes, finite tensors and six-value forward outputs pass. Four archived complete games, including the 21:2 example, provide an additional behavioral check.

**Table 6. Fixed-weight complete-game replay across numerical backends.**

| Replay backend on the 5880 host | Games matching archived score, frames and events |
|---|---:|
| CPU, PyTorch 2.4.1+cpu | 4/4 |
| CUDA, default numerical settings | 1/4 |
| CUDA, TF32 disabled for matmul and cuDNN | 4/4 |

On the same CUDA environment, disabling those TF32 options restores agreement for the four fixed cases. This is a focused inference diagnostic. It does not attribute the historical end-to-end training gap to a single cause. The new formal behavioral study uses the checked CPU path, one Torch thread per worker and independent process parallelism.

The team also supplied an operator-exported two-L4 Colab resume summary from source `eddf90e2cb18849e4fe682c3b3cba7009b1ecd8d`. It records a 578,343,381-byte checkpoint at decision 2,000, transfer to a fresh VM and equality of non-SPS metrics, evaluation records and final agent bytes against an uninterrupted 20k control. All eight supplied archive-file digests were independently verified. The original stdout, resume history and per-run comparison files were deleted with the VMs, so those equality flags cannot be recomputed from the preserved summary. The maintained notebook now exports the comparison artifacts for future trials. This Colab operator result is separate from the independently executed local exact-resume tests.

## 5. Two-player Pong and causal action interventions

The multi-agent environment fixes the target on the right and challenger on the left. It shares the four-frame preprocessing contract, uses target epsilon 0.05 and limits every game to 18,000 emulator frames. RAM-confirmed scoreboard changes define ordinary points. Unilateral serve penalties and timeouts have separate counters. A win requires natural completion with the larger left score.

The existing challenger uses a learned 24-64-64-6 classifier over hand-engineered geometry extracted from the grayscale frame stack. It was trained from rule-based demonstrations. It is an architectural extension, with a different inductive bias from the Nature convolutional Q-network. The archived three-student experiment won 258/300 games against frozen target seed 1. This rate describes those three students on that target, not three distinct target policies.

### 5.1 Whole-game opponent comparison

Before observing new outcomes, we fixed 100 new opening families and compared student 29102 with the rule-based ball tracker against the same target and exploration streams. Student and teacher won 88/100 and 86/100 games respectively; all 200 games naturally completed. The primary statistic is the student's minus the teacher's right-player ordinary-point share, first calculated within each family and then averaged. It is -0.0223, with family-bootstrap 95% interval [-0.0560, 0.0120]. The learned student is effective, but this comparison does not distinguish its average effect from a reliable rule-based opponent.

### 5.2 Same-state interventions

For the first 64 independent families, we locate the first outgoing ball after the first ordinary point. Each fork preserves the complete emulator state, frame stack, counters, cached observations and both policy random states. A restoration test reproduces the following observations, rewards and events exactly even after a diverging branch. Multi-Agent ALE refreshes its RAM/screen read caches on the next action; the adapter restores its own caches without inserting an extra emulator step.

We compare eight-decision windows of ordinary student behavior, holding still, constant UP or DOWN, rapid alternation, and blocked UP-then-DOWN or DOWN-then-UP. Alternating and blocked controls match requested direction counts and duration. Every branch then resumes the same student until the next ordinary point or a 600-decision horizon. All 64 families resolve in the recorded comparisons.

**Table 7. Same-state next-point reversals.**

| Intervention relative to ordinary student | Loss changed to win | Win changed to loss | Same next-point outcome |
|---|---:|---:|---:|
| Hold | 4 | 4 | 56 |
| Constant UP | 14 | 5 | 45 |
| Constant DOWN | 5 | 7 | 52 |
| Alternating, UP first | 3 | 8 | 53 |
| Alternating, DOWN first | 8 | 5 | 51 |
| Blocked, UP first | 7 | 5 | 52 |
| Blocked, DOWN first | 7 | 8 | 49 |

Changing legal left actions changes right-policy decisions before the observed ball path differs in 61-64 of the 64 families, depending on the intervention. Individual paired reversals establish a causal effect for the fixed state, random stream and intervention. However, a reliable population-level benefit of rapid alternation is not established. Against blocked controls, alternating UP-first gives 5 beneficial versus 12 harmful reversals, whereas DOWN-first gives 7 versus 3. Both family-bootstrap intervals include zero. Requested action counts also do not guarantee equal paddle endpoints when motion saturates at a boundary. The nine mechanism contrasts are exploratory; their intervals are not simultaneous confidence intervals.

![Figure 3. Paired changes in next-point outcome. Positive values favor the intervention. Error bars are exploratory family-bootstrap intervals.](report-figures/causal-effects.png)

### 5.3 The 21:2 video

The archived video begins with a 45-frame hold and plays the early game at twice emulator speed. Its first left point corresponds to emulator frame 476, including the 48-frame opening prefix. The displayed time is approximately 45/60 + (476-48)/120 = 4.32 seconds. At that exact post-point fork, all eight tested windows still lead to the left side winning the next point, although the continuation length changes. Thus the immediate post-first-point test does not isolate rapid alternation as the necessary cause of that next miss. The independent-family reversals above provide the direct intervention evidence elsewhere in the state distribution.

## 6. Search-assisted learning across frozen targets

The shared method follows Indago's surrogate-guided search principle [5], adapted from environment configurations to legal opponent action sequences. It uses 31 bounded macros and seven pixel-derived geometric features. It predicts paired improvement over the fixed student, rather than treating every difficult state as an intervention success. Cold-start fitting and validation split by opening family. The environment seed, future trajectory, RAM and target Q-values are excluded from surrogate features.

The seed-1 engineering pilot used 32 cold-start families and 16 independent confirmation families. It consumed 102,628 actual emulator frames including opening generation, prefixes and paired continuations. Random selection and surrogate sampling each produced three beneficial and one harmful pair; discrete saliency-guided hill climbing produced two beneficial and one harmful pair. The pilot validates the experimental machinery and demonstrates both effect directions. It does not establish an efficiency advantage for hill climbing.

A contextual action-value selector learns when to choose a macro or keep the base student. Each selected option runs once in a rally and receives the next ordinary-point outcome. Search-assisted arms preload real paired outcomes, while all arms use the same initialization, model, optimizer, minibatch and update schedule. Final games use live observations and past rewards, with no state rollback. Three 16k-decision engineering runs completed with 235 updates each before the formal experiment.

The formal protocol freezes three targets, three method seeds, three learning arms and 250k adaptation decisions per arm. The ordinary arm additionally continues to the assisted arm's actual training-plus-search frame cost. This gives 27 training processes and 45 fixed-checkpoint evaluations on 100 common sealed families, or 4,500 planned games. Model hashes are sealed before evaluation. Search reports both physical shared cost and the full standalone cold-start cost of each method. Crossed bootstrap analysis resamples method seeds and opening families.

<!-- formal-results:begin -->
### 6.1 Complete-match outcomes

All 4,500 planned learned-policy games naturally completed. There were zero timeouts, zero ambiguous scoring events and zero left-side serve penalties. Each cell below aggregates three method seeds on the same 100 families; brackets are 95% crossed-bootstrap intervals. All nine main-arm win-rate lower bounds exceed 50%, meeting the predefined criterion for beating each fixed target.

**Table 8. Complete-match win rates and crossed-bootstrap intervals.**

| Training / comparison | Target 1 | Target 2 | Target 3 |
|---|---:|---:|---:|
| Ordinary | 87.3% [81.3, 92.7] | 88.0% [81.0, 94.0] | 96.7% [93.3, 99.0] |
| Random-assisted | 87.7% [81.3, 93.3] | 96.0% [91.0, 99.7] | 97.0% [93.0, 100.0] |
| Indago-assisted | 90.7% [85.3, 95.3] | 88.7% [83.0, 93.7] | 97.7% [94.0, 100.0] |
| Ordinary, random-matched cost | 87.3% [77.7, 96.0] | 86.3% [79.0, 93.0] | 94.7% [89.7, 98.3] |
| Ordinary, Indago-matched cost | 89.3% [83.3, 94.3] | 87.7% [81.3, 93.3] | 96.0% [91.3, 99.0] |

The unchanged student wins 88/100 games against each target on these same families. The rule teacher wins 80/100, 94/100 and 91/100 against targets 1, 2 and 3 respectively. Thus a successful challenger already transfers across the targets before the new search or adaptation. For target 3, ordinary, random-assisted and Indago-assisted learning improve on the unchanged student's win rate by 8.7, 9.0 and 9.7 percentage points, with supplementary paired intervals [1.7, 16.0], [2.0, 16.3] and [3.0, 17.0]. This supports adaptation on that target, rather than an exclusive benefit of Indago.

![Figure 4. Complete-match win rates across fixed targets. Error bars resample method seeds and common opening families. The dashed line marks the unchanged student's 88% rate.](report-figures/cross-target-wins.png)

### 6.2 Equal-total-cost comparison

The following differences are percentage points. Ordinary controls receive the same actual frame budget as the corresponding assisted training plus full standalone search. Boundary overshoot is at most three frames.

**Table 9. Equal-total-cost win-rate contrasts in percentage points.**

| Assisted minus equal-cost ordinary | Target 1 | Target 2 | Target 3 |
|---|---:|---:|---:|
| Random-assisted | +0.3 [-10.0, 11.0] | +9.7 [3.0, 16.7] | +2.3 [-2.3, 7.0] |
| Indago-assisted | +1.3 [-6.7, 9.3] | +1.0 [-7.7, 9.7] | +1.7 [-3.0, 7.7] |

All Indago-versus-equal-cost intervals include zero. Random assistance on target 2 gives +9.7 points [3.0, 16.7]. These exploratory intervals are unadjusted across comparisons and use three method seeds. The policies beat the fixed targets, but an overall Indago efficiency advantage remains unestablished.

### 6.3 Local discovery and search concentration

Each cell below includes 192 matched confirmations (three method seeds × 64 families). Beneficial means the intervention changes a loss to a win; harmful means the reverse. These are local next-point effects, not match wins.

**Table 10. Beneficial and harmful next-point discoveries.**

| Target | Random beneficial / harmful | Sampling beneficial / harmful | HC beneficial / harmful |
|---|---:|---:|---:|
| 1 | 37 / 22 | 48 / 30 | 48 / 30 |
| 2 | 28 / 30 | 27 / 43 | 27 / 43 |
| 3 | 33 / 22 | 30 / 28 | 30 / 28 |

Sampling and HC select exactly the same macro in 574/576 paired candidate decisions, and their aggregate beneficial/harmful counts coincide. The space has only 31 legal macros, so Sampling evaluates the entire space. HC therefore has little opportunity to improve the surrogate optimum. Guided selections use only 1-5 distinct macros per run, compared with 25-28 for random selection. This concentration and the weak gain on targets 2 and 3 motivate diversity-aware or uncertainty-aware discovery in a larger action space. They do not establish that such an extension would improve performance.

At the common actual-frame cutoff within each run, beneficial discoveries total random/guided 37/48 for target 1, 28/26 for target 2, and 32/30 for target 3. Full per-run costs, query counts, Brier diagnostics, high-prediction errors and cumulative discovery curves are archived. The physical search costs 2,319,652 frames; actual training costs 29,013,570, learned-policy evaluation 47,390,644, reference-policy evaluation 6,397,233, and sealed-opening preparation 4,800. The formal study and reference evaluations together use 85,125,899 actual frames. The seed-1 pilot, causal study and legacy single-player study are separate budget lines.

![Figure 5. Cumulative beneficial discoveries against actual standalone search cost. Each thin line is a method seed; shared cold-start and fork preparation are charged before confirmation.](report-figures/search-cost-curves.png)

The option learner's recorded training scores appear in the evidence figures. They sample every tenth training episode with exploration enabled, including a budget-ended episode when present; they are descriptive training records, not a checkpoint-selection criterion.

### 6.4 Legacy single-player opening search

Using the original 2.5M laptop checkpoint with epsilon zero, a separate bounded study collects 100 unique development openings and a 200-opening holdout pool. All prefixes preserve score 0:0. Random and surrogate ranking each choose 64 cases before their outcomes are evaluated. The development set has no negative full-game score (range +2 to +21), and both selected sets contain zero negative scores. Five representative replays match exactly. The study consumes 2,053,772 frames including preparation and replays. With one-class development labels and no failed holdout cases, failure-ranking value and cross-seed failure transfer remain untested in this legacy protocol. The complete negative result is archived under Issue #25 rather than replaced by dual-player point-loss labels.

<!-- formal-results:end -->

## 7. Interpretation and research value

**Overall verdict: the reduced-scale Pong experiment partially reproduces DQN learning, while its archived primary result does not reproduce the paper's above-human performance claim.**

The reduced-scale reproduction supports learning above random play, while its aggregate falls below the published human reference. The within-trajectory extension identifies a large training-duration effect under the frozen schedule. The Q probe and adversarial games examine complementary aspects of the resulting policies: local action ranking, sensitivity to a controllable opponent and performance against a different opponent distribution.

The causal evidence gives a reproducible way to distinguish a successful opponent from a particular action sequence that changes an outcome. The sequence is the treatment, the full saved state and random stream define the matched comparison, and the next ordinary point is the outcome. A search procedure must improve over this paired baseline before its discoveries are counted as useful. Complete-match testing then establishes whether those local discoveries survive deployment without rollback.

The study's main statistical limits are three training or method seeds, a single game, a bounded behavior space and a pixel-geometry base policy developed against seed 1. The controlled duration experiment changes duration within trajectories but leaves schedule and capacity fixed. The exploratory mechanism intervals describe individual contrasts. These choices define the populations and estimands represented by the results.

## 8. Reproduction artifacts, responsibilities and contributions

Lightweight JSON records, opening manifests, scripts and checksums are versioned. Models, emulator snapshots and ROM files remain outside Git. Tests verify scoring, action repeat, evaluation isolation, exact continuation, model hashes and same-state replay. The Windows route runs the core DQN and simulated search suites; real dual-player tests use Linux/WSL because the selected Multi-Agent ALE release has no Windows wheel. A concurrent manifest-writing failure found on Windows was repaired using nonblocking lock retries that allow the owning Python thread to finish.

The experiments run in a simulated game under declared compute budgets. Runtime use remains on the host's internal disk. Code attribution distinguishes project implementation, adapted MIT-licensed components and installed runtime dependencies. Model provenance and data reuse are explicit. Saturday's course assesses DQN reproduction and adversarial policy behavior; Monday's associated Indago project assesses failure-search methodology. Shared evidence retains the same identity and is not represented as an independent replication in each course.

**Table 11. Team contributions.**

| Member | Contribution supported by project history |
|---|---|
| 陈博文 2260031814 | QNetwork, Agent/Runner integration, independent evaluation, original laptop experiment, 5880 reproduction and numerical diagnosis, current causal/search-assisted study, report and delivery preparation |
| 沈坤龙 2260031685 | Environment wrappers, trainer integration fixes, full checkpoint/resume, budget extension and archived challenger experiments |
| 黄俊皓 2260032112 | ReplayBuffer and Trainer implementation, cross-module checks and independent Windows acceptance |

AI assistance was used for implementation, test construction, data analysis, document drafting and presentation preparation. Experimental numbers are tied to executed runs and archived records. Team review covers the conclusions, references, figures and assigned contribution statements. The release candidate requires explicit agreement from all three members before publication of `v1.0`.

## References and evidence index

[1] Mnih, V. et al. Human-level control through deep reinforcement learning. Nature 518, 529-533 (2015). [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236).

[2] Google DeepMind. DQN Torch7 implementation, revision `9d9b1d1`. [Source](https://github.com/google-deepmind/dqn/tree/9d9b1d1).

[3] CleanRL reference implementation, revision `fe8d8a03c41a7ef5b523e2e354bd01c363e786bb`. [Source](https://github.com/vwxyzjn/cleanrl/tree/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb).

[4] Stable-Baselines3. NatureCNN architectural reference and upstream Atari wrapper/replay design. [Source](https://github.com/DLR-RM/stable-baselines3).

[5] Biagiola, M. and Tonella, P. Testing of Deep Reinforcement Learning Agents with Surrogate Models. ACM Transactions on Software Engineering and Methodology (2024). [Author preprint](https://arxiv.org/abs/2305.12751), [replication package](https://github.com/matteobiagiola/drl-testing-experiments).

[6] Farama Foundation. PettingZoo Atari environments and Multi-Agent ALE. Runtime versions: PettingZoo 1.28.0, Multi-Agent ALE 0.1.12, ALE-Py 0.10.1. [Source](https://github.com/Farama-Foundation/PettingZoo).

**Table 12. Evidence index.**

| Evidence | Repository location |
|---|---|
| Primary scores and curves | `docs/evidence/issue-28/`, `runs/seed*_cap200k_complete/` |
| Paired duration extension | `docs/evidence/issue-41/`, `runs/pong-budget-5m-seed*/` |
| Q ranking diagnostic | `docs/evidence/issue-44/` |
| Original laptop and 5880 provenance | `docs/seed1-training-retrospective.md`, `docs/seed1-5880-reproduction.md` |
| Archived pixel challengers | `docs/evidence/pong-imitation/formal/` |
| New causal study | `docs/evidence/issue-56/causal-study-v1/` |
| Handoff, numerical replay and search pilot | `docs/evidence/issue-57/` |
| Cross-course method | [Mondayindago Issue #17](https://github.com/benyinshisan/Mondayindago/issues/17), [DQN Issue #57](https://github.com/benyinshisan/MIAE01E1-1/issues/57) |
