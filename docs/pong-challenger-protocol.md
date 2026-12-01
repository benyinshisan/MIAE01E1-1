# Indago-guided Pong challenger

Experiment design for MIAE01E1-1. The goal is to train a challenger that
wins full games against a frozen 5-million-decision DQN on unseen openings,
and to measure whether failure-guided training improves on uniform training.
The [Mondayindago tracking issue](https://github.com/benyinshisan/Mondayindago/issues/14)
references the same protocol and result artifacts.

The [formal results and evidence](evidence/pong-challenger/summary.md) include
the training and evaluation records, search trials and the upstream Indago
integration scope.

The follow-up study trained a pixel challenger with behavior cloning and then
used it to label new first-point failures. Its protocols, games, trial records
and replay commands are in the [pixel imitation archive](evidence/pong-imitation/README.md).

## 1. Target and environment

- Target: seed 1, 200k replay, 5M decisions, checkpoint SHA-256
  `924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2`.
  Its published-in-project single-player mean of +17.933 identifies the artifact.
  The dual-player experiment has its own opponents and scoring protocol.
  [Target verification](../runs/pong-budget-5m-seed1/verification.json)
- Use PettingZoo `pong_v3.parallel_env(num_players=2, obs_type="rgb_image")`
  in an isolated environment. The WSL probe used Python 3.12, Gymnasium 1.0.0,
  PettingZoo 1.28.0, `multi-agent-ale-py` 0.1.12, and pygame-ce 2.5.7. Point
  `auto_rom_install_path` at the `roms` directory bundled with `ale-py==0.10.1`.
  The tested `pong.bin` SHA-256 was
  `41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3`.
- Install the extra packages only in the challenger environment:
  `python -m pip install 'pettingzoo[atari]==1.28.0' multi-agent-ale-py==0.1.12 pygame-ce==2.5.7`.
  Discover the ROM with `importlib.resources.files("ale_py").joinpath("roms")`.
  Verify the ROM hash before creating the simulator.
- WSL probe: raw RGB `(210, 160, 3)` for each player, minimal action mapping
  `[0, 1, 3, 4, 11, 12]` in ALE action codes for both this environment and the
  original single-player environment, `first_0` moves the right paddle,
  and `second_0` moves the left. Action indices 2 and 3 move either paddle up
  and down respectively. Seed 12345 and a fixed joint prefix reproduced all
  observations, rewards and end flags over 112 parallel steps. Changing either
  port affected its own paddle. A separate provisional CPU adapter loaded the
  frozen weights and produced 120 decisions with finite, six-action Q values,
  selecting all six indices against a random opponent. The environment
  returned three paired (+1, −1) reward events. This checks the inference
  path. The experiment still needs a complete-game and scoreboard validation.
- Keep the target on the right. Repeat the joint action four emulator steps
  at most, max-pool the last two actual RGB frames, area-resize to 84 × 84,
  then convert RGB to grayscale and stack four frames. Preserve chronological
  reset and frame-stack semantics, including repeating the initial processed
  frame four times. Record the actual dual-player opening steps and account for
  differences from single-player seeded NOOPs, FIRE and action 2. Verify one
  parallel step advances one emulator frame. Compare network outputs from the new
  preprocessing and the existing one given identical raw input. Verify all six
  actions, including FIRE combinations, and never infer which side scores from
  the agent ID alone. Freeze target weights, a fixed epsilon policy (proposed
  0.05) and per-episode RNG; verify the entire target action stream on replay.
  Use the same game rules and cap in every arm. [PettingZoo Pong](https://pettingzoo.farama.org/environments/atari/pong/)
- Verify natural point events and serve-timer penalties separately using
  emulator transitions and the on-screen scoreboard. A two-player serve
  timeout can penalize one player without rewarding the other. Establish which
  transitions are recoverable at the first phase. For the primary search label
  count a target loss of a normal point. Record timeout, ambiguity and no-point
  outcomes separately and leave them in the selection denominator. Calibrate
  target against a frozen random policy and a ball-tracking interception
  heuristic. Proceed only after both can serve and real points are distinguishable
  from timer penalties. Inspect target vs opponent rallies before scaling.
- Independent provisional CPU check on seeds 61100–61102: the target won
  against a random opponent 21:2, 21:2 and 21:4. A deterministic ball-following
  heuristic beat the target 21:7, 21:16 and 21:10. All six games ended naturally
  and recorded only ordinary point events. Exclude these seeds from study
  data. The heuristic supplies a baseline for testing and target-failure
  collection. The learned challengers are evaluated independently.

## 2. Failure search

Use [Indago](https://arxiv.org/html/2305.12751v2) as the method reference.
Reuse the replay, deduplication and artifact conventions from [MIAE01 #44](https://github.com/benyinshisan/MIAE01E1-1/issues/44).
Those outcomes were measured against different weights in single-player Pong.
Collect new labels against the frozen 5M target in the dual-player environment.

1. Generate legal 0:0 prefixes under one declared opening generator. A case
   records the environment seed, both sides' exact action prefix, the fork
   decision, four-frame stack digest, target and protocol hashes, and continuation
   RNG seed. Log the first natural point outcome, serve-only failures,
   truncation, replay checks and cost. Hash canonical replay-relevant state
   where available as well as the observation. Preserve parent opening identity
   for every mutation. Deduplicate candidate IDs and audit identical observations
   across splits. If effective opening diversity collapses, change the generator
   in the pilot and freeze a new version before collecting study data.
2. Divide opening families into disjoint blocks before generating variants.
   Use development families to collect labels and mine challenge starts. Use
   separate families for search comparison and use fresh normal openings for
   final matches. Keep test outcomes out of predictor tuning, scenario mining,
   challenger training and checkpoint selection. The [#44](https://github.com/benyinshisan/MIAE01E1-1/issues/44)
   pilot, preflight and evaluation seeds are pre-inspected.
3. Fit a compact MLP to pre-fork features such as ball position and velocity,
   paddle positions and serve state. Train and tune on development families only.
   Environment seed is a replay key. A fixed opponent continues after the fork;
   freeze its policy and RNG so changes in labels can be traced to cases.
4. First compare surrogate top-K ranking with uniform K on a shared, deduplicated
   candidate pool. Then add failure-seeded local mutation within the predefined
   legal prefix space and declare this as the Indago-style search variant.
   Match proposal caps, emulator rollout caps and the number of real continuation
   trials K. Include proposal generation and prefix replay in time/step
   accounting. Track distinct verified failures per arm and cumulative discovery
   against trials and wall time. Log surrogate fitting and calibration separately.
   Use an additional equal-wall-time random baseline if making a total-runtime
   efficiency claim. Report paired comparisons by opening block, including
   shared selections and invalid or fruitless trials. Treat replay mismatch as
   an integrity error to investigate before counting a block.

## 3. Challenger training and evaluation

The [integration pilot settings](../configs/pong-challenger-pilot.json) reserve
separate seed ranges for calibration, development, search, the pilot evaluation
and the formal evaluation. The raw dual-player reset produced the same first
RGB frame for all 64 calibration seeds. A deterministic 12-decision joint
prefix after the first serve produced 64 distinct 0:0 observations in the same
probe. Use state hashes to verify opening diversity before evaluating outcomes.

The two challengers use the same DQN implementation, initialization within each
training seed, target policy, replay capacity, reward, training decisions and
checkpoint schedule. Only the reset sampler differs. The uniform control draws
from the same eligible development pool. The guided sampler draws half from
confirmed development failures and half uniformly from the eligible pool.
The simulator stages each joint prefix with no learning or reward carried into
the episode. The challenger learns from its own pixels and rewarded play after
takeover. Record staging cost and failures. Use separate RNG streams for target,
challenger, development sampling and evaluation. Freeze operational choices
before running the held-out evaluation.

| Stage | Planning budget to confirm from the pilot |
|---|---|
| Environment | Fixed replay traces plus a small target vs random and target vs heuristic check on CPU |
| Search | Development labels from 256 unique cases to start; 8 disjoint test opening blocks, 128 proposals and 24 real trials per arm per block |
| Training pilot | One paired seed, 50k decisions per arm on the local RTX 4070 Ti SUPER, subject to observed learning and budget |
| Formal training | Three paired training seeds, initial proposal 250k decisions per arm and 50k replay capacity. Set the final values before launch based on the pilot, hardware and RAM |
| Final evaluation | 100 normal held-out opening configurations per resulting checkpoint, same list for both arms and each training seed; difficult-start evaluation as a secondary result |

Use a fixed final training step for model selection. Define a full-game win
as challenger scoreboard total above target at game completion. In the primary
win rate include every scheduled game, with a timeout or tie counted as a
non-win. Report serve penalties, timeouts, scores and signed point margins
separately. Run a serve-failure sensitivity check so a win driven by timer
penalties is visible. Sum neither raw reward stream to infer both players'
score. Use opening-family uncertainty within seed, and report across-seed
paired effects and all three individual results. Keep one-seed evidence
explicitly exploratory. Use separate criteria for the two questions:

- Target beaten in this matchup: normal-opening win rate above 50% with an
  interval and raw results. Reserve a confirmatory claim for lift above 50%
  that survives the declared uncertainty analysis and timer check.
- Guided training helps: positive guided-minus-uniform paired win-rate
  difference with uncertainty supporting a positive effect at matched budget.

## 4. Implementation sequence and ownership

Work from MIAE01 local integration `e63c69a`; give each implementer a separate
worktree. Run the environment and point/serve tests first. The replay/data
worker can write its schema and fixtures independently. Merge those pieces
before collecting labels. Next run the search benchmark and one paired
challenger pilot. Start formal GPU training only after inspecting those
outputs. Review with one integration owner, run tests there, and commit
locally before any repository publication.

1. Environment worker owns the dual-player adapter and environment tests.
2. Data and search worker owns replay manifests, surrogate and equal-budget search.
3. Training worker owns learner orchestration, fixed target and paired evaluator.
4. Integration owner freezes the protocol, schedules compute, verifies the
   artifact chain and updates both reports from the same data. Use hc for named
   persistent runs. Colab is an alternative after its hosted GPU and Drive
   recovery acceptance in [MIAE01 #42](https://github.com/benyinshisan/MIAE01E1-1/issues/42).

Deliver a verified replay command, frozen manifests, raw trial records, search
yield/diversity and cost plots, and held-out wins by seed. Reference the shared
commit and weight hashes in each project. Keep weights outside Git.

## 5. Reproducing the benchmark

Run the tools from the repository root with the challenger environment active
and the checkout on `PYTHONPATH`. Use a fresh output directory for each
protocol. `tools/run_pong_search_blocks.py --smoke` uses separate calibration
families. Omit `--smoke` to collect 256 development families and eight
confirmation blocks of 128 scenarios, with 24 scheduled continuation trials
per arm per block. Supply `--target` and `--out`. The runner saves each
completed collection and confirmation block atomically. A new invocation with
the same arguments and commit reuses completed blocks.

The primary search metric is distinct observation hashes with a verified next
point loss divided by scheduled trials. The comparison matches the number of
trials and the per-trial frame cap, including the mutation arm's initial
screening. Report the realized frame totals because point timing changes the
cost of each trial. A separate experiment is needed to measure yield at the
same realized frame count or end-to-end compute cost.

After choosing the training budget, use `tools/prepare_pong_challenger_holdout.py`
with `--scenarios`, `--search-results`, `--target` and `--out`. It saves 100 outcome-blind normal
openings and 24 difficult openings from a disjoint set of families. Its
`training-manifest.json` carries the difficult openings for later diagnostics.
Training samples the development split exclusively. Pass `normal-holdout.json`
to `python -m miae01_dqn.pong_challenger evaluate --normal-holdout` and use
`--verify-holdout` to verify difficult opening replays. Finally,
`tools/summarize_pong_challenger.py` checks the saved models, matched budgets,
paired openings and trial outcomes before computing the reported statistics.
