# Presentation notes and rehearsal guide

Prepared by **陈博文 2260031814**, 2026-12-06.

The editable deck has 16 slides. The proposed allocation totals 20 minutes, including explanation of figures and speaker transitions. These are speaking notes, not a timed verbatim transcript. Confirm allocation and timing during the three-person rehearsal tracked in #47.

[Presentation](deliverables/MIAE01-DQN-presentation.pptx) · [Report](course-report.md)

## Proposed running order

| Slides | Speaker | Time | Focus |
|---|---|---|---|
| 1–5 | 黄俊皓 | 5:35 | Paper questions, implementation and primary results |
| 6–10 | 沈坤龙 | 6:51 | Budget extension, reproducibility and causal evidence |
| 11–16 | 陈博文 | 7:34 | Search-assisted learning, comparisons and conclusions |

## Slide-by-slide notes

### 1. DQN on Pong

黄俊皓 · 0:00–0:26

Introduce the three-person project. We reproduce a pixel-based Atari agent, examine training duration, and test legal opponents that may expose policy weaknesses. The primary reproduction and the new adversarial question use different environments and outcome definitions.

Evidence: `docs/course-report.md`.

### 2. Paper questions and project scope

黄俊皓 · 0:26–1:22

Explain agent, environment, action and reward using Pong. The agent observes four processed images and chooses one of six actions. Ordinary points give plus or minus one. RQ1 asks about the published human score; RQ2 is our narrower operational probe of next-point Q ranking. The original paper covers 49 games; this project studies Pong.

Evidence: `Nature 2015, Extended Data Table 2 and Figure 2b; docs/replication-claims.md`.

### 3. DQN learning loop

黄俊皓 · 1:22–2:52

Walk through observation, behavior, replay, and target computation. The online network acts epsilon-greedily, while randomly sampled transitions train its value estimates. The target network holds a delayed copy. Training clips rewards; evaluation reports raw game scores. The implementation separates eight modules and has 1,687,206 parameters for Pong.

Evidence: `docs/architecture.md; miae01_dqn/network.py; agent.py; trainer.py; THIRD_PARTY_NOTICES.md`.

### 4. Reduced reproduction protocol

黄俊皓 · 2:52–4:05

Distinguish agent decisions, emulator frames and gradient updates. The replay is 200,000 complete stacks. Target copies occur every 10,000 updates in this implementation, not every 10,000 decisions. This difference and the warm-up schedule remain explicit when interpreting archived experiments. The final evaluation avoids choosing the best checkpoint after seeing its score.

Evidence: `docs/deviations.md; docs/evidence/issue-28/`.

### 5. Primary result: below the human reference

黄俊皓 · 4:05–5:35

Show the full learning curves. The three final means are 8.467, minus 13.767 and minus 14.867. Their mean is minus 6.722 with sample standard deviation 13.165 across training runs. The paper reports 18.9 plus or minus 1.3 across evaluation games, which is a different variability measure. Our aggregate human-normalized score is 46.6 percent. State the operational verdict exactly.

Evidence: `docs/evidence/issue-28/learning_curve_per_seed.csv; Nature 2015 Extended Data Table 2`.

### 6. More training improves all three trajectories

沈坤龙 · 5:35–7:01

Use the paired 2.5M midpoint within each 5M trajectory. Do not substitute the original laptop seed 1, whose result differs. All runs use the same 200k capacity and the recorded schedule. The paired mean gain is 29.856 points with SD 4.317 across seeds. All final means exceed the published human reference, while the mean 15.356 remains below paper DQN 18.9.

Evidence: `docs/evidence/issue-41/training_budget_comparison.csv; runs/pong-budget-5m-seed*/`.

### 7. Q ranking: a local decision diagnostic

沈坤龙 · 7:01–8:18

Two actions branch from the same state and then follow the same greedy continuation. Of 256 unique forks, only 30 have opposite next-point outcomes. Nine rank the winning action higher. The family bootstrap interval is 14.3 to 46.7 percent. This is a concrete local counterexample to the operational ranking question, but it is not a proof that the full discounted-return estimator is globally miscalibrated.

Evidence: `docs/evidence/issue-44/; miae01_dqn/q_compare.py`.

### 8. Reproducibility depends on numerical settings

沈坤龙 · 8:18–9:31

The four handed-off files match hashes already in Git. CPU replay reproduces all four archived games. Default CUDA reproduces only one; disabling TF32 in the same CUDA environment reproduces all four. This establishes a numerical sensitivity for those fixed games, not the sole explanation of the old training divergence. Exact checkpoint continuation is a separate property; the team supplied a two-VM L4 operator summary, with deleted raw records disclosed.

Evidence: `docs/evidence/issue-57/pilot/evidence/; docs/evidence/issue-40/handoff-audit.json`.

### 9. The 21:2 game needs an intervention test

沈坤龙 · 9:31–10:52

The challenger wins the first ordinary point and the right policy appears to miss afterward. Replay maps the first point to frame 476, around 4.32 seconds in the sped-up recording. At that exact post-point fork, all eight tested actions still lead to the challenger winning the next point. The video therefore does not show that rapid switching is necessary. We move to independent families and compare actions from identical saved states.

Evidence: `docs/evidence/issue-56/causal-study-v1/video-diagnostic.json`.

### 10. Action sequences can reverse a point

沈坤龙 · 10:52–12:26

Across 64 independent families, legal left action interventions can change the right action before the observed ball path differs. Beneficial and harmful reversals both occur. Constant UP has 14 beneficial versus 5 harmful reversals. Alternating versus blocked controls are the better test of direction switching itself, and neither directional contrast excludes zero. The intervals are exploratory and requested counts need not produce identical endpoints near paddle boundaries.

Evidence: `docs/evidence/issue-56/causal-study-v1/summary.json; cases/`.

### 11. Indago-style discovery and option learning

陈博文 · 12:26–14:00

Explain the extension without claiming an exact reproduction of Indago in Pong. We replace environment configurations with 31 legal action macros and predict paired improvement relative to a fixed student. A family split trains the surrogate. Random choice, surrogate sampling and legal saliency-guided search select candidates. Real counterfactual outcomes preload an option selector, then ordinary online play teaches it when to execute macros. Deployment uses neither rollback nor future information.

Evidence: `Mondayindago/src/indago_lite/pong_behaviour.py; miae01_dqn/pong_option_learning.py; Biagiola and Tonella, TOSEM 2024`.

### 12. Cross-target complete-match results

陈博文 · 14:00–15:34

The method was fixed after the seed-1 pilot. Every target gets three independent method seeds and the same 100 sealed opening families. There are 27 training processes and 45 checkpoint evaluations. Read the three main arms here; the next slide accounts for search cost. All planned games remain in the denominator, including timeouts. These are fixed target checkpoints, not a sample over all possible DQN opponents.

Evidence: `docs/evidence/issue-57/formal/analysis/analysis.json; formal/behaviour-formal-v1/evaluation-freeze.json`.

### 13. Search cost and learning benefit

陈博文 · 15:34–16:51

For a fair total-cost comparison, ordinary learning continues to the actual number of emulator frames used by assisted training plus search. Cost includes cold-start collection, prefix replay and paired confirmation. We also keep surrogate fitting and query time separate. A local paired improvement is a useful discovery, but only complete-match improvement over this cost-matched control establishes the stronger efficiency claim.

Evidence: `docs/evidence/issue-57/formal/analysis/costs.csv; contrasts.csv; search.csv`.

### 14. Negative findings define the next experiment

陈博文 · 16:51–17:47

The original single-player failure search is a separate requirement. With the original laptop checkpoint and greedy evaluation, this bounded dataset had no negative full-game scores. A surrogate cannot demonstrate failure-ranking value on this one-class result. This is archived as a negative study, not replaced by two-player misses. The new search study likewise reports its outcome whether or not Indago wins.

Evidence: `docs/evidence/issue-25/single-player-v1/; docs/evidence/issue-57/formal/analysis/`.

### 15. Conclusions and responsibilities

陈博文 · 17:47–19:08

State the final conclusion without overclaiming. Reduced-budget reproduction does not support the human-level claim; longer training improves all three matched runs. Legal adversarial sequences change some paired point outcomes, while rapid switching has no established independent advantage. The cross-target test measures method usefulness against frozen targets. Discuss the three seeds, one game, bounded macro space and seed-1-trained base policy. Experiments stay in a simulator; provenance, licenses, shared evidence and AI use are disclosed.

Evidence: `docs/course-report.md; THIRD_PARTY_NOTICES.md; docs/course-delivery.md`.

### 16. References and team contributions

陈博文 · 19:08–20:00

Close with sources and the team division. Huang implemented replay and trainer and performed independent acceptance. Shen implemented environments, checkpoint continuation and budget/challenger experiments. Chen implemented network, agent/runner and evaluator integration, ran the original laptop and server investigations, and prepared the new causal and method study plus delivery artifacts. Speaker allocation is a proposal for rehearsal; all three must confirm the release candidate before v1.0.

Evidence: `Git history; Issue #13; docs/deliverables/MIAE01-DQN-report.pdf contributions statement; Issue #30`.

## Discussion questions and concise answers

**Does this reproduce the Nature paper?** The implementation and reduced-budget learning are reproduced. The archived primary result is −6.722 ± 13.165, below the published human score of 9.3. The matched 5M extension improves all three trajectories to 15.356 ± 4.610. This supports a training-budget effect under our recipe, rather than replication of the paper's complete 49-game result.

**Why compare 2.5M and 5M if the extension asks for equal budgets?** This experiment deliberately changes training duration and measures the corresponding effect. The archived replay-capacity experiment holds the decision budget fixed. The challenger study also includes ordinary-learning controls with the same actual frame cost as assisted training plus search.

**Which standard deviation is shown?** The primary ± value is the sample standard deviation of three seed means. Each seed mean comes from 30 evaluation games. The paper's ± value describes evaluation-game variation. Challenger intervals resample both method seeds and common opening families; they are not 4,500 independent training replications.

**Why did the original seed 1 differ across machines?** Fixed-input and fixed-game tests show numerical sensitivity. Default CUDA reproduced one of four archived games; disabling TF32 reproduced all four in the same CUDA environment. This is a controlled replay result. It does not establish the sole cause of the historical end-to-end training difference.

**Does the Q probe show that DQN is wrong?** It tests a local ranking question: which first action wins the next ordinary point under fixed continuation? Discounted multi-point return is a different target. The result identifies a concrete diagnostic mismatch on one checkpoint.

**Did rapid paddle switching cause the 21:2 result?** The video alone cannot establish that. At its tested first-point fork, all eight interventions still win the next point. Across independent states, some legal sequences reverse a loss to a win and others do the reverse. Alternating-versus-blocked intervals include zero, so an average independent benefit of switching is unresolved.

**What makes the causal comparison valid?** Both branches start from the same complete emulator state, observation stack and policy random stream. The changed legal action sequence is the intervention. The outcome is the next ordinary point. An independent replay reconstructed all eight branches and their complete traces for one archived family.

**Why is a high win rate not enough to prove the method is useful?** The unchanged student already wins 88/100 games against each target. Ordinary learning also performs strongly. Indago-assisted wins are 90.7%, 88.7% and 97.7%, but all differences from equal-cost ordinary controls have intervals containing zero. The efficiency claim needs that stronger comparison.

**What was learned beyond a fixed action sequence?** A contextual selector chooses the base student or one of 31 macros from live pixel geometry. It is initialized with confirmed search outcomes and trained online. Rollback is used for collecting paired search evidence, not during final complete games.

**Is this the original Indago algorithm?** It is a documented adaptation of surrogate-guided discovery from environment configurations to legal opponent actions. Discrete neighborhoods, paired-improvement labels and option learning are additions. The Monday repository separately documents the original Parking reproduction.

**Why did Sampling and HC behave almost identically?** The entire candidate space contains only 31 macros. Sampling evaluates all 31; HC explores legal neighbors and retains its best candidate. Their selected macros coincide in 574 of 576 decisions. A larger space and explicit diversity or uncertainty mechanisms would make a stronger follow-up comparison.

**How are scoring artifacts handled?** Ordinary points, serve penalties, timeouts and ambiguous events are recorded separately. Final victory uses ordinary match score. All 4,500 planned learned-policy games finished naturally; there were no left serve penalties or ambiguous events. Right serve penalties remain separately visible in the records.

**What happened to the single-player failure search?** The original laptop checkpoint had no negative full-game scores in 100 development games or either 64-case held-out set. Five replays matched exactly. Without both labels, surrogate failure ranking and cross-seed failure transfer cannot be concluded from that dataset.

**How much did the formal study cost?** Search, learned-policy training, learned-policy evaluation, opening preparation and reference evaluation total 85,125,899 actual emulator frames. The causal and legacy single-player studies have separate budgets. CPU workers use one numerical thread each; GPU backend diagnostics are a separate experiment.

**What does the Colab handoff establish?** Its eight manifest entries match their hashes and the operator export reports successful resume/control comparisons on two L4 sessions. The original VM stdout, resume.json and per-run comparisons were deleted. The preserved summary is therefore an operator record; the notebook now exports those detailed records for future runs.

## Rehearsal and classroom record (#47)

- [ ] Three speakers confirm the allocation and pronounce the key terms consistently.
- [ ] Complete one timed English run; record total duration and each transition.
- [ ] Have another member check every displayed number against its linked evidence.
- [ ] Practice the questions above without replacing uncertainty with an unsupported claim.
- [ ] Open the final PPTX on the classroom computer; check fonts, charts, aspect ratio and presenter notes.
- [ ] Confirm the projector, clicker and audio/video setup if the archived video is used.
- [ ] Keep a locally readable copy of the report and evidence index for questions.

Record the rehearsal date, attendees, timing and corrections in #47. The prepared notes do not substitute for the rehearsal itself.
