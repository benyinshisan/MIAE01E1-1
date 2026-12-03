# Pong pixel imitation pilot

The frozen 5M DQN stays on the right and the learned challenger plays on the
left. A 500k learner reached 9.85 points a game with a left serve intervention
and won 0 of 20. The exact RGB tracker used to label search failures won 13 of
the same 20 inspected games. The first experiment tests whether a student can
learn serves and rallies from the tracker while acting only on pixels. Use
the stored 500k model and the tracker as fixed references. [Prior evidence](evidence/pong-challenger/summary.md)

The successor pixel-geometry student passed formal evaluation with 258 wins
in 300 games. The experiment archive records the design changes, exact replay
inputs, per-game evidence, and procedures to reproduce the result. [Completed results and reproduction](evidence/pong-imitation/README.md)

## Data and readout

Freeze the target weights, ROM, native scoreboard, game cap, per-game target
randomness, case manifests, and all stages in
[the pilot configuration](../configs/pong-imitation-pilot.json). For each
demonstration, take the processed four-frame stack, exact teacher action,
serve phase and game identity immediately before the same joint decision.
Check the action mapping, trajectory replays, class or phase coverage, and
identical observations with conflicting labels before fitting. A serve phase
probe on unseen stacks from separate validation families measures rally and
waiting recall. Report left and right waiting recall separately. The teacher
can use FIRE on either side, so the admission gate uses combined waiting
recall. Use RAM phase for analysis and balancing the demonstration set.

Collect teacher and validation data from their declared ranges. Development
diagnostic games may be inspected. Use the pilot games once with a fixed
unassisted student after development diagnosis. Keep all formal opening
outcomes sealed during pilot decisions. All openings start at 0:0 and replay
on the real simulator. Deduplicate start hashes against previous studies and
between the new splits. A win requires a complete game and a higher left
score. Report draws and timeouts in the denominator and record serve penalties
alongside normal points. An optional assisted replay is evidence for failure
analysis only.

Train the initial student from scratch as a six-action classifier. Inspect
this result before considering the single permitted round of trajectory
aggregation, which labels states visited by the student with the teacher's
action. Stop to diagnose a failed representation or label check. Use the
prospective gates recorded in the pilot configuration to decide on correction
and ending the pilot. Report the experimental scope of any successful pilot.

## Search follow-up

Once there is a stable student, freeze it as the left continuation policy and
relabel a fresh development pool. The previous tracker-conditioned pools did
not transfer to the 250k or 500k learners. Compare random and surrogate-selected
cases under the same real frame budget including prefix replay. Equalize the
two confirmed pool sizes and the mixture proportion before a three-arm
training comparison. Freeze a separate evaluation set and paired update budget.
The current search code is local and inspired by Indago. Running the paper
tool requires an upstream Pong configuration, legal mutations and replay
labels. The adaptation is outside the imitation pilot.
