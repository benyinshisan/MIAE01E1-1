# Course delivery and release review

Prepared by **陈博文 2260031814**. Updated 2026-12-06.

The primary result is the archived three-seed 2.5M-decision comparison. The
within-run 2.5M-to-5M comparison is the completed single-factor extension. The
Pong challenger work tests a distinct multi-agent research question and has
separate protocols, target fingerprints and outcome definitions.

| Deliverable | Evidence / next action |
|---|---|
| Eight modules and core integration | Main branch; independent acceptance in #13 and #39 |
| Three-seed results and budget extension | `docs/evidence/issue-28`, `docs/evidence/issue-41` |
| Q-value diagnostic | `docs/evidence/issue-44`; 30 eligible pairs from 28 opening families |
| Checkpoint continuation | Local CPU/GPU exact-resume evidence in `checkpoint-resume.md`; two-L4 operator export and independently verified handoff in `docs/evidence/issue-40/`; deleted VM records documented |
| Fresh environment | December 6 independent Linux CPU verification, 5k smoke, archived-result audit; Windows core route excludes unavailable Multi-Agent ALE wheel |
| Weight handoff | Four SHA-256-matched weights: 5M targets 1/2/3 and student 29102; `docs/evidence/issue-57/weight-handoff.json` |
| Challenger research | #56: 200 complete games and 64 paired-state families; #57 and [Mondayindago #17](https://github.com/benyinshisan/Mondayindago/issues/17): 4,500 learned-policy games and 600 reference games. [Results](evidence/issue-57/formal/results.md) |
| English report | [13-page PDF](deliverables/MIAE01-DQN-report.pdf) and [source](course-report.md) prepared for #45; #48 tracks independent review and Moodle submission |
| English presentation | [16-slide editable deck](deliverables/MIAE01-DQN-presentation.pptx), [speaker notes and Q&A](presentation-notes.md) prepared for #46; #47 tracks three-person rehearsal and classroom equipment check |
| Animated 37-slide presentation | [English](deliverables/MIAE01-Final-Presentation-LivingPong-37step-EN.pptx) and [Chinese](deliverables/MIAE01-Final-Presentation-LivingPong-37step-ZH.pptx) decks, 30 embedded autoplay videos and 7 static slides each; [page outline](../report-video/planning/outline.md), [spoken script](../report-video/planning/easy-spoken-speech.md), [handoff summary](../report-video/planning/handoff-summary.md) |

## Release decision

`v1.0` requires explicit approval from all three members for the same release
candidate commit. Record each person's identity, date and candidate SHA in
Issue #30 before tagging or publishing. Preparing a PR, completing tests or
closing an implementation Issue does not supply any member's release approval.

| Member | Student ID | Candidate SHA and explicit approval |
|---|---|---|
| 陈博文 | 2260031814 | Pending |
| 沈坤龙 | 2260031685 | Pending |
| 黄俊皓 | 2260032112 | Pending |

The report and presentation currently omit the group number, as requested on December 6. Team review,
the actual presentation and confirmed Moodle upload are tracked separately
from artifact preparation. Monday's final report remains deferred until its
format and submission requirements are confirmed.
