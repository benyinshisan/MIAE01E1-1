# Clip 04 — Narration Script (`CausalChallengerStudy` · Global Pages 25–29)

> **Target**: ~1 min 40 sec at ~100 wpm · **B1–B2 English** · **≤ 180 words** (spoken slides only; Q&A excluded).
> **Evidence Anchor**: `docs/evidence/issue-56/causal-study-v1/summary.json`, `video-diagnostic.json`, `miae01_dqn/pong_intervention.py` (lines 83–141).

---

### Slide 1 · Page 25/38 — Two-Player Protocol & Separated Event Accounting
Next, we ask a simple question: can legal opponent moves change a frozen policy's actions? Our left student uses six legal actions. We log ordinary points, serve penalties, and timeouts in separate columns.

### Slide 2 · Page 26/38 — Case Check (`formal-70304`, `21–2`, Frame 476)
A single 21-to-2 clip looks dramatic, yet all twenty-three points were ordinary with zero serve penalties. At frame 476, all eight tested interventions still end in a left point. One clip cannot prove causation.

### Slide 3 · Page 27/38 — Controlled Same-State Fork (`64` Families)
Instead, we snapshot the exact emulator state, four-frame stack, and both random generators across sixty-four openings. In sixty-one to sixty-four families, the frozen DQN changes its action before the ball path even differs.

### Slide 4 · Page 28/38 — Single-Point Outcome Reversals (`Constant UP`)
Does this shift flip the next ordinary point? Under constant UP, fourteen families flip from loss to win, five flip back, and forty-five stay unchanged, giving a paired effect of plus 0.141.

### Slide 5 · Page 29/38 — Matched Window Test & Handoff to Extension
Comparing alternating against blocked windows, both ninety-five percent intervals cross zero. Still, legal moves clearly alter a frozen policy through observations. Next: can we discover useful moves under a fixed budget?

---

## Q&A Short Answers (Backup Only — Not Spoken in Main Talk)

- **Q1: Did you modify the DQN weights or leak emulator RAM?**
  No. The right-side 5M seed-1 DQN (`ε = 0.05`) stays completely frozen, and the left-side student MLP (`24→64→64→6`) reads only pixel geometry and sends standard 6-action Pong inputs.
- **Q2: How strong is the legal student against the frozen DQN over full matches?**
  Across 100 matched opening families (`90000–90099`, 0 timeouts, 2,180,769 total real frames), the student wins 88/100 matches vs. 86/100 for its rule-based teacher; the paired right-point-share difference is `-0.022` (95% family bootstrap CI `[-0.056, +0.012]`), which we keep separate from the match-win count.
- **Q3: Why do alternating vs. blocked windows both cross zero?**
  With matched 8-step length and directional counts, `alternating_vs_blocked_up` (`-0.109`, CI `[-0.234, +0.016]`) and `alternating_vs_blocked_down` (`+0.063`, CI `[-0.031, +0.156]`) both include zero, and paddle boundary saturation can still cause endpoints to differ. All 9 exploratory intervals are unadjusted for multiple comparisons.
