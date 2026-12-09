# Clip 05 — Narration Script (`IndagoOptionSearch` · Global Pages 30–34)

> **Target**: ~2 min 00 sec at ~100 wpm · **B1–B2 English** · **≤ 205 words** (spoken slides only; Q&A excluded).
> **Evidence Anchor**: `docs/evidence/issue-25/single-player-v1/summary.json`, `docs/evidence/issue-57/formal/analysis/search.csv`, `docs/evidence/issue-57/formal/results.md`, `miae01_dqn/pong_option_learning.py`.

---

### Slide 1 · Page 30/38 — Legacy Single-Player (`Issue #25`) to Two-Player Pong
Now we test whether we can discover useful legal moves under a fixed budget. In our legacy single-player study, one hundred development openings and sixty-four holdout tests each had zero negative scores, so we archive that intact and adapt Indago to two-player Pong.

### Slide 2 · Page 31/38 — Visual-First Surrogate Intuition
Running the real Atari emulator on all thirty-one candidate macros every time is expensive. Instead, we first train a fast proxy to score all thirty-one candidates, then spend real frames only on the top pick. That fast proxy is a surrogate.

### Slide 3 · Page 32/38 — Leak-Free Inputs, Family Split & 31 Legal Macros
To prevent leakage, our surrogate uses only seven real-time pixel geometry features—no RAM, seeds, future states, or target Q-values. We split sixty-four cold-start openings strictly by opening family and search over thirty-one bounded legal action macros.

### Slide 4 · Page 33/38 — Surrogate Ranking & Offline Rollback Confirmation
During offline search, the surrogate predicts paired improvement over our frozen student, and we confirm the top choice with a same-state emulator rollback. Across one hundred ninety-two confirmations per target, sampling and hill climbing agree almost everywhere.

### Slide 5 · Page 34/38 — Real-Time Option Selector & Zero-Rollback Deployment
Finally, those confirmed pairs warm-start a small option selector—seven to sixty-four to sixty-four to thirty-two—trained for two hundred fifty thousand online decisions. At match time, it runs in pure real time with zero rollbacks and zero future information.

---

## Q&A Short Answers (Backup Only — Not Spoken in Main Talk)

- **Q1: Is this a direct replication of the Indago Parking benchmark?**
  No. This is a Pong adaptation of Indago's surrogate-guided search idea. The original Indago Parking replication is tracked separately in Monday's course project; both courses share the same versioned Pong evidence, and the experiments are counted once.
- **Q2: Why did the legacy single-player study (`Issue #25`) not test failure ranking?**
  All 100 development openings scored between `+2` and `+21` (0 negative scores), and both pre-selected 64-case holdout sets from the 200-opening pool also had 0 negative scores (`2,053,772` real frames). A surrogate was fitted, but with one-class labels and zero holdout failures, failure-ranking value could not be verified.
- **Q3: Why do Sampling and Hill Climbing agree so often (`574/576` decisions)?**
  Because the legal macro space has only 31 candidates, Sampling evaluates the entire space, leaving Hill Climbing almost no room to improve on the surrogate optimum. Guided runs select only `1–5` distinct macros per run versus `25–28` for random selection.
- **Q4: Does the deployed Option Selector ever use emulator rollbacks or future frames?**
  Never. Rollbacks are strictly restricted to offline paired evidence collection during search. During the 4,500 complete-match evaluations, `OptionValues (7→64→64→32)` reads only `visible_geometry(obs)` and its own past reward stream in real time.
