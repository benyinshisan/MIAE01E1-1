# MIAE01-DQN Presentation Animations — `scenes.md`

> Authored following [`adithya-s-k/manim_skill`](https://github.com/adithya-s-k/manim_skill) (`manim-composer` + `manimce-best-practices`).

## Overview
- **Topic**: Reinforcement Learning Fundamentals through Atari Pong (Clip 01 of 8)
- **Hook**: A real Pong rally plays out — *"How does a machine learn to play from scratch, with zero rules given?"*
- **Target Audience**: Freshman CS undergraduates (no prior RL background required); English presentation & Q&A
- **Estimated Length**: ~35 seconds (modular MP4 embedded into Slide 2 of the 20-minute team presentation)
- **Key Insight**: Every RL problem reduces to one continuous feedback loop `(s_t → a_t → r_t, s_{t+1})`, and Atari's true challenge is that `s_t` is not clean coordinates — it is an `84 × 84` matrix of raw pixels.

## Narrative Arc
**Pattern 2 (Build Up → Payoff) + Pattern 5 (Specific → General)**: Start with a concrete, physically accurate Pong rally (Curiosity) → zoom into the right paddle and peel each RL building block directly off the live court via `TransformFromCopy` (Clarity via visual continuity) → watch one real rally cycle generate `+1` and grow `G = r_1 + r_2 + r_3 + …` term by term (Aha moment) → peel back the illusion of clean objects by magnifying a court patch into raw pixel numbers, setting up Clip 02 (DQN).

---

## Clip 01: `RLBasicsPong` (`report-video/scenes/s01_rl_basics.py`) — Manim-Skill Refactored 8-Slide Edition
**Global Pages**: Pages 3–10 (8 click-to-advance `manim-slides` stops)
**Purpose**: Build rock-solid intuition for `Agent`, `Environment`, `State s_t` (processed screen), `Action a_t`, `Reward r_t`, cumulative return `G`, discount factor `γ = 0.99` (via live `ValueTracker` linked dual panels), and the `84 × 84` processed pixel grid bridging to DQN.

### Slide 1 (Page 3): `FULL_CENTER` + Question Frame — Sparse Opening Stage Build
- Centered header (`What is Reinforcement Learning?`) + subtitle directly under underline (`Setting: Single-player Atari Pong · Processed Pixels → Actions`), crisp `PongCourt`, and yellow Question Frame in the bottom Caption Zone.

### Slide 2 (Page 4, `loop=True`): Seamless Looping Pong Rally
- Closed-loop specular-reflection Pong rally with dissipating golden `TracedPath` and clean contact `Flash`es ending at the exact starting state.

### Slide 3 (Page 5): `MovingCameraScene` Zoom + Opacity Layering — Meet the Agent
- Smooth zoom onto the right half-court while dimming the left paddle, left score, and center net (`opacity=0.22`); attached `Agent` callout strictly inside the right half-court + direct `UP`/`DOWN` action arrows on the paddle.

### Slide 4 (Page 6): `DUAL_PANEL` Continuous Morphing (`Agent` & `Environment`)
- Restores dimmed court elements and camera; anchors `PongCourt` inside a structured 2-column `arrange_in_grid` layout while morphing paddle highlight → `Agent` card and court border → `Environment` card.

### Slide 5 (Page 7): Split-Channel Semantic Feedback Loop
- Three dedicated semantic channels: outer `TEAL_C` arc for `State s_t` (`Processed screen`), right `BLUE_C` arc for `Action a_t` (`UP · STAY · DOWN`), and dedicated inner `YELLOW` arrow for `Reward r_t` (`+1 / 0 / −1`).

### Slide 6 (Page 8): Live Pipeline Data Flow + Concrete Values → Cumulative Return `G`
- Live scoring rally (`0 → 1`) with `ShowPassingFlash` energy pulses and live `a_t = UP / DOWN` pills; floating `+1` morphs into `G = r₁ + r₂ + r₃ + …` with concrete example values (`+1`, `0`, `+1`) aligned beneath each term.

### Slide 7 (Page 9): Linked Dual Panel + `ValueTracker(γ)` + Interactive Slider
- Keeps `G` anchored at bottom while building a shared-`ValueTracker` dual panel: Left shows interactive `per-step multiplier` slider + live `w(k) = γ^k` curve on `Axes`; Right shows 4 linked bars at exact Codex M6 delays (`0, +1, +50, +200 decisions`, `fill_opacity=0.76`). Sweeps `1.00 → 0.99` smoothly (`1.00 / 0.99 / 0.61 / 0.13`) BEFORE naming `Discount factor γ = 0.99` and morphing `G` into `G = r₁ + γ r₂ + γ² r₃ + …`.

### Slide 8 (Page 10): Persistent Context + `7×7` Heatmap Crop of `84×84` Frame → Bridge to DQN
- Persistent `PongCourt` (`What we see: ball & paddles`) projected via dashed rays into a `7×7` uint8 heatmap grid (`What the Agent sees: 7 × 7 zoomed crop`) with `0–255` intensity legend bar and right `Brace` clarifying `Full frame: 84 × 84 grayscale`, ending on centered `→ DQN` bridge with `Circumscribe`.

---

## Transitions & Flow
- **Recurring Visual Motifs**: Same `PongCourt`, same `BLUE_C` (Agent), `TEAL_C` (State/Pixels), `YELLOW` (Reward/Aha), `PURPLE_C` (Environment) across all 8 clips.
- **Handoff to Clip 02**: Clip 01 ends on the single-frame `84 × 84 raw pixels` matrix; Clip 02 opens by stacking **4 consecutive pixel frames** (`4 × 84 × 84`) so the viewer sees motion!

## Color Palette (Classic 3b1b)
- **Background**: `#1C1C1C` (classic 3b1b dark charcoal); `#111111` inner Pong screen
- **Primary (`Agent` / `Action`)**: `BLUE_C` (`#58C4DD`) + `BLUE_E` translucent fill (`0.26`)
- **State / Pixels**: `TEAL_C` (`#5CD0B3`) + `TEAL_E` translucent fill (`0.24`)
- **Environment**: `PURPLE_C` (`#9A72AC`) + `PURPLE_E` translucent fill (`0.26`)
- **Reward / Emphasis**: `YELLOW` (`#FFFF00`)
- **Positive / Negative**: `GREEN_C` (`#83C167`) / `RED_C` (`#FC6255`)

## Mathematical Content
- State, action, reward symbols: $s_t, a_t, r_t$
- Discounted return objective: $G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$ ($\gamma = 0.99$, revealed progressively from $r_1 + r_2 + r_3 + \dots$)
- Input tensor preview: $84 \times 84$ raw pixel intensities

## Implementation Order
1. **Clip 01** (`s01_rl_basics.py` — `RLBasicsPong`) ← Current milestone
2. **Clip 02** (`s02_dqn_mechanism.py`) — 4-Frame Stack, Nature CNN, Experience Replay, Target Network
3. **Clip 03–08** — Remaining clips per [`outline.md`](outline.md)


---

## Clip 02: `DQNMechanism` (`report-video/scenes/s02_dqn_mechanism.py`)
**Duration**: ~55 seconds across 6 click-to-advance `manim-slides` stops
**Purpose**: Explain Nature DQN (2015) to freshman CS undergraduates — why 4 frames are stacked, how the CNN maps raw pixels to 6 Q-values, and the two crucial engineering decisions (Experience Replay + Frozen Target Network) that make training stable.

### Layout Discipline
- **No hardcoded wide-span coordinates**; all multi-object compositions use `VGroup.arrange_in_grid(...)`, `VGroup.arrange(...)`, `.next_to(...)`, `.to_edge(...)`, and `.move_to(ORIGIN)`.

### Slide 1: Mystery Hook — One Frozen Frame Is Ambiguous (~6s, `loop=True` pulse)
- **Visual Elements**: Single centered Pong frame with stationary ball and pulsing `?` arrows pointing Left/Right/Up/Down (`LaggedStart`).
- **Content**: Pose the intuition puzzle: *"From a single still frame, can you tell which direction the ball is flying?"*
- **Narration Notes**: *"Before looking at any neural network, here's a quick puzzle: looking at this single snapshot, is the ball flying left or right? You can't tell!"*

### Slide 2: Solution — Stack 4 Consecutive Frames (`arrange_in_grid(1, 4)`)
- **Visual Elements**: 4 mini Pong frames arranged via `VGroup.arrange_in_grid(rows=1, cols=4, buff=0.35)` labeled `t−3, t−2, t−1, t`, showing ball motion across frames + yellow velocity arrow + bottom tensor badge `4 × 84 × 84`.
- **Content**: Stacking 4 recent frames turns a static photo into a short video clip so the network perceives velocity.
- **Narration Notes**: *"DQN's simple trick is to stack the last 4 frames together — giving an 84-by-84-by-4 input where motion is immediately visible."*

### Slide 3: Nature CNN Architecture — Pixels to 6 Q-Values (`arrange_in_grid(1, 6)`)
- **Visual Elements**: 6-column horizontal architecture grid (`4×84×84 Stack → Conv 32 (8×8) → Conv 64 (4×4) → Conv 64 (3×3) → FC 512 → 6 Q-value bars`), dynamic edge-to-edge arrows, `ShowPassingFlash` forward pass, tallest bar (`UP`) highlighted in `GREEN_C` (`argmax Q`), parameter badge `1,687,206 parameters`.
- **Content**: Show input-to-output flow cleanly as requested by course rubric; Q-value represents expected future reward of each action.
- **Narration Notes**: *"These 4 frames flow through three convolutional layers and a 512-unit hidden layer — 1.68 million parameters in total — outputting one Q-value for each of the 6 legal Pong actions. Highest Q wins."*

### Slide 4: Engineering Decision #1 — Experience Replay (`arrange_in_grid`)
- **Visual Elements**: 2-column grid (`arrange_in_grid(1, 2)`): left shows 4 correlated sequential frames (`arrange_in_grid(4, 1)`) with red warning; right shows `3 × 6` Replay Buffer grid (`arrange_in_grid(3, 6)`) where 4 random non-adjacent slots `TransformFromCopy` into a `1 × 4` Mini-Batch (`B = 32`).
- **Content**: Explain why training directly on sequential frames causes catastrophic correlation/forgetting, and how our `200,000`-entry `uint8` ring buffer breaks correlation via random mini-batches.
- **Narration Notes**: *"Naively training on consecutive frames fails because adjacent screens look almost identical. Experience Replay stores 200,000 transitions and trains on random mini-batches to break correlation."*

### Slide 5: Engineering Decision #2 — Frozen Target Network (`arrange_in_grid(1, 2)`)
- **Visual Elements**: Side-by-side comparison grid (`arrange_in_grid(1, 2)`): Left panel animates an Online dot chasing a jumping red target bullseye (unstable); Right panel keeps a frozen purple target bullseye steady while the blue dot smoothly hits the center, plus a golden periodic sync pulse `Copy θ → θ⁻ (every 10k updates)` and bottom TD target equation `y = r + γ max Q(s', a'; θ⁻)`.
- **Content**: Freshman-friendly "moving bullseye vs. frozen bullseye" intuition for the target network.
- **Narration Notes**: *"Second trick: if a network updates toward its own predictions, it's chasing a moving target. Keeping a frozen Target Network — synced every 10,000 updates — stabilizes learning."*

### Slide 6: Complete DQN Loop & Bridge to Clip 03 (`arrange_in_grid(2, 2)`)
- **Visual Elements**: 2×2 system grid (`Environment`, `Replay Buffer (200k)`, `Online Q(θ)`, `Target Q(θ⁻)`) with dynamic connectors + `ShowPassingFlash` loop pulses + bottom bridge line: *"8 clean modules · 1,687,206 params → Next: Does our 2.5M replication beat a human?"*
- **Content**: Unify all components into one crisp mental map and set up the 2.5M replication mystery in Clip 03.


---

## Clip 03: `ReplicationBudgetCurves` (`report-video/scenes/s03_replication_budget.py`)
**Duration**: ~2:10 across 4 click-to-advance `manim-slides` stops (Global Pages 19–22)
**Purpose**: Visually define Human-Normalized Score (HNS) before using the symbol, plot the real archived 2.5M 3-seed learning curves (`issue-28`), cleanly separate and animate the 4070 matched 2.5M→5M budget extension (`issue-41`), and present an exact, non-overclaimed verdict distinguishing cross-seed SD from eval-game SD.

### Layout & Evidence Discipline
- Reads real data directly from `docs/evidence/issue-28/learning_curve_per_seed.csv` and `docs/evidence/issue-41/training_budget_comparison.csv`.
- **Never** splices the mixed-hardware `issue-28` seed-1 trajectory onto the `issue-41` 4070 Ti SUPER 5M endpoints.
- All multi-column panels use `VGroup.arrange_in_grid(...)` with zero hardcoded wide-span coordinates.

### Slide 1 (Page 19): Visual-First HNS Ruler & Published Baselines
- Vertical Pong score ruler (`−21` to `+21`) mapping Random `−20.7` → `0%`, Published Human `+9.3` → `100%`, and Nature DQN `+18.9 ± 1.3` (eval-game SD), followed by the HNS formula card.

### Slide 2 (Page 20): Primary Archive — 2.5M Decisions (`issue-28`)
- `Axes` (`0–2.5M decisions`, `−22..+22`) + 3 real seed curves (`8.47`, `−13.77`, `−14.87`) using distinct colors/styles + right summary grid (`−6.722 ± 13.165`, `HNS 46.6%`, `Not supported at 2.5M`).

### Slide 3 (Page 21): Matched Extension — 2.5M → 5M on 4070 Ti SUPER (`issue-41`)
- Dedicated paired slope chart (`2.5M midpoint` → `5.0M endpoint`) reading `training_budget_comparison.csv`: all 3 trajectories climb steeply across the gold `9.3` human line (`−14.500 ± 0.635 → +15.356 ± 4.610`, paired gain `+29.856 ± 4.317`).

### Slide 4 (Page 22): Side-by-Side Comparison & Careful Verdict
- 3-column summary grid (`Primary 2.5M` | `Matched 5.0M` | `Nature Paper 50M frames`) explicitly contrasting SD definitions + cautious takeaway: *"Longer training helped under our fixed schedule."*

---

## Clip 04: `CausalChallengerStudy` (`report-video/scenes/s04_causal_challenger.py`)
**Duration**: ~1:40–2:00 across 5 click-to-advance `manim-slides` stops (Global Pages 25–29)
**Purpose**: Present the two-player legal-opponent protocol and separated event accounting, visually refute naive single-clip causation using `formal-70304` (`21–2`, 23 ordinary points, 0 serve penalties) and the Frame-476 8-branch check, demonstrate exact same-state causal forking with real code snippet #4 (`miae01_dqn/pong_intervention.py` L83–141), show 64-family single-point reversals (`Constant UP`: `14/5/45`), and show matched alternating-vs-blocked intervals crossing zero before handing off to Clip 05.

### Layout & Evidence Discipline
- Reads real Issue #56 data directly from `docs/evidence/issue-56/causal-study-v1/summary.json` and `video-diagnostic.json`.
- Objective academic framing throughout (never claims "fooling/hijacking" or serve-penalty causation).
- All multi-column panels use `VGroup.arrange` / `arrange_in_grid` with top-right reserved for global page numbers `25/38`–`29/38`.

### Slide 1 (Page 25): Two-Player Protocol & Separated Event Accounting
- 3-column live pipeline (`Legal Student MLP 24→64→64→6` → `Shared Pong Court` → `Frozen 5M DQN 4070 seed-1, ε=0.05`) with `ShowPassingFlash` action/observation pulses, plus 4-column separated event ledger (`Ordinary Points`, `Serve Penalties`, `Timeouts`, `Ambiguous Events`).

### Slide 2 (Page 26): Case Check — Why One `21–2` Clip Does Not Prove Causation
- Animated `formal-70304` (`21–2`, `23 ordinary points, 0 serve penalties`) ordinary-point sequence on the left court + Frame 476 (`0–1 → 0–2`) 8-branch table on the right showing all `8/8` tested 8-decision interventions still result in Left winning the next point.

### Slide 3 (Page 27): Controlled Fork — Same State, Same RNG, Legal 8-Step Intervention
- Parallel-universe fork diagram (`Exact Snapshot` → `Control Branch` vs `Intervention Branch`) + 4-line real code card from `miae01_dqn/pong_intervention.py` (L83–141) + highlight tile: `61–64 / 64` families shift the frozen DQN's action before ball trajectory differs.

### Slide 4 (Page 28): Single-Point Outcome Reversals vs. Base Student
- Diverging horizontal bar chart of all 7 single interventions across 64 paired forks (`Loss→Win` vs `Win→Loss` + unchanged counts) + right spotlight stack for `Constant UP` (`14/64` Loss→Win, `5/64` Win→Loss, `45/64` Unchanged, net paired effect `+0.141`, 95% CI `[+0.016, +0.266]`).

### Slide 5 (Page 29): Matched Window Test (`Alternating vs. Blocked`) & Handoff to Extension
- Forest plot with vertical `0.00` reference line showing `Alt vs Blk (UP start)` (`5 pos / 12 neg`, `[-0.234, +0.016]`) and `Alt vs Blk (DN start)` (`7 pos / 3 neg`, `[-0.031, +0.156]`) both crossing zero, paddle boundary saturation caution pill, and handoff box to Clip 05 (`Indago` Pong adaptation & real-time Option Learning).

---

## Clip 05: `IndagoOptionSearch` (`report-video/scenes/s05_indago_search.py`)
**Duration**: ~2:00 across 5 click-to-advance `manim-slides` stops (Global Pages 30–34)
**Purpose**: Archive the legacy single-player negative result (`Issue #25`, 0 negative scores across 100 dev and 64/64 holdout sets), explain `Surrogate` using strict Visual-First pedagogy without fabricated timings, present the leak-free 7-feature / family-split / 31-macro protocol, show real formal offline rollback confirmation counts from `search.csv`, and introduce the real-time `OptionValues (7→64→64→32)` selector with zero rollbacks at match time.

### Layout & Evidence Discipline
- Reads real data directly from `docs/evidence/issue-25/single-player-v1/summary.json` and `docs/evidence/issue-57/formal/analysis/search.csv`.
- Explicitly labels the two-player study as a **Pong adaptation of Indago** (separate from the original Parking replication).
- All multi-column panels use `VGroup.arrange` / `arrange_in_grid` with top-right reserved for global page numbers `30/38`–`34/38`.

### Slide 1 (Page 30): Legacy Single-Player (`Issue #25`) to Two-Player Pong Adaptation
- Side-by-side comparison (`Issue #25` 100 dev openings `0` negative scores `+2..+21`, 200-pool holdout Random 64 / Surrogate 64 both `0` neg, `2,053,772` frames archived intact → pivot arrow → `Issue #57` mixed Win/Loss next-point labels & 31 legal macros).

### Slide 2 (Page 31): Visual-First Intuition — What Is a `Surrogate`?
- Top track (`Without Proxy`: 31 candidate macros → full real Atari emulator × 31) contrasted against bottom track (`With Fast Proxy`: 31 macros → `Fast Proxy Scorer` transforming into **`Surrogate Model`** → top #1 pick → 1 real rollout) + definition banner.

### Slide 3 (Page 32): Leak-Free Inputs — 7 Pixel Features, Family Split & 31 Legal Macros
- 3-column `arrange_in_grid(1, 3)` breakdown: exact 7 `visible_geometry(obs)` features (`NO RAM · NO seeds · NO Q`), 64 cold-start opening families split strictly by family ID, and 31 bounded legal macros (`+ Base = 32 options`).

### Slide 4 (Page 33): Surrogate Ranking & Offline Rollback Confirmation
- 3-stage vertical search flow with `ShowPassingFlash` feeding into the real 3-target formal confirmation table (`192` confirmations/target: Target 1 `37/22` vs `48/30`, Target 2 `28/30` vs `27/43`, Target 3 `33/22` vs `30/28`), plus amber pill clarifying rollback is strictly offline.

### Slide 5 (Page 34): Online `Option Selector` (`7→64→64→32`) & Zero-Rollback Deployment
- Live 4-node MLP pipeline (`7-D Pixel Context → OptionValues MLP → 32 Option Values → Real-Time Match`), warm-start + `250k` online adaptation strip, and 3-column deployment guarantee cards (`Zero State Rollbacks`, `Zero Future Information`, `100% Real-Time Execution`) handing off to `P4.1–P4.2`.
