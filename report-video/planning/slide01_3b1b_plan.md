# Slide 1 (`A1`): Reinforcement Learning & Discount Factor — Clean-Slate 3Blue1Brown Plan

> Built strictly from `outline.md` (A1 content + `2:15` / `~190`-word B1–B2 budget) and the `manim` skill (`paper-explainer.md` Gates 1–3, `visual-design-principles.md`, `visual-design-catalog.md`, `production-quality.md`).

---

## Gate 1: Timed Narration Script (`~190 words` · `2:15` @ `100 wpm`)

| Slide | Time | Words | Spoken Script (B1–B2, `/` = natural breath) |
| :---: | :---: | ---: | :--- |
| **1–2** (`loop`) | `0:00–0:20` | 24 | *"Let's look at Reinforcement Learning through Atari Pong. / Imagine teaching a machine to play from scratch, / with zero rules given. / How does it learn?"* |
| **3** | `0:20–0:34` | 17 | *"First, our learner is the Agent. / It only controls this blue paddle on the right: / up, stay, or down."* |
| **4** | `0:34–0:48` | 19 | *"Pulling back, / that paddle is the Agent. / Everything else—the ball, opponent, and game physics—is the Environment."* |
| **5** | `0:48–1:12` | 35 | *"They form a closed loop. / The Environment sends a State, `s_t`—a processed screen. / The Agent chooses an Action, `a_t`. / Scoring gives `+1`, conceding gives `−1`, and other steps give `0`."* |
| **6** | `1:12–1:30` | 28 | *"Watch one rally live. / The Agent strikes, beats the opponent, and earns `+1`. / Its goal is the sum of future rewards: / `G = r₁ + r₂ + r₃`."* |
| **7** | `1:30–2:00` | 40 | *"Wait: should a point now / and a point 200 decisions later / count the same? / Nearer rewards are more certain, / so we shrink future weight by `0.99` each step—from `1.00` down to `0.13`. / That is discount factor gamma, `0.99`."* |
| **8** | `2:00–2:15` | 27 | *"One big catch: / the Agent never sees clean coordinates—only an `84`-by-`84` grid of processed pixels. / How do we map pixels to actions? / Deep Q-Networks."* |
| **Total** | **`2:15`** | **190** | **114s speech @ 100 wpm + ~21s visual beats & pauses = 2:15 exact** |

---

## Gate 2: Curriculum, Visual Patterns & Variety Audit

| Slide | Template (`scene-planning.md`) | Catalog Patterns (`visual-design-catalog.md`) | Key Visual Insight | Density |
| :---: | :--- | :--- | :--- | :---: |
| **1** | `FULL_CENTER` | `#22` Title Card, `#15` Question Frame | Luminous Pong arena draws from darkness; poses the core puzzle | Sparse (3) |
| **2** | `FULL_CENTER` (`loop=True`) | Physics `TracedPath` Simulation | Seamless specular rally loops while speaker opens | Sparse (4) |
| **3** | `FULL_CENTER` (Camera Zoom) | `#26` Camera Zoom Detail, `#2` Opacity Layering (`0.12`), `#8` ON-Object Ghost Fan | Dark spotlight isolates right paddle; 3 translucent ghost positions show `UP / STAY / DOWN` geometrically | Medium (6) |
| **4** | `DUAL_PANEL` | `#6` Continuous Morphing, `#15` Per-Scene Skeleton | Court anchors left; luminous orbital `Agent` & `Environment` nodes morph out of the arena | Medium (7) |
| **5** | `DUAL_PANEL` | `#9` Color as Semantic Data, `#11` Progressive Complexity | True circular orbital loop: outer teal `State s_t` (*processed screen*), right blue `Action a_t`, inner gold `Reward r_t` | High (10) |
| **6** | `DUAL_PANEL` + Timeline | `#23` Live Pipeline Data Flow, `#10` Concrete Values, `#1` Geometry Before Algebra | Live rally fires `+1, 0, +1` spikes onto a live reward timeline, then morphs spikes into `G = r₁ + r₂ + r₃ + …` | High (13) |
| **7** | `DUAL_PANEL` (`CHART_FOCUS`) | `#4` Linked Dual Panel, `#5` Parameter Manipulation, `#20` Interactive Slider | Shared `ValueTracker(γ)` sweeps `1.00 → 0.97 → 0.99`: viewer *feels* myopic collapse then locks `0.99` across curve + 4 pillars (`0, +1, +50, +200 decisions`) before naming `γ = 0.99` | Peak (16) |
| **8** | `DUAL_PANEL` | `#16` Truth vs Illusion, `#19` Strikethrough Revision, `#25` Heatmap Grid | Strikes through `Clean (x, y) coordinates` → `84 × 84 = 7,056 pixel values` (`7 × 7` zoomed crop heatmap + `uint8` ramp) → golden `DQN` bridge | Focused (8) |

**Visual Variety Check**: 8 distinct techniques across 8 slides; zero consecutive slides share the same technique; 2 Question Frames (Slide 1 & Slide 7); live `ValueTracker` + `always_redraw` parameter manipulation (Slide 7); true density ramp (`3 → 4 → 6 → 7 → 10 → 13 → 16 → 8`).
