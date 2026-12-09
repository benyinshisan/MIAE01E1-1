# Static Slides (`P1`–`P5`, 9 Pages) — B1–B2 Narration Script

> **Target**: ~100 wpm · **B1–B2 English** · Total budget for all 9 static slides: **≤ 675 words** (combined with Clips 01–05 `~1,008` words = `~1,680` words total, ~19:20 presentation).

---

### Page 1/38 · `P1.1` — Cover & Two Experimental Tracks (Junhao Huang · ~30 words)
Good afternoon, everyone. We are Junhao Huang, Kunlong Shen, and Bowen Chen. Today we present our Atari Pong study, clearly separating single-player Nature DQN replication from two-player legal-opponent robustness testing.

### Page 2/38 · `P1.2` — Nature DQN Contribution, Motivation & Scope (Junhao Huang · ~72 words)
Nature DQN learned control policies directly from raw pixels and game rewards using the same algorithm and CNN architecture across 49 Atari games—training a separate network per game—and achieved overall performance comparable to a professional tester. Because 49 games at 50 million frames exceed student GPUs, we focus on Pong to ask two questions: does our reduced-budget DQN beat the published human score of 9.3, and how robust is it under legal opponent shifts?

### Page 18/38 · `P2` — Benchmark Protocol, Three Clocks & PyTorch Core (Kunlong Shen · ~72 words)
Before results, notice three different clocks: the paper reports 50 million frames, Torch7 counts interaction iterations, and our PyTorch run uses 2.5 and 5 million decisions with 200k uint8 replay and 10k-update target sync. We always evaluate the final scheduled checkpoint over 30 independent games, with no best-checkpoint picking. On the right is our actual PyTorch TD backup and target copy code. Now let's watch the real learning curves.

### Page 23/38 · `P3.1` — Practical Engineering & Numerical Reproducibility (Kunlong Shen · ~60 words)
Two practical engineering lessons stand out. First, storing 200k observations as uint8 and dividing by 255 inside forward cuts host RAM roughly four times, from 22 to 5.6 gigabytes. Second, replaying four SHA-256 verified weights matches 4 out of 4 games on CPU, drops to 1 out of 4 on default CUDA, and returns to 4 out of 4 when TF32 is disabled.

### Page 24/38 · `P3.2` — Local Q-Value Diagnostic & Generalization Boundary (Kunlong Shen · ~58 words)
We also probed one frozen 4070 seed-1 checkpoint across 256 forks. In 30 pairs where UP and DOWN flipped the next ordinary point, the network ranked the winning action higher only 9 times—30 percent, measuring local next-point ranking rather than global return. Remember our scope boundary: one game, three fixed targets, and visual shift when a second player enters.

### Page 35/38 · `P4.1` — Complete-Match Win Rates (Bowen Chen · ~96 words)
Now let's look at complete-match outcomes across all three fixed 5-million-step targets. We trained 27 runs and evaluated 45 frozen checkpoints on 100 sealed opening families—4,500 learned-policy games in total, plus 600 reference games, spending 85.1 million real frames. Every single game finished naturally with zero timeouts, zero ambiguous events, and zero left serve penalties. All nine main arms beat 50 percent, with Indago-assisted policies winning 90.7, 88.7, and 97.7 percent. Notice the unchanged student already wins 88 percent, and all learning arms gain roughly 9 points on Target 3.

### Page 36/38 · `P4.2` — Equal Emulator-Frame Cost & Search Concentration (Bowen Chen · ~102 words)
To test efficiency fairly, we extended ordinary learning to match the exact real emulator frames of assisted training plus standalone search, within three frames. Under equal cost, all three Indago contrasts—plus 1.3, plus 1.0, and plus 1.7 percentage points—cross zero, so an overall Indago efficiency advantage is not established here. Why? Because with only 31 legal macros, Sampling checks the entire space, agreeing with Hill Climbing on 574 out of 576 decisions and concentrating on just 1 to 5 macros per run. Finally, replay memory and real-frame confirmation still limit scale beyond one game and 31 macros.

### Page 37/38 · `P5.1` — Key Takeaway & Future Directions (Bowen Chen · ~88 words)
If you remember one sentence from our talk, let it be this: benchmark scores are only one check—reliable policy evaluation also matches budgets, verifies numerical settings, and tests robustness under controlled changes. Matched 5-million training lifted all three trajectories above the human reference; 64 same-state forks proved legal moves alter frozen actions through observations; and equal-frame controls kept our search conclusions honest. Next, we should expand beyond 31 macros, add diversity-aware search, and test every improvement under the same equal-frame standard.

### Page 38/38 · `P5.2` — References, Contributions & Integrity (Bowen Chen · ~68 words)
Our work builds on Nature DQN 2015, Biagiola and Tonella's 2024 Indago framework, and open-source Atari and PyTorch tools. All three team members contributed to code, verification, and slides as listed here. Saturday's DQN project and Monday's Indago project share the same versioned Pong evidence, counted once. AI tools assisted with drafting and visuals, and every number and claim was manually checked by our team. Thank you—we welcome your questions.
