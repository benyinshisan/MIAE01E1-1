# Clip 01 演讲稿：RL 基础与折扣因子（B1–B2 精简版 · `s01_rl_basics`）

- **对应全局页码**：**Pages 3–10**（共 8 页 · [`s01_rl_basics_1080p60.pptx`](../renders/slides/s01_rl_basics_1080p60.pptx)）
- **目标语速与时长**：约 **185–195 词**，按 B1–B2 稳健语速 `~95–105 wpm` 加上动画停顿约为 **2 分 15 秒**（`1:15–3:30`）。
- **设计要点**：全篇短句、常见词汇、无绕口长从句；已全部落实 Codex M6 术语修正。

---

## 逐页翻页同步演讲稿（`/` 表示自然换气停顿）

### Slide 1–2（全局页 3–4）· 开场循环 Pong（`loop=True`）· ~18 秒 · 25 词
> **操作**：切到第 3 页画面画完，按一下进第 4 页循环对打，从容开口。

> "Let's review Reinforcement Learning / with Atari Pong. Imagine teaching a computer to play from scratch, / with no rules given. How does it learn?"

---

### Slide 3（全局页 5）· 镜头特写 Agent · ~10 秒 · 14 词
> **操作**：`[Click]` 镜头推近右拍。

> "First, our learner is the Agent. It only controls this blue paddle / on the right."

---

### Slide 4（全局页 6）· Agent 与 Environment 变形 · ~12 秒 · 18 词
> **操作**：`[Click]` 镜头拉远，两个卡片依次变形落位。

> "Pulling back, / the right paddle is the Agent. Everything else—the court, ball, opponent, and physics—is the Environment."

---

### Slide 5（全局页 7）· 五要素闭环 · ~20 秒 · 35 词
> **操作**：`[Click]` 依次长出 `State`、`Action`、`Reward`。

> "They interact in a loop. The Environment gives a State, `s_t`—a processed screen. The Agent picks an Action, `a_t`, such as UP, STAY, or DOWN. Scoring gives `+1`, conceding gives `−1`, and other steps give `0`."

*(注：画面示意 3 个方向，Clip 02 会说明实际 Pong 动作头有 6 项。)*

---

### Slide 6（全局页 8）· 实时得分与求和 `G` · ~18 秒 · 27 词
> **操作**：`[Click]` 流光跑圈，右拍得分 `+1` 飞落成 `r₁`。

> "Watch one cycle live. The Agent strikes, / beats the opponent, / and gets `+1`. Its goal is not just one point, / but all future rewards: `G = r_1 + r_2 + r_3`."

---

### Slide 7（全局页 9）· 先直觉后符号：时间衰减与 `γ = 0.99` · ~32 秒 · 42 词
> **操作**：`[Click]` 4 根等高柱子缩成 `1.00 / 0.99 / 0.61 / 0.13`，随后命名为 `γ = 0.99` 并飞入公式。

> "Wait: should a point now / and a point 200 steps later / count equally? Nearer rewards are more certain, / so we shrink future weight / by `0.99` each step—from `1.00` down to `0.13`. We call this discount factor gamma, `0.99`."

*(提示：只念 `1.00` 和 `0.13`，其余数字留给观众看屏幕！)*

---

### Slide 8（全局页 10）· 像素矩阵 → 引出 DQN · ~20 秒 · 29 词
> **操作**：`[Click]` 青色取景框展开 `7×7` 示意像素块（`84×84` 预处理输入）。

> "There is one big challenge. The Agent never gets clean coordinates—only an `84`-by-`84` grid of processed pixels. How do we map pixels to actions? Deep Q-Networks."
