# Clip 02 演讲稿：DQN 原理与两大工程法宝（B1–B2 精简版 · `s02_dqn_mechanism`）

- **对应全局页码**：**Pages 11–17**（共 7 页 · [`s02_dqn_mechanism_1080p60.pptx`](../renders/slides/s02_dqn_mechanism_1080p60.pptx)）
- **目标语速与时长**：约 **255–270 词**，按 B1–B2 稳健语速 `~95–105 wpm` 加上动画停顿与 10 秒交棒约为 **2 分 50 秒**（`3:30–6:20`）。
- **设计要点**：全篇短句易读，细节参数（卷积核 stride、总参数量 `1,687,206`）留画面，口播聚焦原理与工程取舍；已落实 Codex M6 全部技术修正（`discounted future return`、Why CNN over Q-table/MLP、不夸大收敛与 i.i.d.）。

---

## 逐页翻页同步演讲稿（`/` 表示自然换气停顿）

### Slide 1–2（全局页 11–12）· 单帧歧义悬念（`loop=True`）· ~20 秒 · 28 词
> **操作**：切入第 11 页画完，按一下进第 12 页呼吸脉冲，看观众提问。

> "Before opening any neural network, / one quick question. Look at this single Pong frame. Can you tell where the ball is going? No—one still image / hides velocity."

---

### Slide 3（全局页 13）· 4 帧堆叠 `4 × 84 × 84` · ~20 秒 · 27 词
> **操作**：`[Click]` 4 张连续帧展开，第 4 帧出现黄色速度箭头。

> "DQN's simple trick / is to stack the last four processed grayscale frames. This `4`-by-`84`-by-`84` input / works like a short video clip, / so motion is clear."

---

### Slide 4（全局页 14）· Nature CNN 架构与 Why CNN · ~40 秒 · 64 词
> **操作**：`[Click]` 流光扫过 3 层卷积 + FC 512，右侧 6 个 Q 值条点亮 `UP`。

> "Next, why use a CNN here? A lookup table explodes on raw pixels, / and a plain MLP lacks local spatial features / and weight sharing. Our Nature CNN uses three conv layers / and one hidden layer, / outputting six Q-values—one per legal Pong action. Each Q-value estimates / the expected discounted future return / for that action. Under greedy play, / the highest Q-value wins, / so here the paddle moves UP."

*(提示：`1,687,206` 与 `32/64/64` 屏幕已经很大，不必逐字读出！)*

---

### Slide 5（全局页 15）· 工程法宝 1：Experience Replay · ~32 秒 · 48 词
> **操作**：`[Click]` 左侧出现顺序帧风险，右侧 `200,000 uint8` 缓冲池随机抽样。

> "Next are two key engineering tricks. First, / Experience Replay. Consecutive game frames look very similar, / so direct online updates easily overfit / the current rally. Instead, we store `200,000` transitions / in a `uint8` ring buffer, / and sample random mini-batches of 32. Random sampling / reduces temporal correlation / and reuses past data."

---

### Slide 6（全局页 16）· 工程法宝 2：Frozen Target Network · ~36 秒 · 54 词
> **操作**：`[Click]` 左框红靶乱跳 vs 右框紫靶冻结，底部圈出 `θ⁻`。

> "Second, / the Frozen Target Network. On the left, / if one network gives both the prediction and the target, / every update shifts the target—like chasing a moving bullseye. On the right, / we keep a frozen copy, `Q` of theta minus, / to compute the TD target. This keeps targets stable / between copies every `10,000` gradient updates."

---

### Slide 7（全局页 17）· 完整闭环与交棒 · ~22 秒（含 8–10s 交棒）· 36 词
> **操作**：`[Click]` 2×2 系统闭环跑完流光，口播结束后交棒给沈坤龙。

> "Together, these four parts / form our complete DQN loop, / built in eight clean Python modules. Training clips rewards to `−1, 0, +1`, / while evaluation reports raw scores. Now Kunlong will show / our replication protocol and results."

---

## 现场高频 Q&A 英文短答（20 秒内，B1–B2 顺口版）

- **Q: Why store `uint8` instead of `float32` in the Replay Buffer?**
  - **A:** "Storing `200,000` stacks in `uint8` takes about `5.6` gigabytes of RAM, / instead of `22` gigabytes in `float32`. We divide by `255` inside the network forward pass."
- **Q: Is the Target Network updated every 10,000 frames or 10,000 updates?**
  - **A:** "In our code, it copies every `10,000` gradient updates, / which is `160,000` raw frames under action repeat 4 and learn-every 4 steps. We document this clearly in our deviations table."
