# MIAE01 Final Presentation — 弱基础友好·极简口语逐字稿（38 页终版对齐）

> **对应演示文稿**：`report-video/renders/MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx`（严格 1-to-1 对齐 P1–P38 每一页画面）
> **设计目标**：**高中/四级高频词 + 极短口语句子（每句 6–14 词）+ 严格守住全部数据与学术红线（零夸张措辞）**。
> **语速与时长**：全文约 `1,660` 词 · 按非母语清晰语速 `88–95 wpm` 朗读 → 稳落 **`17:30–18:50`**，留足 `2:00` Q&A。
> **阅读符号**：`[CLICK → Pxx]` = 翻页 · `/` = 换气停顿 · **bold** = 稍微加重读的词 · `> 中文提示` = 台上快速扫一眼的中文意图。

---

## 第一棒 · Act 1：从像素到 DQN 与核心代码
**主讲人 1：Junhao Huang（`P1–P19` · ~600 words · ~6:20）**

### `[P1]` 封面 — 开场破题
> 中文提示：破题“只看像素能学会 Pong 吗？”，预告五幕结构（注意：不说 fool，说 disrupt / challenge）。

Hi everyone. / Today we start with a very simple question. /
**Can an AI learn to play Pong from pixels alone?** / No game rules. / No ball coordinates. / Just raw screen pixels. /
Our story has five short acts. / First, we train a DQN agent on single-player Pong. / Then, we freeze it and test whether a fair two-player challenger can disrupt its decisions—and whether smart search truly helps under equal frame budgets.

### `[CLICK → P2]` Pong 游戏规则
> 中文提示：纯规则（右蓝拍 AI，左红拍对手，上/停/下，先得 21 分胜，不剧透奖励公式）。

First, let's check the rules of Pong. /
Our AI controls the **blue paddle on the right**, and the opponent is on the left. /
Each player can move up, stay still, or move down to bounce the ball back. /
When the ball passes the other side, you score **1 point**. / The first side to reach **21 points** wins the match.

### `[CLICK → P3]` 无硬编码规则
> 中文提示：没有写死的坐标逻辑，一切从零试错学起。

Normally, a programmer would read the ball's position and move the paddle straight there. /
Here, our AI gets **none** of that. / It has to learn everything from scratch, only by playing.

### `[CLICK → P4]` 认识智能体（Agent）
> 中文提示：聚焦右侧蓝拍——智能体只控制这一块拍子。

Let's zoom in on the right side. / This blue paddle is our **Agent**. /
At every step, it chooses one simple action: move up, stay still, or move down.

### `[CLICK → P5]` 智能体 vs 环境
> 中文提示：划清边界——拍子是 Agent，球/对手/墙壁/比分全是 Environment。

Now let's zoom back out. / The boundary is clear. /
Only the blue paddle is the **Agent**. / Everything else—the ball, the other paddle, the walls, and the score—is the **Environment**.

### `[CLICK → P6]` 强化学习交互闭环
> 中文提示：状态 $s_t$ → 动作 $a_t$ → 奖励 $r_t$（+1 / 0 / -1）。

So how do they interact? / Through a simple loop. /
First, the Environment shows a **State**, $s_t$, which is the screen. /
Next, the Agent picks an **Action**, $a_t$. /
Then, the Environment returns a **Reward**, $r_t$: plus one, minus one, or zero.

### `[CLICK → P7]` 累积回报 $G$
> 中文提示：不止看当前一分，目标是最大化整局未来总奖励 $G$。

Winning one rally gives **plus one**. /
But one single point is not enough. / Our AI wants to win the **whole match**. /
So it tries to maximize total future rewards: $G = r_1 + r_2 + r_3$, and so on.

### `[CLICK → P8]` 折扣因子 $\gamma = 0.99$
> 中文提示：越远的奖励权重越低，200 步后从 1.00 降到 0.13。

Of course, a point right now is more certain than a point 200 steps later. /
So we multiply each future step by **0.99**. /
On the curve, the weight drops smoothly—from **1.00** today down to **0.13** after 200 steps. / We call 0.99 the **discount factor, gamma**.

### `[CLICK → P9]` 真正挑战：完整 `84 × 84` 全场灰度像素
> 中文提示：强调左侧天青框是完整 84×84 全场（含左对手拍！），右侧只是 7×7 局部放大——为第三幕埋伏笔！

Now here is the real challenge. /
The AI never gets `(x, y)` coordinates. / Instead, it receives the **full 84-by-84 grayscale court** on the left—including the **left opponent paddle**, the ball, its own paddle, and the score. /
On the right, we zoom into just a **7-by-7 local patch** of pixel numbers. /
How do we map full pixel grids straight to actions? / With a **Deep Q-Network**, or **DQN**.

### `[CLICK → P10]` 深入 DQN：从像素到动作
> 中文提示：先给出一张静止画面，抛出问题。

Let's look inside DQN. / Suppose we give the network **one single gray frame** like this.

### `[CLICK → P11]` 单帧速度歧义
> 中文提示：只看一帧不知道球往哪飞、飞多快。

Here is the problem. / From one frozen picture, we can see **where** the ball is. /
We **cannot** tell which way it is flying, or how fast it is moving.

### `[CLICK → P12]` 步骤 1：堆叠连续 4 帧
> 中文提示：把连续 4 帧叠成 `4 × 84 × 84`，球速和方向立刻可见。

The fix is simple. / We stack **four frames in a row**. /
Now the ball leaves a clear trail, so the network can see both direction and speed.

### `[CLICK → P13]` 步骤 2：Nature DQN 网络结构
> 中文提示：CNN 读取 4 帧输出 6 个 Q 值，顺带指一下底部 `Q / s / a` 说明条。

There are far too many pixel images to store in a lookup table. /
So DQN uses a **CNN**—a convolutional neural network with **1.69 million parameters**. /
It reads the `4 × 84 × 84` stack $s$ and outputs **six Q-values**, one for each action $a$. /
Each Q-value estimates how good that action is from this state.

### `[CLICK → P14]` 核心技巧 1：经验回放（Experience Replay）
> 中文提示：相邻帧高度相关，存进 200k uint8 回放池并随机抽 batch=32 打破相关性。

Next, game frames arrive in order, so nearby frames look almost identical. / Training on them in order is unstable. /
So we use **Experience Replay**. / We store **200,000** past steps in a memory buffer and sample **random mini-batches of 32** to train on.

### `[CLICK → P15]` 核心技巧 2：冻结目标网络（Target Network）
> 中文提示：如果目标总在动就会震荡，所以每 10,000 次梯度更新才同步一次冻结副本。

One more trick keeps learning steady. /
In Q-learning, the network learns from its own estimates. / If the target moves every step, training shakes. /
So we freeze a second copy—the **Target Network**—and sync its weights only once every **10,000 gradient updates**.

### `[CLICK → P16]` 完整的 DQN 学习闭环
> 中文提示：串联全部组件，抛出悬念：250 万步能超越人类吗？先看 3 段真实代码。

Put everything together: four stacked frames, the CNN, 200k Experience Replay, the frozen Target Network, and reward clipping. /
Before we check whether 2.5 million steps beat a human, let's look at **three core pieces of our PyTorch code**.

### `[CLICK → P17]` 代码流 #1：$\varepsilon$-贪心策略（`select_action`）
> 中文提示：5% 随机探索，95% 选 Q 值最大动作。

First, how does the agent pick an action? /
We draw a random number `u` between 0 and 1. /
**Five percent** of the time, it picks a **random** action to explore. /
The other **95 percent**, it picks the action with the **highest Q-value** and moves to hit the ball.

### `[CLICK → P18]` 代码流 #2：`uint8` 经验回放省 4× 内存
> 中文提示：float32 需 22 GB，存成 uint8 字节只需 5.6 GB，送 GPU 采样时再除以 255。

Second, how do we fit 200,000 four-frame stacks into normal student RAM? /
As 32-bit floats, that takes **22 gigabytes**. /
By storing raw `uint8` image bytes instead, memory drops **four times—down to 5.6 gigabytes**. / We only divide by 255 after a small batch moves to the GPU.

### `[CLICK → P19]` 代码流 #3：Bellman TD 更新
> 中文提示：用冻结目标算 $y$，Huber 误差防梯度爆炸，更新 Q 网络 → 交棒沈坤龙。

Third, how does the network update? /
The frozen target network computes the target value `y`. /
We measure the TD error, clip big jumps with **Huber loss**, and nudge our Q-value toward `y`. /
Now our training pipeline is complete. / Next, **Kunlong** will show what happened when we actually trained it.

---

## 第二棒 · Act 2 & Act 3：复现、实机演化、挑战者转折与同状态因果分叉
**主讲人 2：Kunlong Shen（`P20–P29` · ~585 words · ~6:15）**

### `[CLICK → P20]` 第二幕：Nature DQN 单人复现总览
> 中文提示：说清三组参考分与本项目 2.5M (`-6.72`) vs 5.0M (`+15.36`)，点出 4× RAM 与关闭 TF32 达 4/4 精确回放。

Thanks, Junhao. /
First, let's look at the 2015 Nature paper's single-player Pong scale. /
Random play scores **minus 20.7**. / A professional human scores **plus 9.3**. / And the paper's DQN reaches **18.9** after 50 million frames. /
In our project, our main **2.5-million-step** archive averaged **minus 6.72**—clearly above random, but still below human. /
When we extended **three matched RTX 4070 seeds** to **5 million steps**, our average jumped to **plus 15.36**, beating the human line on all three seeds. /
We also verified numerical replay: turning off CUDA **TF32** restored **four-out-of-four** exact fixed-weight matches.

### `[CLICK → P21]` 从 0 到 500 万步：4×4 实机加速矩阵与真实评估曲线
> 中文提示：配合左侧 16 格 6× 实机 Pong 逐格展开 + 右侧真实 3 种子评估曲线讲解四个阶段（0M→2.5M→超人类→+15.36）。

Now let's **watch** the whole training journey live. /
On the left, 16 real Atari Pong clips—sped up **six times**—unfold from zero to five million steps. /
On the right, our real **three-seed evaluation curve** rises in sync. /
In the top row, near zero steps, the green DQN paddle barely reacts and loses every rally near **minus 20.7**. /
By the second and third rows, rallies grow longer as the score climbs past **minus 14.5** at 2.5 million steps. /
In the bottom row, the curve crosses the **plus 9.3 human line** and finishes at **plus 15.36**, with all three seeds beating human play. /
So single-player training succeeded. / Now we **freeze** these champion weights and ask a harder question.

### `[CLICK → P22]` 转折 1：击败自带基准之后，为何训练挑战者？
> 中文提示：单人继续刷分边际收益低；把 5M DQN 冻结在右侧，在左侧训练一个合法像素挑战者。

Our 5M DQN easily beats Pong's built-in computer. /
Pushing that single-player score slightly higher tells us very little about robustness. /
So we switched from **chasing scores** to **stress-testing**: we **freeze** the 5M DQN on the right, and train a completely legal two-player **Challenger** on the left. /
Our Stage 1 goal is simple: beat the frozen DQN in clean, full matches—zero timeouts, zero serve penalties.

### `[CLICK → P23]` 转折 2：挑战者训练方法（行为克隆 + 像素几何）
> 中文提示：解释四步流水线——ball_tracker 采集 79,484 决策 → 从 4×84×84 提取 24 维几何特征 → 轻量 MLP 达 98.09% 准确率。

Training a two-player challenger from scratch with RL gets stuck on serving and sparse rewards. /
Instead, we used a clean four-step **behavior cloning** pipeline. /
First, a simple tracking teacher collects **79,484** decisions. /
Second, the student reads **only** the `4 × 84 × 84` gray pixels—never game RAM—and extracts **24** ball-and-paddle geometry features. /
Third, a lightweight MLP trains to predict the 6 legal Pong actions, reaching **98.09 percent** accuracy and **100 percent** serve recall. /
Finally, the student plays completely on its own across **300 held-out matches**.

### `[CLICK → P24]` 转折 3：战胜冻结 DQN 后，实机 `21:2` 录像引出反常
> 中文提示：左侧 `258/300`（86%）；指右侧正在播放的真实 `21:2` 后半段实机录像（17:0 → 20:1 → 20:2 → 21:2），抛出意外发现！

Here is the Stage 1 result. /
Across 3 independent seeds and 300 unseen matches, our legal pixel challenger wins **258 out of 300 games—86 percent**. /
Look at the **real match video** on the right: this is the second half of our widest win, finishing **21 to 2**, with all 23 points scored cleanly and zero penalties. /
When we inspected this `21:2` replay closely, we noticed something surprising: even when the ball path looked identical, small legal moves by the left paddle seemed to make the frozen DQN abruptly flip its action.

### `[CLICK → P25]` 转折 4：目标升级——让冻结 DQN 得分尽可能最小
> 中文提示：指标从 `Score(挑战者) > Score(冻结 DQN)` 升级为 `min Score(冻结 DQN)`，引出第三幕因果验证与第四幕 Indago。

That observation sparked a key pivot. /
In Stage 1, we only asked whether a legal challenger could **beat** the frozen DQN. /
In Stage 2, we upgrade the objective to **minimizing the frozen DQN's score**. /
First, in Act 3, we prove whether opponent movement truly causes those action flips. / Then, in Acts 4 and 5, we test whether **Indago** search can systematically expose weak openings.

### `[CLICK → P26]` 第三幕：同一球路与冻结 DQN 初始状态
> 中文提示：回到刚才的疑问——一段录像不能证明因果，必须做严格对照实验。

One `21:2` video is striking, but a single replay does **not** prove cause and effect. /
Look at this frozen 5M DQN facing an incoming ball. / Here, its Q-value clearly favors **UP** (`0.84` vs `0.31`).

### `[CLICK → P27]` 克隆同状态双分支
> 中文提示：上下两屏从完全相同的模拟器状态、帧栈和随机数出发；唯一区别是下屏左拍合法上移 8 步。

To isolate cause and effect, we build a **same-state fork**. /
The top and bottom games start from the **exact same emulator state**, the exact same four frames, and the exact same RNG. /
On the top screen, the left paddle stays still. / On the bottom screen, the left paddle makes one legal **8-step upward move**.

### `[CLICK → P28]` 球路未变，Q 值翻转漏球！
> 中文提示：呼应 P9！因为 DQN 看的是完整 84×84 全场画面，左拍像素移动直接改变了右拍 Q 值判断。

Watch this exact moment. /
The ball trajectory is **100 percent identical** on both screens—the left paddle has not even touched the ball. /
Yet because its pixels shifted inside the full `84 × 84` frame we saw on Page 9, the frozen DQN's Q-values **flip from UP to DOWN**, and it misses an easy return.

### `[CLICK → P29]` 规模化结论：61–64 / 64 动作翻转 → 交棒陈博文
> 中文提示：64 个家族中有 61–64 个发生动作翻转；净逆转 14 负转胜 / 5 胜转负 / 45 不变 → 交棒 Bowen。

Was that a lucky fluke? No. /
Across **64 independent opening families**, a legal 8-step left-paddle move rewrote the frozen DQN's action **before** the ball path diverged in **61 to 64 out of 64 cases**. /
On the next normal point, a steady upward move flipped **14 losses into wins**, **5 wins into losses**, and left **45 unchanged**—while fast up-and-down shaking showed no reliable edge over steady moves. /
So fair pixel movement really does disrupt a frozen DQN. / Next, **Bowen** will show what happened when we brought **Indago** search to hunt for weak openings.

---

## 第三棒 · Act 4 & Act 5：Indago 搜索、等帧审计反转与总结
**主讲人 3：Bowen Chen（`P30–P38` · ~475 words · ~5:30）**

### `[CLICK → P30]` 第四幕：将 Indago 适配到双人 Pong 开局搜索
> 中文提示：先提一句旧单人 200+ 局 0 负分（代理已拟合但无失分可搜），因此转向双人 31 个合法开局宏 + 7 维特征 + `88.0%` 未改学生基线。

Thanks, Kunlong. /
Earlier, when we tested single-player failure search on our 2.5M model, the surrogate fitted fine, but we saw **zero losing games**—so there were no failures to target. /
Instead, we built a **Pong adaptation of Indago** (TOSEM 2024) for our two-player opening problem. /
Using **7 simple features**, an online **Option Selector** picks from **31 legal opening macros**—with **zero rewind** in formal matches. /
Keep one anchor in mind: with **no search at all**, the unchanged student already wins **88.0 percent** of matches.

### `[CLICK → P31]` 随机搜索：已覆盖 `25–28 / 31` 个宏
> 中文提示：空间只有 31 个合法开局宏，随机搜索每轮就能覆盖 25–28 个。

Look at the search space on the right. /
Because there are only **31** legal opening macros in total, plain **random search** already explores **25 to 28 distinct macros** in every single run.

### `[CLICK → P32]` 引导搜索：坍缩到 `1–5 / 31` 个宏
> 中文提示：代理引导的 Sampling 和 Hill Climbing 高度集中于 1–5 个宏，且两者 `574 / 576` 次选择完全一致。

Now compare **guided search**. /
The surrogate repeatedly locks onto just **1 to 5 favorite macros** per run. /
Even more striking: full-space **Sampling** and **Hill Climbing** pick the **exact same macro in 574 out of 576 decisions**.

### `[CLICK → P33]` 高胜率表象——但多花了多少模拟器帧？
> 中文提示：初看 `90.7% / 88.7% / 97.7%` 很高，立刻抛出等帧预算悬念，切入第五幕。

At first glance, Indago looks impressive: **90.7 percent**, **88.7 percent**, and **97.7 percent** win rates across our three frozen 5M targets. /
**Wait.** Search itself spends extra emulator frames. /
So in Act 5, we ask the fair scientific question: what happens when ordinary training gets the **exact same frame budget**?

### `[CLICK → P34]` 第五幕 · 初看之下：4,500 局完整对战汇总
> 中文提示：展示 4,500 学习策略局（+600 参考局），0 超时、0 左侧罚分，对比 88.0% 基线。

We ran **4,500 full learned-policy matches**, plus 600 reference games—every single one finishing naturally with **zero timeouts and zero left serve penalties**. /
Across Targets 1, 2, and 3, Indago reaches **90.7%**, **88.7%**, and **97.7%**. /
Notice how close those bars already sit to the **88.0 percent** unchanged student baseline.

### `[CLICK → P35]` 剧情反转：把每一帧模拟器成本算清楚
> 中文提示：全篇高潮！严格等帧（±3 帧，85,125,899 帧）后，Indago 净差 `+1.3 / +1.0 / +1.7 pp` 全部跨 0；客观说明 Target 2 Random `+9.7 pp` 是未校正探索性离群值。

Here is our biggest twist. /
We extended ordinary training to match the **exact total emulator frames** of assisted training plus search—aligned within **3 frames**, auditing **85.1 million frames** in total. /
Look at the three green Indago intervals: **plus 1.3**, **plus 1.0**, and **plus 1.7 percentage points**. /
**All three 95 percent confidence intervals cross zero.** /
At equal frame cost, Indago delivers **no reliable advantage**. /
For full transparency, Random on Target 2 shows **plus 9.7 percentage points**, but that is a single unadjusted exploratory outlier that does not repeat on Targets 1 or 3.

### `[CLICK → P36]` 为什么 Indago 没能进一步提速？
> 中文提示：解释机理——31 个宏太小，Sampling 已经扫完整个空间，HC 几乎零增量（574/576 = 99.7%）。

Good science explains **why** a null result happens. /
Inside a **31-macro** space, full-space sampling already evaluates every option, leaving almost zero room for local Hill Climbing—**574 out of 576 paired choices (99.7 percent) are identical**. /
Guided search concentrates on **1 to 5** macros, while random search covers **25 to 28**. /
Simply put, one game and 31 macros leave large-scale search behavior open for future work.

### `[CLICK → P37]` 总结：超越单人基准高分
> 中文提示：念出核心金句 + 三条带得走的工程与科研教训。

If you take away just one sentence from our talk, let it be this: /
**"A high benchmark score is only Act 1. Freeze the champion, poke it with a fair challenger, and count every frame honestly."** /
That leaves three clear lessons: /
First, **match budgets honestly**—5 million steps beat the human score, while equal frames revealed Indago's near-zero net gain. /
Second, **verify causality and numerics**—legal moves flipped frozen actions in `61–64 / 64` families, and disabling TF32 restored `4/4` exact replay. /
Third, **what comes next**—scale beyond 31 macros, add diversity-aware acquisition, and always test under equal-frame controls.

### `[CLICK → P38]` 感谢聆听 · 分工与 Q&A
> 中文提示：报分工、提学术诚信（AI 辅助制图与草拟，全部指标人工核验）、请老师同学提问。

Finally, here is our team contribution: /
Junhao built the ReplayBuffer, Trainer, and Act 1. /
Kunlong built the Environments, the 5M extension, and Acts 2 and 3. /
I built the QNetwork, the causal and Indago audits, and Acts 4 and 5. /
All evidence lives in one versioned archive; we used AI tools to assist visuals and drafting, and verified 100 percent of metrics by hand. /
Thank you for listening! / We are ready for your questions.

---

## 附：一页台上极简提词速查（P1–P38）

| 页码 | 讲者 | 一眼提词（画面动作 + 必念数字） |
| :---: | :---: | :--- |
| **P1–P5** | 黄 | 像素打 Pong 破题 → 规则（右蓝拍 / 上停下 / 21 分）→ 无硬编码 → Agent vs Environment |
| **P6–P9** | 黄 | `s_t → a_t → r_t` → 总回报 $G$ → $\gamma=0.99$ (`1.00 → 0.13`) → **完整 `84×84` 全场含左拍** vs 右侧 `7×7` 局部放大 |
| **P10–P16** | 黄 | 单帧看不出速度 → 叠 4 帧 → CNN (`1.69M` 参数, 6 Q 值) → 200k `uint8` 经验池 → 10k 更新冻结目标 → DQN 闭环 |
| **P17–P19** | 黄 | `5%` 探索 / `95%` 最优 → `22 GB → 5.6 GB` (`uint8`) → `y` + Huber 更新 → **交棒沈** |
| **P20–P21** | 沈 | 参考分 (`-20.7 / +9.3 / 18.9`) + 2.5M (`-6.72`) vs 5M (`+15.36`) + TF32=OFF `4/4` → **4×4 实机 6× 矩阵 + 真实曲线同步爬升至 `+15.36`** |
| **P22–P25** | 沈 | 冻结 5M DQN 训挑战者 → `79,484` 示范 + 24 维几何 + MLP (`98.09%`) → **`258/300` (86%) + 右侧 `21:2` 真实后半段录像** → 目标升级 `min Score(冻结 DQN)` |
| **P26–P29** | 沈 | 同一球路 Q 值 → 同状态克隆双分支（左拍合法 8 步上移）→ 球路未变 Q 值翻转漏球 → **`61–64/64` + `14 负转胜 / 5 胜转负 / 45 不变`** → **交棒陈** |
| **P30–P33** | 陈 | 旧单人 0 负分 → Indago 适配 31 宏 / 7 特征 / `88.0%` 基线 → Random `25–28/31` → Guided `1–5/31` (`574/576`, 零回档) → 抛等帧悬念 |
| **P34–P38** | 陈 | `4,500` 局 (`90.7/88.7/97.7%` vs `88.0%`) → 等帧 (±3 帧, 8510 万帧) `+1.3/+1.0/+1.7 pp` 全跨 0 (T2 Random `+9.7` 探索异常) → 31 宏 `574/576` 解释 → 金句三课 → 分工与 Q&A |
