# MIAE01 38 步定稿版 PPT — ELI5 逐页细致拆解与英文演讲稿

> **适用版本**：`MIAE01-Final-Presentation-LivingPong-38step.pptx`（共 38 步，设计总时长 `19:20`，B1–B2 语速 `100 wpm`，约 `1,700` 词）
> **怎么用这份文档**：
> - **ELI5 大白话**：先用最通俗的语言让你自己 100% 搞懂这一页在讲什么、为什么放在这里、画面上在演什么。
> - **英文演讲稿（Spoken Script）**：全短句、好发音、不绕口，`/` 表示自然停顿换气，直接照读就能稳稳控在 19:20。
> - **翻页提示（Click Cue）**：明确告诉你什么时候按下一页。

---

## 第一棒：黄俊皓（P1–P19 · 0:00–6:25 · 约 575 词）
> **核心任务**：把“像素 → RL → DQN → 三段核心代码机制”像讲故事一样带起来，让 CS 本科同学秒懂且觉得高级。

---

### P1 / 38 · 封面（静态 · 0:00–0:25 · ~30 词）
- **画面内容**：大标题 *Can a Machine Learn Pong from Pixels Alone?* + 中央双轨球场示意图 + 底部 5-Act 路线条 + 三人姓名。
- **ELI5 大白话**：开场 25 秒定调——我们不是只跑通了一个游戏 AI，而是演了一部 5 幕剧：先教机器从零看像素学会打乒乓球（单人线），再派一个遵守规则的对手去戳它的弱点（双人线）。
- **英文演讲稿**：
  > "Hello everyone. / Can a machine learn Atari Pong from raw pixels alone? / Today, we share our five-act story: / replicating Nature DQN in single-player Pong, / and testing it against a legal two-player challenger."
- **中文对照**：大家好。一台机器能只靠原始像素学会打雅达利乒乓球吗？今天我们讲一个五幕故事：在单人 Pong 里复现 Nature DQN，并在双人合法对抗中检验它的弱点。

---

### P2 / 38 · Act 1A · 什么是强化学习 & Pong 规则（`s01` Beat 1 · 0:25–0:45 · ~26 词）
- **画面内容**：标题 *What is Reinforcement Learning?* + 空白球场 + 顶部清晰的 **Pong Rules 条**（右拍 AI vs 左拍内置电脑，先赢 21 分获胜，得分 +1 / 失分 −1）+ 底部悬念问句。
- **ELI5 大白话**：先用 10 秒把游戏规则说透，免得后面观众分不清左右拍谁是谁。记住：**右边蓝色球拍是我们教的 AI，左边是电脑对手，先拿 21 分赢**。
- **英文演讲稿**：
  > "Let's start with Atari Pong. / Our AI controls the blue paddle on the right. / Scoring gives plus one, conceding gives minus one, / and the first to twenty-one wins. / How does it learn with zero rules?"

---

### P3 / 38 · 实时对打循环（`s01` Beat 2 · 0:45–0:58 · ~16 词）
- **画面内容**：无文字，球在球场上流畅来回弹跳（循环播放）。
- **ELI5 大白话**：给观众 10 秒看清球拍和球是怎么动的，顺便过渡到下一个镜头（放大右边球拍）。
- **英文演讲稿**：
  > "Watch one rally. / Nobody writes if-else rules for ball speed or bounce angles. / It must learn purely by trial and error."

---

### P4 / 38 · 认识 Agent（`s01` Beat 3 · 0:58–1:12 · ~18 词）
- **画面内容**：镜头拉近到右边蓝色球拍，左边压暗，球拍上下出现 `UP / DOWN` 动作箭头。
- **ELI5 大白话**：把右边蓝色球拍单独拎出来：在强化学习里，这个做决定的“大脑”就叫 **Agent（智能体）**，它能做的事很简单——往上、不动、往下。
- **英文演讲稿**：
  > "Zooming in, / this right blue paddle is our Agent. / At every step, / it simply decides whether to move up, stay, or down."

---

### P5 / 38 · Agent 与 Environment 分离（`s01` Beat 4 · 1:12–1:26 · ~18 词）
- **画面内容**：球场移到左侧，球拍变形成 `Agent` 节点，整个球场外框变形成 `Environment` 节点。
- **ELI5 大白话**：把世界一分为二：自己控制的球拍叫 **Agent**，剩下的所有东西（球、对手、墙壁物理规则、记分板）统称 **Environment（环境）**。
- **英文演讲稿**：
  > "Pulling back, / the paddle is the Agent, / and everything else—the ball, opponent, and game physics—is the Environment."

---

### P6 / 38 · 闭环交互 `s_t → a_t → r_t`（`s01` Beat 5 · 1:26–1:50 · ~34 词）
- **画面内容**：三条彩色弧线连接 Agent 和 Environment：青色 `State s_t`（处理后的画面）、蓝色 `Action a_t`（动作）、黄色 `Reward r_t`（+1 / 0 / −1）。
- **ELI5 大白话**：强化学习的本质就是“看画面 → 出动作 → 拿反馈”的死循环。环境给一张当前屏幕图 $s_t$，AI 选动作 $a_t$，得分拿 $+1$、丢分拿 $-1$、普通过程拿 $0$。
- **英文演讲稿**：
  > "They talk in a continuous loop. / The Environment sends a State, s-t—a processed game screen. / The Agent picks an Action, a-t. / Then it receives a Reward, r-t: / plus one, minus one, or zero."

---

### P7 / 38 · 实时得分与累积回报 `G`（`s01` Beat 6 · 1:50–2:06 · ~26 词）
- **画面内容**：AI 击球得分（0 → 1），飘出的 `+1` 变形为公式 $G = r_1 + r_2 + r_3 + \dots$。
- **ELI5 大白话**：AI 的目标不是只顾眼前这一帧，而是要把未来所有回合能拿到的分加起来——这就是累积回报 $G$。
- **英文演讲稿**：
  > "Watch it score a point and earn plus one. / Its real goal is not just one lucky hit, / but the total sum of future rewards: / G equals r-1 plus r-2 plus r-3."

---

### P8 / 38 · 折扣因子 `γ = 0.99`（`s01` Beat 7 · 2:06–2:22 · ~30 词）
- **画面内容**：滑块从 `1.00` 滑到 `0.99`，右边 4 根柱子（延迟 0、+1、+50、+200 步）实时降到 `1.00 / 0.99 / 0.61 / 0.13`，下方公式变形加上 $\gamma$。
- **ELI5 大白话**：现在到手的一分，肯定比 200 步以后虚无缥缈的一分更值钱！所以每往后推一步就乘个 `0.99` 打折——200 步后权重只剩 `0.13`，这个打折系数叫 **$\gamma$**。（口播只念 `1.00` 和 `0.13`，不要念一堆小数！）
- **英文演讲稿**：
  > "Should a point now and a point two hundred steps later count the same? / No—nearer rewards are more certain. / We shrink future weight by 0.99 each step, / from 1.00 down to 0.13. / That is discount factor gamma."

---

### P9 / 38 · 视觉真相：`84×84` 像素矩阵（`s01` Beat 8 · 2:22–2:35 · ~22 词）
- **画面内容**：把球场一小块放大成 `7×7` 灰度数字热力图（0–255），标明全图是 `84×84` 灰度像素，引出 `→ DQN`。
- **ELI5 大白话**：给观众揭晓难点——人眼看到的是“球和拍”，但 AI 看到的只是一张 `84×84` 的纯数字矩阵！怎么从这堆数字里算出该按哪个键？这就引出 **DQN**。
- **英文演讲稿**：
  > "Here is the catch: / the Agent never sees clean ball coordinates—only an 84-by-84 grid of pixel numbers. / How do we map pixels to actions? / Deep Q-Networks."

---

### P10 / 38 · Act 1B · 单帧歧义（`s02` Beat 1 · 2:35–2:50 · ~22 词）
- **画面内容**：一张静止的 Pong 截图，球周围冒出四个问号箭头（往哪飞？）。
- **ELI5 大白话**：只给你看一张定格照片，你根本不知道球是往左飞还是往右飞、飞得快还是慢。
- **英文演讲稿**：
  > "First problem: / from a single frozen screenshot, / you cannot tell which way the ball is moving, / or how fast it is going."

---

### P11 / 38 · 4 帧堆叠（`s02` Beat 2 · 2:50–3:05 · ~22 词）
- **画面内容**：连续 4 张 `84×84` 画面叠在一起，球的位置连成一条有方向的残影轨迹。
- **ELI5 大白话**：解决办法超直观：把最近连续 4 帧像连环画一样叠起来（`4×84×84`），球的方向和速度一眼就看出来了！
- **英文演讲稿**：
  > "The fix is simple: / we stack four consecutive frames together. / Now the ball leaves a short trail, / so both direction and velocity are visible."

---

### P12 / 38 · Nature CNN 映射到 6 个 Q 值（`s02` Beat 3 · 3:05–3:28 · ~36 词）
- **画面内容**：`4×84×84` 像素流经 3 层卷积（Conv）+ 全连接（FC），最终输出 6 根柱子，代表 6 个按键的 Q 值。
- **ELI5 大白话**：像素组合太多，传统查表（Q-table）根本存不下；用 **CNN** 扫局部图形（权值共享、不管球在屏幕哪儿都能认出来），直接输出 6 个合法按键的“预期未来总分”，也就是 **Q 值**。
- **英文演讲稿**：
  > "A classic Q-table cannot store millions of pixel states. / Instead, Nature DQN uses a Convolutional Neural Network. / Thanks to local filters and shared weights, / it reads the four-frame stack / and outputs six Q-values—the expected discounted return for each action."

---

### P13 / 38 · 为什么需要 Experience Replay（`s02` Beat 4 · 3:28–3:48 · ~32 词）
- **画面内容**：连续相邻的游戏帧流进一个经验池，然后随机抽出一小批（mini-batch）去训练网络。
- **ELI5 大白话**：如果一边玩一边按时间顺序学，相邻画面几乎一模一样，网络学完左边就把右边全忘了。把经历存进“错题本（Replay Buffer）”打乱随机抽题复习，就能大幅降低时间相关性。
- **英文演讲稿**：
  > "Training directly on sequential frames is unstable, / because consecutive screens look almost identical. / Experience Replay stores past transitions in a 200-thousand buffer / and samples random mini-batches to reduce temporal correlation."

---

### P14 / 38 · 为什么需要 Frozen Target Network（`s02` Beat 5 · 3:48–4:10 · ~36 词）
- **画面内容**：在线网络 $\theta$ 不断更新，而目标网络 $\theta^-$ 被冰冻锁住，每隔 `10,000` 次梯度更新才同步一次权重。
- **ELI5 大白话**：如果一边用自己猜的答案当标准答案、一边改自己，就像“狗追自己的尾巴”，训练会乱抖。所以我们把标准答案网络 $\theta^-$ 冻住，每更新 1 万步再抄一次新权重，目标就稳多了。
- **英文演讲稿**：
  > "Second stability trick: / if the network chases a target that moves every single step, / training oscillates. / So we freeze a separate Target Network, theta-minus, / and sync it only every ten thousand gradient updates."

---

### P15 / 38 · 奖励裁剪与 2×2 工程拼图（`s02` Beat 6 · 4:10–4:28 · ~28 词）
- **画面内容**：奖励裁剪 `[-1, +1]` + 四大核心组件（4-Frame Stack / CNN / Replay / Target Net）拼合展示。
- **ELI5 大白话**：再加上把奖励统一裁到 `[-1, +1]`，Nature DQN 的四块拼图就全齐了。
- **英文演讲稿**：
  > "Combine four-frame stacking, a CNN, Experience Replay, a frozen Target Network, / and reward clipping to minus-one, zero, plus-one. / Together, they turn raw pixels into a stable learner."

---

### P16 / 38 · 架构闭环收束（`s02` Beat 7 · 4:28–4:45 · ~20 词）
- **画面内容**：整体 DQN 训练闭环高亮收束。
- **ELI5 大白话**：过渡句：概念讲完了，接下来花 1 分半，直接看这三段核心代码在真实训练里是怎么跑起来的！
- **英文演讲稿**：
  > "That is the big picture. / Now let's zoom into three real code mechanisms from our PyTorch implementation."

---

### P17 / 38 · 代码流 #1：`select_action` $\varepsilon$-Greedy（`s14_3b1b_master_flow` · 4:45–5:20 · ~50 词）
- **画面内容**：右侧 8 行 Python 代码逐行高亮，左侧 0–1 概率带分成 Explore（$\varepsilon=0.05$）和 Exploit（$1-\varepsilon=0.95$），随机数 $u$ 落点动态驱动球拍动作。
- **ELI5 大白话**：这就是我们最满意的那段代码动画！AI 选动作不是死脑筋永远选 Q 值最大的：掷一个 0 到 1 的随机数 $u$，95% 的概率选当前最优动作（Exploit），留 5% 的概率随机试探新动作（Explore），防止卡死在局部最优。
- **英文演讲稿**：
  > "First, epsilon-greedy action selection. / We draw a uniform random number u between zero and one. / With probability epsilon—five percent—it explores a random action. / Otherwise, ninety-five percent of the time, / it exploits the highest Q-value, / moving the paddle up to intercept the ball."

---

### P18 / 38 · 代码流 #2：`uint8` Replay Buffer 省 4× 内存（`s16_3b1b_replay_buffer_flow` · 5:20–5:50 · ~45 词）
- **画面内容**：环形缓冲区 `pos = (pos + 1) % 200000` 写入 `uint8` 帧栈，抽 batch 送到 GPU 时才除以 `255.0` 转 `float32`，内存从 `22 GB` 降到 `5.6 GB`。
- **ELI5 大白话**：工程上的省内存神技：20 万条 `4×84×84` 图像如果直接存 `float32`，普通学生电脑 22 GB 内存直接爆掉；我们用 `uint8`（1 字节整数）存进环形数组，只占 5.6 GB，抽到 GPU 训练那一瞬间再除以 255 变小数！
- **英文演讲稿**：
  > "Second, memory engineering. / Storing 200 thousand four-frame stacks in float32 takes 22 gigabytes of RAM. / We store raw uint8 bytes in a ring buffer—cutting host memory four-fold to 5.6 gigabytes—/ and only divide by 255 on the GPU when sampling a batch."

---

### P19 / 38 · 代码流 #3：Bellman Target & Huber 更新（`s15_3b1b_q_update_flow` · 5:50–6:25 · ~50 词）
- **画面内容**：代码逐行算出 $y = r + \gamma \max Q_{\text{target}}$（发光目标线），算误差 $\delta = y - Q_{\text{pred}}$，经 Huber Clip 夹住极端误差，平滑拉升 $Q_{\text{pred}}$，最后同步 $\theta^- \leftarrow \theta$。
- **ELI5 大白话**：核心数学更新一目了然：用冻住的目标网络算出“理想分数线” $y$，对比当前预测 $Q$ 的差值 $\delta$，用 Huber 夹子防梯度爆炸，把预测柱往目标线拉近一点点。说完交棒给沈坤龙！
- **英文演讲稿**：
  > "Third, the Bellman update. / The frozen target network sets a glowing target y. / We measure the TD error delta, / clamp extreme outliers with Huber loss, / and pull our predicted Q-value smoothly toward y. / Now, Kunlong will show what happens when we actually train it."
- **翻页提示**：话音落地交棒给沈坤龙，翻到 **P20**。

---

## 第二棒：沈坤龙（P20–P29 · 6:25–12:35 · 约 510 词）
> **核心任务**：讲清复现结果（2.5M 不够 → 5M 全超人类）、工程复现细节，然后抛出“合法对手一戳就破”的因果惊天发现！

---

### P20 / 38 · Act 2 · 复现成绩一页总览（静态 · 6:25–7:15 · ~75 词）
- **画面内容**：左侧 Pong 参考分数谱（Random −20.7 / Human +9.3 / Nature DQN +18.9 ± 1.3）；右侧三大锚点（`+15.36` 5M 配对均值、`4× Less RAM`、`4/4 Exact` 关 TF32 复现）。
- **ELI5 大白话**：先亮总成绩单再看动画：原论文用 50M 帧跑出 18.9，人类测试员是 9.3。我们在学生级 GPU 上先训 2.5M 步还不够，延长到 5M 步后三个种子全飙到 +15.36 超过人类！顺带验证了关掉 CUDA TF32 后固定权重回放 4/4 完全一致。
- **英文演讲稿**：
  > "Thanks, Junhao. / Here is our single-player Pong replication at a glance. / On the left are the Nature 2015 references: / random scores minus 20.7, a human tester scores plus 9.3, / and Nature DQN reaches 18.9. / Under our fixed schedule, 2.5 million decisions fell short, / but extending to 5 million lifted all three seeds to plus 15.36—beating the human reference. / We also verified exact four-of-four fixed-weight replay once CUDA TF32 is turned off."

---

### P21 / 38 · Act 2 动画 · 0M 步：随机抽搐（`s19` Beat 1 · 7:15–7:40 · ~35 词）
- **画面内容**：左侧球场 AI 球拍原地乱抖漏球，右侧曲线停在 0M 处 `−20.7`。
- **ELI5 大白话**：眼见为实，看球拍从零开始怎么进化：第 0 步，网络权重全随机，球拍只会瞎抖，每局基本 0:21 惨败（−20.7）。
- **英文演讲稿**：
  > "Let's watch this learning curve come alive. / At zero steps, the network is random. / The right paddle twitches without tracking the ball, / scoring minus 20.7—basically losing every rally."

---

### P22 / 38 · Act 2 动画 · 2.5M 步：主档仍低于人类（`s19` Beat 2 · 7:40–8:15 · ~48 词）
- **画面内容**：球拍开始能接慢球但漏快球，右侧曲线升至 2.5M 处 `−6.72`。
- **ELI5 大白话**：训到 2.5M 步（约 10M 原始帧），AI 会接慢球了，但遇到快球和大角度还是漏。三颗种子主档均分 `−6.72 ± 13.17`（跨 3 种子样本标准差），虽然比随机强，但离人类 `9.3` 还差一大截。
- **英文演讲稿**：
  > "By 2.5 million decisions—our primary three-seed archive—/ the agent tracks slow shots but still misses fast angles. / Across three seeds, the mean score is minus 6.72, / well above random, / yet still far below the 9.3 human line."

---

### P23 / 38 · Act 2 动画 · 5.0M 步：同机配对全超人类（`s19` Beat 3 · 8:15–8:50 · ~48 词）
- **画面内容**：球拍利落反击得分，右侧曲线强势冲破金色 `+9.3` 人类线，定格 `+15.36 ± 4.61`。
- **ELI5 大白话**：把同一批 4070 轨迹从 2.5M 继续训到 5.0M 步，奇迹出现了：中点 `−14.50` 一路暴涨 `+29.86` 分，均值达到 `+15.36`，三条轨迹全部越过人类线 `+9.3`！（注意说“延长训练在该方案下有效”，不说绝对化大话）
- **英文演讲稿**：
  > "When we extend the exact same three RTX 4070 trajectories from 2.5 to 5 million decisions, / everything flips. / The paddle intercepts crisply, / jumping nearly 30 points to plus 15.36. / All three matched seeds clear the published human reference of 9.3."

---

### P24 / 38 · Act 2 动画 · 抛出鲁棒性悬念（`s19` Beat 4 · 8:50–9:15 · ~34 词）
- **画面内容**：展示训练成果总结条 + 底部抛出下一幕问题：*它真的稳健吗？如果对面换成合法双人对手呢？*
- **ELI5 大白话**：故事的第一个转折点来了！按普通课程项目做到这里就结束了——但我们多问了一句：这个 +15.36 的“单人冠军”被冻住后，面对一个全新的、完全遵守规则的对手，还稳吗？
- **英文演讲稿**：
  > "So longer training clearly helped under our schedule. / Usually, a replication project stops here. / But we asked a harder question: / is this frozen 5M champion truly robust / if we change the opponent?"

---

### P25 / 38 · Act 3 动画 · 冻结 5M 冠军进双人球场（`s18` Beat 1 · 9:15–9:40 · ~38 词）
- **画面内容**：单个双人球场，右侧标着 `5M DQN [FROZEN]`，稳定回球。
- **ELI5 大白话**：进入双人环境！把刚训好的 5M DQN 权重彻底冻住放在右边（$\varepsilon=0.05$），左边换成我们基于像素几何训练的合法学生对手——只按合法按键，不改内存、不作弊。
- **英文演讲稿**：
  > "Welcome to Act 3. / We freeze our 5M DQN champion on the right, / and place a legal student opponent on the left. / No memory hacks, no illegal moves—only standard paddle actions. / All ordinary points and serve penalties are tracked separately."

---

### P26 / 38 · Act 3 动画 · 平行宇宙同状态分叉（`s18` Beat 2 · 9:40–10:15 · ~48 词）
- **画面内容**：屏幕一分为二（上下两个完全一样的球场）：上面是普通开局（Baseline），下面是完全相同开局下左侧只改 8 步合法动作。
- **ELI5 大白话**：先说清楚怎么证明因果！单看一段 21:2 录像不能证明是左侧某种动作害 AI 输的。所以我们做了一个“平行宇宙”实验：把整个模拟器状态、4 帧栈和随机数流原封不动克隆两份，唯一区别就是下面宇宙里左拍做了 8 步不同的合法移动。
- **英文演讲稿**：
  > "A single highlight video—even a 21-to-2 win—cannot prove causation. / So we built a same-state fork. / Both top and bottom worlds start from the exact same emulator state, / four-frame stack, and random stream. / The only change is eight legal moves by the left paddle."

---

### P27 / 38 · Act 3 动画 · Q 值交叉反转，球路未变先变招（`s18` Beat 3 · 10:15–10:50 · ~48 词）
- **画面内容**：下面宇宙里球还没飞过来、球路完全没变，但因为左拍像素变了，右侧冻结 DQN 的 Q 值柱子直接交叉反转，右拍反向跑偏漏球！
- **ELI5 大白话**：最震撼的一幕！球还在远处飞、轨迹根本一模一样，仅仅因为左边球拍在画面里的位置变了，右边冻结 DQN 看到的 `84×84` 像素变了，它的 Q 值排序瞬间翻转，自己跑偏把球漏了！
- **英文演讲稿**：
  > "Watch closely. / Even before the ball trajectory changes at all, / the left paddle's pixels enter the frozen DQN's 84-by-84 view. / Its internal Q-values flip right here, / causing the champion to change its action / and miss a shot it normally returns."

---

### P28 / 38 · Act 3 动画 · 规模化因果结论（`s18` Beat 4 · 10:50–11:25 · ~41 词）
- **画面内容**：大数字高亮 `61–64 / 64` 家族动作改写。
- **ELI5 大白话**：这不是偶发个例！我们在 64 个独立开局里重复这个平行宇宙实验，结果在球路出现任何变化之前，有 **61 到 64 个开局里**，右侧冻结 AI 的动作都被左拍合法移动改写了。
- **英文演讲稿**：
  > "This is not a one-off glitch. / Across 64 independent opening families, / legal left-paddle moves rewrite the frozen DQN's actions / in 61 to 64 cases—/ before the ball path even diverges."

---

### P29 / 38 · Act 3 代码流：64 平行环境因果隔离（`s17_3b1b_parallel_pong_flow` · 11:25–12:35 · ~95 词）
- **画面内容**：代码逐步克隆 `s0` 到 64 个并行环境 → 左拍执行 8 步合法宏 → 右侧 `dqn.act()` 出现 `61–64 / 64` 动作偏移 → 最终单球净反转柱图：`14 负→胜 · 5 胜→负 · 45 不变`。
- **ELI5 大白话**：用代码把严谨性讲实：克隆完整状态 `s0`、只换左拍 8 步合法宏、严格恢复 RNG。最终按“下一普通分”算账：`Constant UP` 相对普通学生有 **14 次把输打成赢**、**5 次把赢打成输**、**45 次不变**（而交替抖动 vs 连续按键的差异区间跨零，不能说抖动更好）。说完交棒给陈博文！
- **英文演讲稿**：
  > "Here is the exact causal pipeline in code. / We snapshot the full emulator state s-zero, / restore it across 64 parallel families, / and apply an eight-step legal macro on the left. / In 61 to 64 families, the frozen DQN shifts its action. / Measured by the next ordinary point, / a constant-up macro flips 14 losses into wins, 5 wins into losses, and leaves 45 unchanged. / Meanwhile, alternating versus blocked moves show intervals crossing zero. / So legal moves can steer a frozen policy—/ can we search for useful ones systematically? / Over to Bowen."
- **翻页提示**：交棒给陈博文，翻到 **P30**。

---

## 第三棒：陈博文（P30–P38 · 12:35–19:20 · 约 615 词）
> **核心任务**：讲清怎么把 Indago 迁移到双人 Pong 搜索弱点，再用 5 页递进式数据页上演“先扬后抑”的科学反转与高水准收官！

---

### P30 / 38 · Act 4 动画 · 88% 基线与 31 合法开局宏（`s20` Beat 1 · 12:35–13:15 · ~55 词）
- **画面内容**：左侧双人球场 + 右侧 31 根柱子代表 31 个合法开局动作宏 + 底部大数字 `88.0%`（未改学生基线胜率）。
- **ELI5 大白话**：先交待背景：在旧单人版里我们试过找失败开局，结果 100 开发 + 200 候选池里 0 个负分，没法做失败排序；于是我们把 **Indago** 的“代理模型引导搜索”思路迁移到双人合法开局宏上——总共有 **31 个合法开局宏**，而且注意，不加任何搜索时，未改学生基线对冻结 5M DQN 已经能赢 **88.0%**！
- **英文演讲稿**：
  > "Thanks, Kunlong. / In single-player Pong, our legacy failure search found zero negative games, / so we adapted Indago's surrogate-guided search to two-player legal openings. / The challenger chooses from 31 legal opening macros, / using only 7 live pixel-geometry features. / Notice our starting baseline: / the unchanged student already wins 88 percent of matches against frozen 5M DQN."

---

### P31 / 38 · Act 4 动画 · 随机搜索覆盖 25–28 / 31（`s20` Beat 2 · 13:15–13:50 · ~50 词）
- **画面内容**：左侧左拍虚影上下移动并射出多条扇形开局球路，右侧 31 根柱子几乎全亮起青色，大数字变 `25–28 / 31`。
- **ELI5 大白话**：画面里左拍的虚影展示了不同的合法开局站位和扇形回球角度。如果用最朴素的随机搜索（Random Search）去试，因为一共只有 31 个宏，每一轮随机搜索就已经能把其中 **25 到 28 个**全试一遍！
- **英文演讲稿**：
  > "Each macro shifts the left paddle's opening motion, / creating different legal opening trajectories. / First, watch uniform random search. / Because the entire space has only 31 macros, / random search already covers 25 to 28 distinct macros in every run."

---

### P32 / 38 · Act 4 动画 · 代理引导搜索塌缩到 1–5 / 31（`s20` Beat 3 · 13:50–14:25 · ~50 词）
- **画面内容**：左拍被珊瑚红光圈锁定在少数位置，右侧 31 根柱子里只亮起 1–5 根红色高柱，大数字变成 `1–5 / 31` + `574/576 identical picks`。
- **ELI5 大白话**：轮到代理模型（Surrogate）上场：它先用廉价模型预测哪个宏比普通学生更赚，再用离线回档去真机确认，然后训练在线选择器（Option Selector，正式打全场比赛时**零回档、纯实时**）。但有意思的是，代理搜索和爬山法（HC）几乎每次都锁死在相同的 **1 到 5 个**热门宏上！
- **英文演讲稿**：
  > "Next, Indago trains a cheap surrogate to predict paired improvement, / confirms top picks offline with rollback, / and trains a real-time Option Selector—with zero rollback during final matches. / Yet guided search quickly locks onto just 1 to 5 favorite macros, / matching plain sampling in 574 of 576 decisions."

---

### P33 / 38 · Act 4 动画 · 亮眼胜率与悬念转场（`s20` Beat 4 · 14:25–14:55 · ~45 词）
- **画面内容**：展示 `90.7% / 88.7% / 97.7%` 胜率徽章，底部抛出悬念问句：*但如果把搜索花掉的每一帧都算进去呢？*
- **ELI5 大白话**：到这儿为止，Indago 辅助后的胜率飙到 88.7% 到 97.7%，看上去大获全胜。停一秒抛悬念：我们还没算搜索本身花掉的模拟器帧数！进 Act 5 揭晓真相！
- **英文演讲稿**：
  > "On paper, Indago-assisted challengers hit 88.7 to 97.7 percent win rates. / Sounds like a clear win, right? / Wait—search itself costs extra simulator frames. / What happens when we count every single frame fairly?"

---

### P34 / 38 · Act 5.1 · 表面结果：4,500 局高胜率（静态 · 14:55–15:50 · ~85 词）
- **画面内容**：左侧超大清晰柱状图（3 个 5M Target × Ordinary / Random / Indago 三主臂 + 88.0% 金色基线）；右侧 3 大数字锚点（`88.7%–97.7%`、`4,500 / 4,500`、`88.0%`）。
- **ELI5 大白话**：先把正面数据扎实讲清：我们一共跑了 **4,500 场完整双人对局**（27 次训练 / 45 个冻结检查点 × 100 个封闭测试家族，另有 600 场参考局），全部自然完赛、0 超时、0 左侧发球罚分。三个目标上 Indago 分别拿到 **90.7%、88.7%、97.7%**——但请盯住那条金色虚线：未改学生基线本身就高达 **88.0%**！
- **英文演讲稿**：
  > "First, look at the raw results across 4,500 complete two-player matches—/ covering 100 held-out opening families against three frozen 5M DQN targets. / Every single match finished naturally, with zero timeouts and zero left serve penalties. / Indago-assisted agents win 90.7, 88.7, and 97.7 percent of matches. / However, notice the gold dashed line: / the unchanged student baseline already wins 88 percent without any search at all. / So how much did Indago truly add?"

---

### P35 / 38 · Act 5.2 · 全篇大反转：按等帧拉齐后净增益归零（静态 · 15:50–16:50 · ~95 词）
- **画面内容**：左侧大号等帧森林图（红色 `0 pp` 竖线极其醒目，上方绿色 3 条 Indago 误差棒全部跨过 0 线，下方对照 Random）；右侧 `~0 pp Δ` + 3 条演讲要点。
- **ELI5 大白话**：全篇最硬核的科学反转页！我们把普通在线学习延长，让它消耗和“Indago 辅助训练 + 完整搜索”**一模一样的模拟器帧数（误差不超过 3 帧，全研究共审计 8,512 万帧）**。结果一对比：Indago 的净增益分别是 **`+1.3`、`+1.0`、`+1.7` 个百分点，三条 95% 置信区间全部跨过 0！** 也就是说，表面的领先其实就是多花帧数换来的。（顺带诚实提一句：下方 Target 2 上 Random 的 `+9.7 pp` 是未校正的探索性离群结果，在 T1 和 T3 上都不成立。）
- **英文演讲稿**：
  > "Here is the plot twist. / To be fair, we extended ordinary learning to match the exact emulator frames used by assisted training plus search—/ within three frames, across 85 million audited frames. / Look at the green Indago intervals on the left: / plus 1.3, plus 1.0, and plus 1.7 percentage points. / All three 95-percent confidence intervals cross the red zero line. / Once every frame is counted, Indago shows no reliable net advantage. / For transparency, Random on Target 2 sits at plus 9.7, / but that is an unadjusted exploratory outlier not seen on Targets 1 or 3."

---

### P36 / 38 · Act 5.3 · 机制诊断：为什么没能进一步加速？（静态 · 16:50–17:45 · ~85 词）
- **画面内容**：左侧两张清晰大图（`574/576` 99.7% 重合条 + `25–28` vs `1–5` 宏覆盖条）；右侧三大锚点（`31`、`574/576`、`1–5`）。
- **ELI5 大白话**：科学报告最加分的一步不是只说“没提升”，而是解释**为什么没提升**！原因一针见血：我们的合法开局搜索空间只有 **31 个宏**，太小了——普通采样能把 31 个全评一遍，所以爬山法（Hill Climbing）在 **574 / 576 次决策（99.7%）** 里选的跟普通采样一模一样；而代理引导反复锁在 **1–5 个**热门宏上，反而没有随机搜索（覆盖 25–28 个）多样。
- **英文演讲稿**：
  > "Why didn't Indago accelerate learning further? / The diagnostic makes it crystal clear. / Our entire search space has only 31 legal macros. / Plain sampling already evaluates all 31, / so Hill Climbing agrees with sampling in 574 out of 576 decisions—99.7 percent identical. / Meanwhile, guided search collapses onto just 1 to 5 favorite macros per run, / while uniform random search already covers 25 to 28. / In a small space, local search has almost no headroom left."

---

### P37 / 38 · Act 5.4 · 一句话总领与未来方向（静态 · 17:45–18:40 · ~90 词）
- **画面内容**：上方居中大号斜体金句，下方 3 列无框支柱（`01 Match Budgets Honestly` / `02 Verify Causality & Numerics` / `03 What Comes Next`）。
- **ELI5 大白话**：全篇拔高收尾！先缓缓念出中间那句让人记住的话，再快速用 3 条把 20 分钟串成闭环：第一，算账要公平（5M 预算打赢人类、等帧对照看清真实增益）；第二，因果与数值要核实（61–64/64 合法改写、关 TF32 恢复 4/4）；第三，未来把 31 宏扩大并加入多样性探索，继续用等帧基准检验。
- **英文演讲稿**：
  > "If you remember one sentence from our talk, let it be this: / A high benchmark score is only Act 1—/ freeze the champion, poke it with a legal challenger, and count every frame honestly. / Three takeaways connect our whole study: / First, match budgets honestly—5M steps beat Human, while equal frames reveal true search gain. / Second, verify causality and numerics—legal moves flip frozen actions, and TF32 off restores exact replay. / Third, next steps: expand beyond 31 macros with diversity-aware search under equal-frame controls."

---

### P38 / 38 · 致谢、分工与学术诚信（静态 · 18:40–19:20 · ~60 词）
- **画面内容**：左栏三人真实分工；右栏 Nature 2015、TOSEM 2024 Indago、开源库、双课共享证据与 AI 辅助/人工核验声明；底部 *Ready for Q&A*。
- **ELI5 大白话**：最后 40 秒干净利落收尾：致谢经典论文与工具，报一下三人各自负责的模块，透明声明周六和周一两门课共享同一份版本化 Pong 证据（实验只计一次）以及所有指标均经人工核验，微笑欢迎提问！
- **英文演讲稿**：
  > "Finally, our credits and integrity note. / Junhao built the Replay Buffer, Trainer, and Act 1. / Kunlong built Environments, the 5M extension, and Acts 2 to 3. / I built the QNetwork, causal and Indago audits, and Acts 4 to 5. / Our Saturday DQN and Monday Indago projects share one versioned Pong archive, counted once. / AI assisted with drafts and visuals, while every metric is human-verified. / Thank you—we are ready for your questions."
