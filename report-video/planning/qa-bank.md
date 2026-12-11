# MIAE01 38 步定稿版 — 高频课堂 Q&A 备战题库（聚焦基础 · 公式 · 技术流程）

> **定位**：砍掉偏门审计题，只留老师和助教在机器学习课程答辩中**真正最常问的 15 道核心题**——覆盖 **RL 基础知识（6 题）**、**核心公式（4 题）**、**代码与实验流程（5 题）**。
> **英文风格**：与口语演讲稿完全一致，**高中/四级高频短句**，每题只需 **15–25 秒**，背下 3 句话就能稳答。

---

## 快速分工表

| 分组 | 对应页码 | 建议主答人 | 题号 |
| :--- | :---: | :---: | :---: |
| **一、RL 与 DQN 基础知识** | P2–P15 | 黄俊皓 | Q1–Q6 |
| **二、核心数学公式与直觉** | P7–P19 | 黄俊皓 / 陈博文 | Q7–Q10 |
| **三、技术流程与实验设计** | P17–P36 | 沈坤龙 / 陈博文 | Q11–Q15 |

---

## 一、RL 与 DQN 基础知识（Q1–Q6）

### Q1. 在 Pong 里，Agent、Environment、State、Action、Reward 分别是什么？
- **可能问法**：*"Can you briefly define the Agent, Environment, State, Action, and Reward in your Pong setup?"*
- **跳页**：P4–P6
- **中文直觉**：右蓝拍是 Agent，其余一切是 Environment；State 是 4 帧灰度图，Action 是上/停/下，Reward 是得分 `+1`、失分 `-1`、其余 `0`。
- **极简英文口语答（~18s）**：
  > "The **Agent** is the blue paddle on the right. Everything else—the ball, the walls, and the other paddle—is the **Environment**. The **State** is four gray game frames. The **Action** is moving up, down, or staying still. And the **Reward** is plus one for scoring, minus one for missing, and zero otherwise."

---

### Q2. 为什么一定要把 4 帧叠在一起，不能只输入 1 帧？
- **可能问法**：*"Why do you stack 4 frames instead of feeding just 1 frame to the network?"*
- **跳页**：P10–P11
- **中文直觉**：单张图只看得到球的位置，看不到球的**运动方向和速度**（不满足马尔可夫性）；叠 4 帧后球会拖出轨迹，CNN 直接就能看出方向和快慢。
- **极简英文口语答（~18s）**：
  > "From one single frame, we can only see **where** the ball is. We cannot tell **which way** it is moving, or how fast it is going. Stacking four frames leaves a short trail, so the network can easily see both direction and speed."

---

### Q3. 为什么用 CNN，而不用传统的 Q-Table 或普通全连接网络（MLP）？
- **可能问法**：*"Why use a CNN here instead of a Q-table or a standard MLP?"*
- **跳页**：P9, P12
- **中文直觉**：`84×84` 像素组合太多，Q-table 根本存不下；MLP 参数太大且不懂空间位置；CNN 用卷积核滑窗共享权重，特别适合从图像里找球和球拍。
- **极简英文口语答（~20s）**：
  > "An 84-by-84 pixel screen has way too many possible images for a Q-table. An MLP has too many parameters and does not understand image space well. A **CNN** shares weights across the screen, so it can spot the ball and paddles anywhere easily."

---

### Q4. 什么是 $\varepsilon$-Greedy（探索与利用）？训练时为什么不能把 $\varepsilon$ 设为 0？
- **可能问法**：*"What is epsilon-greedy, and why can't we set epsilon to zero during training?"*
- **跳页**：P17
- **中文直觉**：$\varepsilon$ 概率随机乱试（Exploration 探索），$1-\varepsilon$ 概率选当前 Q 值最高的动作（Exploitation 利用）。如果 $\varepsilon=0$，AI 早期瞎蒙到一个笨动作就会一直重复，永远学不到更好的打法。
- **极简英文口语答（~20s）**：
  > "Epsilon-greedy balances trying new moves and using the best move we know. With probability **epsilon**, the AI picks a random action to explore. Otherwise, it picks the highest Q-value. If epsilon is zero, the AI gets stuck early and never discovers better moves."

---

### Q5. 为什么需要 Experience Replay（经验回放）？不用会怎样？
- **可能问法**：*"Why do we need Experience Replay? What happens if we train online without it?"*
- **跳页**：P13
- **中文直觉**：游戏连续帧长得几乎一模一样（高度时间相关），直接按顺序喂给神经网络会导致权重剧烈震荡、学了后面忘了前面；存进 20 万步记忆盒再随机抽 batch，就打破了相关性。
- **极简英文口语答（~20s）**：
  > "Consecutive game frames look almost the same, so they are strongly correlated. If we train on them in order, the network becomes very unstable and forgets old lessons. **Experience Replay** stores 200,000 past steps and samples random batches to break that correlation."

---

### Q6. 为什么需要一个冻结的 Target Network（目标网络）？每一步都同步会怎样？
- **可能问法**：*"Why do we keep a frozen Target Network instead of using the same network for both prediction and target?"*
- **跳页**：P14, P19
- **中文直觉**：Q-learning 是“自己给自己当老师”（用网络算出的值当作学习目标）。如果老师每步也在变，就像追一个乱跑的靶子，训练很容易发散；冻结一份拷贝，每 10,000 次更新才同步一次，靶子就稳了。
- **极简英文口语答（~20s）**：
  > "In Q-learning, the network learns from its own guesses. If we use the same network for both the guess and the target, the target moves every step—like chasing a moving target. Keeping a **frozen copy** and updating it every 10,000 updates keeps training steady."

---

## 二、核心数学公式与直觉（Q7–Q10）

### Q7. 解释一下折扣回报公式 $G_t = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots$，为什么 $\gamma = 0.99$？如果 $\gamma = 0$ 会怎样？
- **可能问法**：*"Can you explain the discounted return formula and why you chose gamma equals 0.99?"*
- **跳页**：P7–P8
- **公式**：
  $$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$
- **中文直觉**：$\gamma \in [0, 1)$ 决定 AI 有多看重未来。$\gamma = 0$ 表示只看眼前这一步（完全短视）；Pong 打一个球要几十步才能得分，所以选 `0.99`，让未来 200 步的权重平滑降到 `0.13`，既能看长远，又保证无穷级数收敛。
- **极简英文口语答（~22s）**：
  > "The formula adds up all future rewards, multiplying each later step by **gamma**. If gamma is zero, the AI only cares about the very next step and cannot plan ahead. In Pong, a rally takes many steps, so **0.99** lets the AI care about future points while keeping the total sum finite."

---

### Q8. 解释一下 DQN 的 Bellman 目标公式 $y = r + \gamma (1 - d) \max_{a'} Q_{\theta^-}(s', a')$，里面的 $(1 - d)$ 是干什么的？
- **可能问法**：*"Walk me through your Bellman target formula. What does $(1 - d)$ do?"*
- **跳页**：P19
- **公式**：
  $$y = r + \gamma (1 - d) \max_{a'} Q_{\theta^-}(s', a')$$
- **中文直觉**：$y$ 是“这一步实际拿到的奖励 $r$”加上“下一步能拿到的最高未来预估分 $\max Q$”。$d \in \{0, 1\}$ 是游戏结束标志（`done`）：如果游戏已经结束（$d = 1$），就没有未来了，$(1 - d) = 0$ 把后面整项清零，目标直接等于 $r$。
- **极简英文口语答（~22s）**：
  > "The target $y$ equals the immediate reward $r$, plus **gamma** times the best future Q-value from the frozen target network $\theta^-$. Here, $d$ is the **done** flag—it is 1 if the game ends, and 0 otherwise. So $(1 - d)$ turns off future rewards when the game is over."

---

### Q9. 什么是 TD Error（时序差分误差）？为什么用 Huber Loss 而不用普通的 MSE（均方误差）？
- **可能问法**：*"What is the TD error, and why use Huber loss instead of standard MSE loss?"*
- **跳页**：P19
- **公式**：
  $$\delta = y - Q_\theta(s, a), \qquad \mathcal{L}_{\text{Huber}}(\delta) = \begin{cases} \frac{1}{2}\delta^2 & |\delta| \le 1 \\ |\delta| - \frac{1}{2} & |\delta| > 1 \end{cases}$$
- **中文直觉**：TD error $\delta$ 就是“目标值 $y$ 减掉当前预测值 $Q_\theta$”。如果误差很大，MSE 平方后会把梯度炸飞；**Huber Loss** 在误差小时像 MSE（平滑好收敛），误差大时变成线性（梯度被封顶，防止权重炸掉）。
- **极简英文口语答（~22s）**：
  > "The TD error $\delta$ is simply the target $y$ minus our predicted Q-value. With standard **MSE**, a huge error gets squared and causes exploding gradients. **Huber loss** acts like MSE for small errors, and becomes linear for large errors—so training stays smooth and safe."

---

### Q10. 为什么要把 Reward 裁剪（Clip）到 $[-1, +1]$？
- **可能问法**：*"Why do you clip rewards to minus one and plus one?"*
- **跳页**：P15
- **中文直觉**：不同 Atari 游戏分值量级差几千倍（比如 Pong 一次 `+1`，别的可能 `+500`），把奖励统一裁到 `[-1, +1]` 能让同一套超参数（学习率、Huber 阈值）通用，同时避免梯度太大。在 Pong 里本身就是 `+1 / -1 / 0`，裁剪后刚好保持原样且严格对齐 Nature DQN 标准流程。
- **极简英文口语答（~18s）**：
  > "Atari games have very different score scales. Clipping all rewards to **minus one and plus one** keeps the Q-values and gradients in a safe range, so the same learning rate works reliably. In Pong, scores are already plus one or minus one, so this matches the standard Nature DQN recipe."

---

## 三、技术流程与实验设计（Q11–Q15）

### Q11. 请按顺序完整走一遍你们的 DQN 训练流程（从画面输入到网络更新）。
- **可能问法**：*"Can you walk us through one full step of your DQN training pipeline?"*
- **跳页**：P15–P19
- **中文直觉**：5 步串起来就是完整闭环：**预处理叠 4 帧 → $\varepsilon$-greedy 选动作交互 → 存进 Replay Buffer → 随机抽 batch 算 Bellman target $y$ → Huber loss 反向传播，每 10k 次更新同步 Target Network**。
- **极简英文口语答（~25s）**：
  > "First, we turn the screen into four gray 84-by-84 frames. Second, the agent picks a move using **epsilon-greedy** and plays one step. Third, we save $(s, a, r, s', d)$ into the **Replay Buffer**. Fourth, we sample a random batch and compute the Bellman target $y$ with the frozen target network. Finally, we update the main CNN with **Huber loss**, and copy weights to the target network every 10,000 updates."

---

### Q12. 你们的 `uint8` Replay Buffer 是怎么把内存从 22 GB 省到 5.6 GB 的？会不会掉精度？
- **可能问法**：*"How did you cut Replay Buffer RAM from 22 GB to 5.6 GB, and does it hurt accuracy?"*
- **跳页**：P18
- **中文直觉**：灰度像素本来就是 `0~255` 的 1 字节整数（`uint8`）；如果提前除以 255 存成 4 字节浮点数（`float32`），20 万条 4 帧图会占 `22 GB` 内存。先存 `uint8` 只要 `5.6 GB`（整整省 4 倍），每次抽一小批送进 GPU 时再转 float 除以 255，**数学结果一模一样，零精度损失**。
- **极简英文口语答（~22s）**：
  > "Gray pixels are integers from 0 to 255, which only need **1 byte** each (`uint8`). Saving 200,000 four-frame states as 4-byte `float32` takes **22 gigabytes** of RAM. By storing raw `uint8` bytes and dividing by 255 only on small GPU batches, we cut RAM four times to **5.6 gigabytes**—with zero loss in accuracy."

---

### Q13. 为什么 2.5M 步还打不过人类（-6.72），延长到 5M 步就飙升到了 +15.36？
- **可能问法**：*"Why did 2.5 million steps fail to beat the human score, while 5 million steps jumped to +15.36?"*
- **跳页**：P20–P23
- **中文直觉**：DQN 是“先慢后快”的非线性学习曲线：前期大部分时间都在探索、填满回放池、让价值估计从得分点一步步倒推回击球瞬间；2.5M 步刚好卡在“学会接慢球但还没打通快球”的临界点，多训一倍到 5M 后策略彻底收敛，3 颗同机种子全超人类 9.3。
- **极简英文口语答（~22s）**：
  > "DQN learning is slow at first because the reward signal has to travel backward through many rally steps. At **2.5 million steps**, the AI could return slow balls but still missed sharp angles. Extending the exact same three runs to **5 million steps** let the Q-values stabilize, pushing the average up almost 30 points to **plus 15.36**."

---

### Q14. 你们的“同状态分叉（Same-State Fork）”流程是怎么证明因果关系的？
- **可能问法**：*"How does your same-state fork experiment prove cause and effect?"*
- **跳页**：P26–P29
- **中文直觉**：单看一场 21:2 录像没法说明是左拍动作导致右拍失误（可能本来就会输）。所以我们用**严格控制变量法**：把模拟器状态、4 帧图、随机数全部克隆一模一样，分成上下两个平行世界，**唯一变量**就是下面左拍多做了 8 步合法移动。结果球路还没变，右拍 Q 值就翻转了，64 个开局里有 61–64 个都复现，直接锁死因果。
- **极简英文口语答（~25s）**：
  > "One match video cannot prove cause and effect. So we clone the **exact same game state**, the same four frames, and the same random numbers into two parallel games. The **only change** is an 8-step legal move by the left paddle in the second game. Even before the ball path changes, the frozen DQN flips its action in **61 to 64 out of 64** cases—proving a direct causal effect."

---

### Q15. 你们的 Indago 双人搜索流程是怎么跑的？为什么“等帧数对比”后没有额外优势？
- **可能问法**：*"How does your Indago pipeline work in two-player Pong, and why did it show no extra gain under equal frames?"*
- **跳页**：P30–P36
- **中文直觉**：流程分三步：① 定义 31 个合法开局动作（macros）和 7 个实时画面特征；② 离线用代理模型（predictor）打分挑出好动作；③ 正式比赛用在线 Option Selector 实时选动作（无回档）。但等帧对比后发现：因为一共只有 **31 个动作**，搜索空间太小，随机采样本来就扫了 25–28 个，加上基础学生本来胜率就有 88%，把搜索消耗的帧数补给普通训练后，Indago 净提升只有 `+1.0~+1.7%` 且误差棒全跨 0。
- **极简英文口语答（~25s）**：
  > "First, we define **31 legal opening moves** and **7 simple screen features**. A predictor scores which moves help most offline, and an online **Option Selector** picks them in real time without rewinding. However, search uses extra game frames. When we give normal training the exact same frames, Indago gains only 1 to 1.7 percent and all error bars cross zero—because a 31-move space is too small for local search to beat simple sampling."
