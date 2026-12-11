# MIAE01 Final Presentation — 弱基础友好·极简口语版演讲稿（38 步定稿版）

> **设计目标**：**高中/四级高频词 + 极短口语句子（每句 6–13 词）+ 去掉所有台上难念的冗余技术细节 + 完整保留所有核心数据与学术严谨度**。
> **语速与时长**：全文约 `1,600` 词 · 适合非母语慢速清晰朗读（`85–95 wpm`）→ 稳落 **`17:45–19:00`**，留足 `2:00` Q&A。
> **阅读符号**：`[CLICK → Pxx]` = 翻页 · `/` = 换气停顿 · **bold** = 稍微加重读的词。

---

## Act 1 · How an AI Learns Pong from Pixels
**Speaker 1: Junhao Huang (`P1–P19` · ~550 words · ~6:10)**

### `[P1]` Cover — Opening
Hi everyone. / Today we start with a very simple question. /
**Can an AI learn to play Pong just by looking at the screen?** / No game rules. / No ball positions. / Just raw pixels. /
Our story has five short parts. / First, we train a DQN agent to play single-player Pong. / Then, we freeze it and test if a fair two-player opponent can fool it.

### `[CLICK → P2]` Pong Rules
First, let's quickly check the rules of Pong. /
Our AI controls the **blue paddle on the right**, and the opponent is on the left. /
Each player can move up, stay still, or move down to bounce the ball back. /
If the ball gets past the other side, you score **1 point**. / The first player to reach **21 points** wins the game.

### `[CLICK → P3]` No Hand-Coded Rules
Normally, a programmer would just read the ball's position and move the paddle there. /
But here, our AI does **not** get that information. / It has to learn everything from scratch, just by playing.

### `[CLICK → P4]` Meet the Agent
Let's zoom in on the right side. / This blue paddle is our **Agent**. /
At every step, it picks one simple action: move up, stay still, or move down.

### `[CLICK → P5]` Agent vs. Environment
Now let's zoom back out. / The line is very clear. /
The blue paddle is the **Agent**. / Everything else—the ball, the other paddle, the walls, and the score—is the **Environment**.

### `[CLICK → P6]` The RL Loop
So how do they talk to each other? / It is a simple loop. /
First, the Environment shows a **State**, $s_t$. That is the game screen. /
Next, the Agent picks an **Action**, $a_t$. /
Then, the Environment gives a **Reward**, $r_t$: plus one, minus one, or zero.

### `[CLICK → P7]` Total Future Score
When we win one rally, we get **plus one**. /
But one single step is not enough. / Our AI wants to win the **whole game**. /
So it tries to get the highest total future score: $G = r_1 + r_2 + r_3$, and so on.

### `[CLICK → P8]` Discount Factor ($\gamma = 0.99$)
Of course, a point right now is more certain than a point 200 steps later. /
So we multiply each future step by `0.99`. /
As you can see on the curve, the weight drops smoothly—from **1.00** today down to **0.13** after 200 steps. / We call `0.99` the **discount factor, gamma**.

### `[CLICK → P9]` The Pixel Problem
Now here is the hard part. /
The AI never sees clean `(x, y)` numbers. / It only sees an **84-by-84 grid of gray pixels**. /
To turn those pixels into good moves, we use a **Deep Q-Network**, or **DQN**.

### `[CLICK → P10]` One Frame Is Not Enough
Right away, we hit a small problem. /
Look at this single frame. / We can see **where** the ball is. /
But we cannot tell **which way** it is going, or how fast it is moving.

### `[CLICK → P11]` Stacking 4 Frames
The fix is very simple. / We stack **four frames in a row**. /
Now the ball leaves a short trail. / From these four frames, the AI can easily see both direction and speed.

### `[CLICK → P12]` The Nature CNN
There are too many pixel images to store in a table. /
So DQN uses a **CNN**—a convolutional neural network. / It reads the four gray frames and outputs **six Q-values**. /
Each Q-value is simply a score: how good is this move right now?

### `[CLICK → P13]` Experience Replay
There is another training problem. / Game frames come in order, so nearby frames look almost the same. / That makes training unstable. /
So we use **Experience Replay**. / We save **200,000** past steps in a memory box, and pick **random small batches** to train on.

### `[CLICK → P14]` Frozen Target Network
One more trick keeps training steady. /
In Q-learning, the network learns from its own guesses. / If the target keeps moving every step, learning gets shaky. /
So we keep a **frozen copy**—called the **Target Network**. / We only copy the weights once every **10,000 updates**.

### `[CLICK → P15]` The Full DQN Recipe
Put these five pieces together: / four stacked frames, a CNN, Experience Replay, a frozen Target Network, and reward clipping to `[-1, +1]`. /
Now our AI can learn Pong straight from pixels.

### `[CLICK → P16]` Inside Our Code
Let's look inside our PyTorch code. / I will show you **three key parts** that make this actually work.

### `[CLICK → P17]` Code #1: Explore vs. Exploit (`select_action`)
First, how does the AI choose a move? /
We pick a random number `u` between `0` and `1`. /
**Five percent** of the time, the AI tries a **random** move to explore. /
The other **95 percent** of the time, it picks the move with the **highest Q-value**, and moves straight to hit the ball.

### `[CLICK → P18]` Code #2: Saving RAM (`uint8` Buffer)
Second, how do we fit this on a normal student computer? /
Normally, saving 200,000 game states takes **22 gigabytes of RAM**. /
Instead, we save them as small raw image bytes. / That cuts memory by four times—down to **5.6 gigabytes**. / We only divide by `255` after a small batch goes to the GPU.

### `[CLICK → P19]` Code #3: Updating the Network
Third, how does the network learn from mistakes? /
The frozen target network gives us the target score `y`. /
We check how far off our guess is, use **Huber loss** to stop big jumps, and move our Q-value closer to `y`. /
Now the system is ready. / Next, Kunlong will show what happens when we actually train it.

---

## Act 2 & Act 3 · Training Works — Until a New Opponent Shows Up
**Speaker 2: Kunlong Shen (`P20–P29` · ~500 words · ~5:40)**

### `[CLICK → P20]` Act 2 Overview — Our Benchmarks
Thanks, Junhao. /
Before we watch the AI play, let's check the scoreboard from the 2015 Nature paper. /
A random player scores **minus 20.7**. / A good human tester scores **plus 9.3**. / And the paper's DQN reaches **18.9** after 50 million frames. /
In our project, 2.5 million steps was not enough. / But when we trained to **5 million steps**, our average reached **plus 15.36**—beating the human score on all three seeds. /
Also, one quick engineering check: turning off a fast GPU math mode called **TF32** gave us **four-out-of-four** exact matches when we replayed the same model.

### `[CLICK → P21]` Living Pong — 0M Steps
Let's watch how the AI grows. /
At **zero steps**, the weights are random. / The blue paddle just shakes around and scores **minus 20.7**. It loses almost every point.

### `[CLICK → P22]` Living Pong — 2.5M Steps
At **2.5 million steps**—about 10 million raw frames—the AI starts to follow slow balls. /
Still, it misses fast angles. / Across our main three seeds, the average score is **minus 6.72**. Better than random, but still far below the **9.3** human line.

### `[CLICK → P23]` Living Pong — 5.0M Steps
Then we took the **exact same three RTX 4070 runs** and trained them from 2.5 to **5 million steps**. /
Look at the jump: the average climbs almost **30 points**, from **minus 14.50** to **plus 15.36**. /
Now the returns are sharp, and **all three seeds beat 9.3**.

### `[CLICK → P24]` A New Question
So our training worked. The AI beats the human benchmark. /
**Wait—let's ask a harder question.** /
This AI only ever played against the built-in Pong computer. /
What if we **freeze** its brain, and put it in a two-player game against a brand-new, completely fair opponent? / Will its decisions stay solid?

### `[CLICK → P25]` Act 3 — The Two-Player Test
Welcome to Act 3. /
On the right is our **frozen 5M DQN champion**. /
On the left is a **fair student player**. It only uses simple ball and paddle positions, and legal Pong moves. /
We also count normal points, serve penalties, and timeouts separately so every number is clean.

### `[CLICK → P26]` Same-State Forking
Early on, we saw a shocking **21-to-2** win—23 normal points, zero serve penalties. /
**But wait.** One game video does not prove cause and effect. /
To be 100% sure, we built a **same-state fork**. /
The top and bottom screens start from the **exact same game state**, the same four frames, and the same random numbers. /
The **only difference** is an 8-step legal move by the left paddle on the bottom screen.

### `[CLICK → P27]` Watch the Flip
Look closely at this exact moment. /
The ball path is **100% the same** on both screens. /
The left paddle never even touched the ball yet. /
Just because its pixels moved inside the 84-by-84 image, the frozen DQN's **Q-values flip**. It picks the wrong move and misses an easy shot.

### `[CLICK → P28]` Testing Across 64 Openings
Was that just luck? No. /
We ran this exact same-state test across **64 different openings**. /
In **61 to 64 out of 64 cases**, a legal move on the left changed the frozen DQN's action **before** the ball path even changed.

### `[CLICK → P29]` Code #4: Parallel Causal Test
Our code makes this test super clean: save state `s0`, copy it to 64 parallel games, and run an 8-step legal move on the left. /
When we check the **next normal point**, a simple "always move up" pattern turns **14 losses into wins**, **5 wins into losses**, and leaves **45 the same**. /
Also, fast up-and-down shaking did not clearly beat steady moves. /
So the lesson is clear: **fair opponent moves can push a frozen pixel AI around through the screen.** /
Can smart search turn this into a stronger challenger? / Bowen will show you what we found.

---

## Act 4 & Act 5 · Smart Search — And the Truth About Equal Frames
**Speaker 3: Bowen Chen (`P30–P38` · ~550 words · ~6:10)**

### `[CLICK → P30]` Act 4 — Bringing Indago to Pong
Thanks, Kunlong. /
Earlier, we tried single-player failure search on our 2.5M model, and got **zero losing games** across more than 200 tests. / So there were no failures to study. /
Instead, we brought **Indago** (TOSEM 2024) to our **two-player opening problem**. /
Using **7 simple screen features**, the challenger chooses from **31 legal opening moves**, which we call macros. /
One key number to remember at the bottom: even with **no search at all**, the unchanged student already wins **88.0%** of matches.

### `[CLICK → P31]` Random Search Covers Almost Everything
On the left, the ghost paddles show how different opening moves create different ball paths. /
With **random search**, there are only **31** choices in total. /
So random search already tries **25 to 28 different moves** in every single run.

### `[CLICK → P32]` Guided Search Shrinks Down
In our Indago setup, a quick predictor scores which move helps most, and we check the top picks offline. /
Then an online **Option Selector** learns when to use them—and in formal matches, it runs with **no rewind and no cheating**. /
Now look at the spread: guided search shrinks down to just **1 to 5 moves**. / And Hill Climbing agrees with plain sampling in **574 out of 576 choices**.

### `[CLICK → P33]` High Win Rates — Wait, What About Cost?
At first, the win rates look exciting: **88.7% to 97.7%** against our three frozen champions. /
**Hold on.** There is a hidden cost. /
**Search itself uses extra game frames.** / So in Act 5, we ask the fair question: what happens when every method gets the **exact same number of frames**?

### `[CLICK → P34]` Act 5.1 — 4,500 Full Matches
We ran **4,500 full two-player matches**, plus 600 baseline games. /
Every single match finished cleanly: **zero timeouts and zero serve penalties**. /
Indago reaches **90.7% on Target 1**, **88.7% on Target 2**, and **97.7% on Target 3**. /
Notice how close that is to the **88.0%** baseline. That is why fair budget counting matters so much.

### `[CLICK → P35]` Act 5.2 — The Equal-Frame Check
Here is the big twist. /
We gave normal online training the **exact same number of game frames** as Indago training plus search—matched within **3 frames**, across **over 85 million frames**. /
Look at the green Indago bars: **plus 1.3**, **plus 1.0**, and **plus 1.7 percentage points**. /
**All three error bars cross zero.** /
That means at equal frame cost, Indago shows **no reliable extra gain**. /
To be fully honest, Random on Target 2 shows **plus 9.7**, but that is one single outlier we did not see on Target 1 or Target 3.

### `[CLICK → P36]` Act 5.3 — Why Did This Happen?
Good science does not stop at "no difference." It asks **why**. /
With only **31 opening moves**, plain sampling already checks the whole space. /
So local Hill Climbing has almost nothing left to improve—**574 out of 576 decisions (99.7%) are identical**. /
Guided search locks onto **1 to 5** moves, while random search covers **25 to 28**. /
Simply put, a 31-move space is too small for local search to beat broad sampling.

### `[CLICK → P37]` Act 5.4 — One Takeaway, Three Lessons
If you remember just one sentence from our talk, let it be this: /
**"A high benchmark score is only Act 1. Freeze the champion, test it with a fair challenger, and count every frame honestly."** /
That gives us three clear lessons: /
First, **count budgets fairly**—5 million steps beat the human score, while equal frames showed Indago's real zero-gain result. /
Second, **check cause and math**—legal moves flipped frozen actions in 61 to 64 cases, and turning off TF32 gave exact four-of-four replays. /
Third, **scale carefully**—future work needs a much bigger move space, more diverse search, and always an equal-frame check.

### `[CLICK → P38]` Team Credits & Q&A
Finally, here is our team work: /
Junhao built the ReplayBuffer, Trainer, and Act 1. /
Kunlong built the Environments, the 5M extension, and Acts 2 and 3. /
I built the QNetwork, the causal and Indago audits, and Acts 4 and 5. /
All our results are saved in one clean archive, so every number can be checked. / We used AI tools to help draft slides and text, and we checked every number by hand. /
Thank you for listening! / We are happy to answer your questions.

---

## 附 1：仅剩 7 个必念专业词·极简发音提示

| 英文词 | 怎么念最顺口 | 对应意思 |
| :--- | :--- | :--- |
| **DQN** | D - Q - N（直接读三个字母） | 深度 Q 网络 |
| **gamma ($\gamma$)** | 读作 *GA-ma* | 折扣因子 `0.99` |
| **Huber** | 读作 *HYOO-ber* | Huber 损失函数 |
| **TF32** | T - F - thirty-two | GPU 快速浮点模式 |
| **causal** | 读作 *KAW-zl*（不是 casual） | 因果的 |
| **Indago** | 读作 *in-DAH-go* | 论文工具名（TOSEM 2024） |
| **macro** | 读作 *MAK-row* | 固定开局动作序列 |

---

## 附 2：一页极简台上提词速查（P1–P38）

| 页码 | 讲者 | 一眼提词（口语推进 + 必念数字） |
| :---: | :---: | :--- |
| **P1–P5** | 黄 | 像素打 Pong 问题 → 右蓝拍 AI / 上停下 / 21 分制 → 无硬编码 → Agent vs Environment |
| **P6–P9** | 黄 | `s_t → a_t → r_t` → 总回报 $G$ → $\gamma=0.99$ (`1.00 → 0.13`) → `84×84` 灰像素 → DQN |
| **P10–P16** | 黄 | 1 帧没速度 → 叠 4 帧 → CNN 输出 6 Q 值 → 200k 记忆盒 → 10k 更新冻结拷贝 → 看代码 |
| **P17–P19** | 黄 | `5%` 随机 / `95%` 选最高 → `22 GB → 5.6 GB` (小图字节) → `y` + Huber 挪过去 → **交沈** |
| **P20–P24** | 沈 | 参考分 (`-20.7 / +9.3 / 18.9`) + TF32 off `4/4` → 0M (`-20.7`) → 2.5M (`-6.72`) → 5M (`+15.36`, 全超 9.3) → 抛双人问题 |
| **P25–P29** | 沈 | 冻结 5M + 左公平学生 → `21:2` 不算因果 → 克隆平行世界 → 球路没变 Q 值翻转 → `61–64/64` → `14/5/45` + 抖动没赢 → **交陈** |
| **P30–P33** | 陈 | 旧单人 200+ 局 0 负分 → Indago 31 宏 / 7 特征 / `88.0%` 基线 → Random `25–28/31` → Guided `1–5/31` (`574/576`, 无回档) → 抛等帧悬念 |
| **P34–P38** | 陈 | `4,500` 局 (`90.7/88.7/97.7%` vs `88.0%`) → 等帧 (±3 帧, 8500 万+帧) `+1.3/+1.0/+1.7 pp` 误差棒全跨 0 (T2 Random `+9.7` 单点异常) → 31 宏 `574/576` 解释 → 金句三课 → 分工与 Q&A |
