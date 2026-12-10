# MIAE01 38 步定稿版 PPT — 专属 Q&A 备战题库（18 题）

> **适用场景**：2 分钟课堂英文 Q&A（占评分 15%）及评委/CS 同学针对本版 **38 步 PPT（`P1–P38`）** 画面、代码与数据的深挖提问。
> **答题黄金法则**：**先答结论（1 句）→ 再给精确数字/机制（1–2 句）→ 守住边界不夸大（1 句）**，每题控制在 **20–30 秒**。

---

## 快速分工与秒跳索引

| 提问方向 | 对应页码 | 主答人 | 题号 |
| --- | :---: | :---: | :---: |
| Pong 规则、$\gamma=0.99$、4 帧栈、CNN vs MLP、$\varepsilon$-Greedy、`uint8` RAM、Bellman 10k updates | **P2–P19** | **黄俊皓** | Q1–Q5 |
| 2.5M vs 5M 口径、两种 SD、跨机差异与 TF32、局部 Q 诊断 9/30、Colab L4、21:2 录像与 64 家族因果分叉 | **P20–P29** | **沈坤龙** | Q6–Q11 |
| 旧单人 0 负分、Indago 迁移区别、4,500 局分母、等帧归零、Random T2 离群值、574/576 坍缩、双课共享与 AI 披露 | **P30–P38** | **陈博文** | Q12–Q18 |

---

## 第一组：Act 1 基础、DQN 机制与代码（黄俊皓主答 · P2–P19）

### Q1. 为什么一定要叠 4 帧，而不是只给 CNN 看最新一帧？
- **可能英文问法**：*"Why stack four frames instead of feeding a single frame—or using an RNN?"*
- **跳页**：**P10–P11**
- **ELI5 原理**：单张定格图没有速度向量，不知道球往哪飞；叠 4 帧是最轻量的“把时间变成空间通道”的做法，不需要引入 RNN 的训练不稳定性，也和 Nature 2015 原架构一致。
- **英文标准短答（~20s）**：
  > "A single frame hides ball direction and speed. Stacking four consecutive 84-by-84 frames gives the CNN motion information directly as input channels, without adding recurrent training complexity, and matches the Nature 2015 architecture."

### Q2. 为什么用 CNN，而不用 MLP 或传统 Q-Table？
- **可能英文问法**：*"Why did you use a CNN instead of a Q-table or a standard MLP?"*
- **跳页**：**P9, P12**
- **ELI5 原理**：`84×84` 像素组合是天文数字，Q-table 根本存不下；MLP 参数太多且不具备平移等变性（球换个位置就得重新学）；CNN 局部连接 + 权重共享，能高效提取球和球拍的空间特征。
- **英文标准短答（~20s）**：
  > "An 84-by-84 pixel grid has far too many states for a Q-table. Compared to an MLP, a CNN uses local connectivity and shared weights, which gives translation-equivariant spatial bias to detect the ball and paddles anywhere on screen."

### Q3. 为什么选 `γ = 0.99`？如果调小（比如 0.5）会怎样？
- **可能英文问法**：*"Why gamma equals 0.99? What happens if gamma is too small?"*
- **跳页**：**P8**
- **ELI5 原理**：Pong 一回合往往要打几十上百步才出 `+1/-1` 得分。如果 $\gamma$ 太小，AI 变成“短视眼”，接球那一刻看不到 50 步后的得分信号；`0.99` 让 50 步后还有 `0.61` 权重、200 步后衰减到 `0.13`，既能看长远又保证收敛。
- **英文标准短答（~20s）**：
  > "In Pong, a rally can take dozens of decisions before a point is scored. If gamma is too small, the agent becomes myopic and ignores delayed rewards. At 0.99, a reward 50 steps away still keeps 0.61 weight, while 200 steps drops to 0.13."

### Q4. 为什么 `uint8` Replay Buffer 能省 4 倍内存？会不会损失精度？
- **可能英文问法**：*"How does uint8 save 4x RAM, and does it hurt accuracy?"*
- **跳页**：**P18**
- **ELI5 原理**：预处理后的灰度像素本来就是 `0..255` 的 1 字节整数（`uint8`），存成 `float32`（4 字节）纯属浪费；200k 个 `4×84×84` 栈用 `uint8` 只要 `5.6 GB` 而非 `22 GB`，采样送到 GPU 时再 `/ 255.0` 转 `float32`，**零精度损失**！
- **英文标准短答（~22s）**：
  > "Preprocessed grayscale pixels are already 8-bit integers from 0 to 255, so storing them as float32 wastes four times the memory—22 gigabytes versus 5.6 gigabytes for 200k stacks. Converting to float32 and dividing by 255 only on GPU mini-batches loses zero precision."
- **避坑红线**：不要把容量实验（50k/100k/200k）的得分差异归因给容量本身（实测得分非单调且 200k seed-1 跨了硬件）。

### Q5. 你们的 Target Network 同步周期和 Nature 2015 原论文一样吗？
- **可能英文问法**：*"Does your target network sync schedule match the Nature 2015 paper?"*
- **跳页**：**P14, P19**
- **ELI5 原理**：我们诚实记录在偏差表里：原 Torch7 代码是每 10k 次环境交互同步一次，我们是每 **10,000 次梯度更新**同步一次（相当于 40k 次决策），且总训练预算也是 2.5M / 5M decisions 而非 50M raw frames。
- **英文标准短答（~22s）**：
  > "We document this explicitly as a protocol deviation. The released Torch7 driver syncs every 10k environment steps, whereas our implementation syncs every 10,000 gradient updates—with one update every four decisions after a 12.5k warm-up—and runs a reduced 2.5M to 5M decision budget."

---

## 第二组：Act 2–3 复现、数值诊断与因果干预（沈坤龙主答 · P20–P29）

### Q6. 你们算真正“复现”了 Nature 2015 论文吗？
- **可能英文问法**：*"Do you claim to have reproduced the full Nature 2015 paper?"*
- **跳页**：**P20–P24**
- **ELI5 原理**：实事求是！我们复现的是算法实现与降规模单游戏（Pong）学习曲线，不声称复现了 49 款游戏或论文的 18.9 巅峰分。2.5M 主档 `−6.722 ± 13.165` 低于人类 9.3；同机 5M 配对档升到 `+15.356 ± 4.610`，3 种子全超人类 9.3。
- **英文标准短答（~25s）**：
  > "We reproduced the algorithm and reduced-budget learning on Pong, not the full 49-game 50M-frame benchmark. Our primary 2.5M archive averaged minus 6.72, below the 9.3 human reference. Extending three matched RTX 4070 trajectories to 5M raised the mean to plus 15.36, beating the human score on all three seeds."
- **避坑红线**：绝不说“单权重模型跑赢 49 款游戏”，也绝不把 `issue-28` 2.5M 跨机线和 `issue-41` 5M 线混成同一条线。

### Q7. PPT 里显示的 `±` 标准差到底是谁的标准差？
- **可能英文问法**：*"Which standard deviation is shown in your results—across seeds or across games?"*
- **跳页**：**P20, P23**
- **ELI5 原理**：这是审稿人最爱问的统计学细节！我们的 `± 13.165`（2.5M）和 `± 4.610`（5M）是 **3 颗种子的样本标准差**（每颗种子先测 30 局取均值）；而论文的 `18.9 ± 1.3` 是单模型**跨评测局的标准差**；双人挑战者的 95% 区间则是**交叉自助法（crossed bootstrap）**同时重采样种子和 100 个开局家族。
- **英文标准短答（~25s）**：
  > "Good catch—they differ. Our primary and 5M plus-minus values are sample standard deviations across three seed means, where each seed is averaged over 30 evaluation games. The Nature paper's 1.3 is across evaluation games, and our challenger CIs use crossed bootstrap over both training seeds and 100 opening families."

### Q8. 为什么同一套代码在不同显卡（3080 vs 4070 / CUDA）上跑出不同结果？TF32 证明了什么？
- **可能英文问法**：*"Why did seed 1 differ across GPUs, and does TF32 explain the whole training gap?"*
- **跳页**：**P20, P37**
- **ELI5 原理**：我们在 4 份 SHA-256 校验权重上跑了 4 局归档回放：CPU **4/4** 完全复现，默认 CUDA 只复现 **1/4**，关掉 TF32 后 CUDA 立刻恢复 **4/4**！但我们严谨地限定结论：这只证明“固定权重推理对数值精度敏感”，不武断宣称是历史端到端跨机训练差异的唯一原因。
- **英文标准短答（~25s）**：
  > "On four archived fixed-weight replays, CPU reproduced 4 of 4 games, default CUDA reproduced only 1 of 4, and disabling TF32 restored 4 of 4 on the same CUDA GPU. This proves fixed-weight inference sensitivity, though we do not claim it is the sole cause of historical end-to-end training differences."

### Q9. 你们的 Q 值探针（9/30）是不是说明 DQN 算的 Q 值全错了？
- **可能英文问法**：*"Does your Q-value probe (9 out of 30) mean DQN's Q-values are wrong?"*
- **跳页**：**P38 备问（Q&A 专用）**
- **ELI5 原理**：不是！我们在单个 4070 seed-1 权重上，从 64 家族 256 个分叉里挑出 30 对“下一步普通分结果相反”的动作对，DQN 把赢球动作排在更高的只有 **9/30（30%，95% CI 14.3%–46.7%）**。但注意：DQN 学的是**全局长期折扣回报**，探针测的是**局部下一普通分排序**，二者目标不同，这只是单权重上的一个具体诊断错配。
- **英文标准短答（~25s）**：
  > "Not necessarily wrong globally—it measures a narrower local target. On one frozen 4070 seed-1 checkpoint, among 30 opposite-outcome fork pairs, DQN ranked the next-point winning action higher in 9 of 30 pairs—30 percent. Since DQN optimizes long-term discounted return rather than next-point wins, this highlights a concrete local ranking mismatch."

### Q10. 你们那个 21:2 的录像，是不是说明左边快速抖动把右边 DQN “骗晕”了？
- **可能英文问法**：*"Did rapid paddle switching fool or hijack the frozen DQN in that 21-to-2 game?"*
- **跳页**：**P26–P29**
- **ELI5 原理**：绝对不能这么说！第一，那场 21:2 全是正常普通分（23 个普通分、0 发球罚分）；第二，我们在第 476 帧回档测了 8 种 8 步窗口，**8 种全赢**，说明录像本身不能证明抖动是原因；第三，跨 64 个独立状态测试后，交替抖动 vs 连续按键的区间都跨 0，交替优势并未确立。
- **英文标准短答（~25s）**：
  > "No—we avoid claiming 'fooling' from one video. That 21-to-2 match had 23 ordinary points and zero serve penalties, and at frame 476 all eight tested action windows still won the next point. Across 64 independent families, alternating versus blocked intervals cross zero, so switching alone is not proven superior."

### Q11. 怎么保证你们 64 家族的因果实验真的是“纯因果”，没有混杂因素？
- **可能英文问法**：*"What makes your 64-family causal comparison scientifically valid?"*
- **跳页**：**P26, P29**
- **ELI5 原理**：因为我们在分叉点克隆了**完整模拟器 RAM 状态 + 4 帧观测栈 + 双方随机数流 + 计分状态**，唯一变量就是左拍接下来 8 步合法按键；而且还独立重放重建了某归档家族的全部 8 条完整轨迹，100% 吻合。
- **英文标准短答（~22s）**：
  > "Both branches start from the exact same cloned emulator state, four-frame stack, and policy random streams. The only intervention is the left paddle's eight-step legal macro, measured by the next ordinary point. We also independently replayed all eight branches of an archived family to verify exact trace reconstruction."

---

## 第三组：Act 4–5 Indago 迁移、等帧反转与学术诚信（陈博文主答 · P30–P38）

### Q12. 为什么不在单人 Pong 上直接做 Indago 失败搜索，而要改成双人？
- **可能英文问法**：*"Why didn't you run Indago failure search in single-player Pong?"*
- **跳页**：**P30**
- **ELI5 原理**：我们试过（Issue #25）！在原 laptop 2.5M seed-1 (`ε=0`) 上测了 100 个开发开局全正分（+2 到 +21），从 200 候选池选测的 random 64 和 surrogate 64 也全是 **0 个负分**！全是正类、没有负类，没法验证失败排序，所以我们诚实归档为阴性结果，再把 Indago 思路迁移到双人合法对手上。
- **英文标准短答（~25s）**：
  > "We tried single-player failure search first. On our laptop 2.5M seed-1 checkpoint, all 100 development games and both 64-case held-out sets had zero negative scores. Without negative examples, failure ranking cannot be validated—so we archived that negative result and adapted Indago to two-player legal openings."
- **避坑红线**：不要说“无法拟合二分类代理”，要说“0 负分导致单类数据无法验证失败排序”。

### Q13. 你们的 Indago 是原论文（TOSEM 2024）的原版算法吗？正式对局用了回档吗？
- **可能英文问法**：*"Is this the exact original Indago algorithm, and does it cheat with rollback during games?"*
- **跳页**：**P30, P32**
- **ELI5 原理**：两个关键点讲透：第一，这是 **Pong adaptation of Indago**（把环境配置搜索迁移到 31 个离散合法开局宏 + 配对改善标签 + 在线 Option Selector；原版 Parking 复现在周一仓库独立记录）；第二，**回档只用于离线收集配对搜索证据，正式 4,500 场完整对局里零回档、零未来信息、纯实时 7 维像素几何运行**！
- **英文标准短答（~25s）**：
  > "It is a documented Pong adaptation of Indago—adapting surrogate-guided search from environment configs to 31 discrete legal macros, paired-improvement labels, and an online Option Selector using 7 live pixel features. Rollback is used strictly offline to collect paired search evidence; all 4,500 formal matches run in real time with zero rollback."

### Q14. 4,500 场完整双人对局具体是怎么算出来的？计分有没有漏洞（比如发球罚分）？
- **可能英文问法**：*"How is 4,500 matches broken down, and how do you handle serve penalties or timeouts?"*
- **跳页**：**P34**
- **ELI5 原理**：算得明明白白：**27 次训练 / 45 个冻结检查点 × 100 个封闭测试家族 = 4,500 场学习策略局**（三主臂 ordinary / random / Indago 各 900 场 = `2,700` + 两组等帧普通控制臂各 900 场 = `1,800`；另加 `600` 场未改学生和教师参考局）。普通分、左右发球罚分、超时全部分栏计数，**4,500 场 0 超时、0 歧义、0 左侧发球罚分**。
- **英文标准短答（~25s）**：
  > "It comes from 45 frozen checkpoints evaluated across 100 held-out families: 2,700 games for the three main arms plus 1,800 games for the two equal-cost ordinary controls, alongside 600 reference games. Ordinary points, serve penalties, and timeouts are logged separately—all 4,500 learned-policy games finished naturally with zero timeouts and zero left serve penalties."

### Q15. 既然 Indago 胜率高达 90.7%–97.7%，为什么还说它没有可靠优势？
- **可能英文问法**：*"Indago won up to 97.7% of matches—why do you say it has no reliable advantage?"*
- **跳页**：**P34–P35**
- **ELI5 原理**：两个致命事实：第一，什么搜索都不加的未改学生基线本身就能赢 **88.0%**；第二，搜索本身消耗了大量模拟器帧，当我们把普通学习延长到**完全相同的模拟器帧数（误差 ≤ 3 帧）** 后，Indago 的净差只有 `+1.3 / +1.0 / +1.7 pp`，三条 95% 置信区间全部跨 0。
- **英文标准短答（~25s）**：
  > "Two reasons. First, the unchanged student already wins 88 percent without any search. Second, search consumes extra simulator frames. When ordinary learning is given the exact same emulator frames—within three frames—Indago's net gains are plus 1.3, plus 1.0, and plus 1.7 percentage points, and all three 95-percent intervals cross zero."

### Q16. 森林图里 Target 2 上 Random 比等帧普通高了 `+9.7 pp` 且没跨零，怎么解释？
- **可能英文问法**：*"On Page 35, Random minus Ordinary on Target 2 is +9.7 pp and does not cross zero—does that mean Random search works?"*
- **跳页**：**P35**
- **ELI5 原理**：非常诚实严谨的统计学回答：在 6 组多重对比里，这是唯一没跨零的一组（`+9.7 [+3.0, +16.7]`），属于**未做多重检验校正的探索性结果**；而且在 Target 1 (`+0.3`) 和 Target 3 (`+2.3`) 上都跨零，不能据此宣称随机搜索普遍更优。
- **英文标准短答（~22s）**：
  > "That single interval—plus 9.7 on Target 2—is an unadjusted exploratory result among six contrasts. Because Random on Targets 1 and 3 both cross zero—plus 0.3 and plus 2.3—we report it transparently without claiming a general random-search advantage."

### Q17. 为什么 Sampling 和 Hill Climbing 在 `574 / 576` 次决策里一模一样？以后怎么改？
- **可能英文问法**：*"Why did Sampling and Hill Climbing agree 99.7% of the time, and how would you fix it?"*
- **跳页**：**P36–P37**
- **ELI5 原理**：因为整个合法开局空间只有 **31 个宏**！Sampling 直接把 31 个全评了一遍挑最好的，Hill Climbing 顺着邻居爬也只能爬到同一个最高点，所以 `574/576` 完全重合；而且代理引导老盯着 `1–5` 个热门宏，丢掉了多样性。未来要扩大宏空间（比如更长多步动作序列），并加入多样性/不确定性采集函数，继续用等帧对照检验。
- **英文标准短答（~25s）**：
  > "With only 31 legal macros, plain sampling already scores the entire candidate space, leaving almost no headroom for local Hill Climbing—hence 574 of 576 identical picks. Next, we would expand into a much larger multi-step macro space and add diversity- or uncertainty-aware acquisition, still judged under equal-frame controls."

### Q18. 你们提到周六和周一两门课共享证据，以及使用了 AI 辅助，能说明一下边界吗？
- **可能英文问法**：*"Can you clarify the shared evidence between courses and how AI tools were used?"*
- **跳页**：**P38**
- **ELI5 原理**：完全透明合规：周六 MIAE01（DQN 复现与拓展）和周一项目（Indago 复现与 Pong 拓展）共享同一份带版本号与哈希的 Pong 实验归档，**实验只计一次**（原版 Indago Parking 复现在周一另记）；AI 辅助用于代码草稿、分析整理与动画制作，**所有数据、图表、统计口径和分工均经三位成员人工逐项核验**。
- **英文标准短答（~25s）**：
  > "Yes. Our Saturday DQN course and Monday Indago project share one versioned Pong evidence archive, and those experiments are counted once; the original Parking reproduction is documented separately on Monday. AI tools assisted with code drafting and visual slides, while every number, chart, and claim was manually verified by our team."
