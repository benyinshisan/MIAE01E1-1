# MIAE01 Final Presentation 修订定稿大纲（B1–B2 语速安全基线 · 19:20 / 38 页）

> **本版修订依据**：全面吸纳 Codex (`gpt-6.2-sol`, `high`) 严格审查报告 [codex-outline-review.md](codex-outline-review.md) 的全部 `CRITICAL (C1–C4)`、`MAJOR (M1–M9)` 与 `MINOR (m1–m2)` 修正意见，并结合**三位非母语讲者（约 B1–B2 水平）真实英语口语语速（按 `100 wpm` 基准、`90–110 wpm` 波动区间）**重新压实词数与节奏。
>
> **合规溯源**：
> - 官方 Moodle 任务书：[2609_MIAE01_Presentation_Instruction (1).pdf](file:///C:/Users/shenk/Downloads/2609_MIAE01_Presentation_Instruction%20(1).pdf)
> - 课堂录音要求汇总：[MIAE01-1_requirements(1).pdf](file:///C:/Users/shenk/Documents/xwechat_files/wxid_y5311a3vosf322_a729/temp/RWTemp/2026-12/671972b18e977c5b46fe26bf63ec3927/MIAE01-1_requirements(1).pdf)
> - 仓库归档证据：[`docs/course-report.md`](../../docs/course-report.md)、[`docs/presentation-notes.md`](../../docs/presentation-notes.md)、[`docs/deviations.md`](../../docs/deviations.md)、[`docs/paper-code-audit.md`](../../docs/paper-code-audit.md)、[`docs/course-delivery.md`](../../docs/course-delivery.md)

---

## 一、唯一制作基线与 B1–B2 控时安全设计

### 1. 为什么把基准语速定在 `100 wpm`、目标总时长定在 `19:20`？
- 官方要求：**20 分钟汇报（课堂容差 ±10% 即 `18:00–22:00`，超界扣分）+ 独立 `2:00` 英文 Q&A**。
- 三位组员均为非母语者（约 B1–B2 水平），现场紧张加上数字/专业术语、翻页与动画停顿，实际清晰口播语速约为 **`95–110 wpm`**。
- 因此本方案将**全篇英文口播总词数严格锁定在 `~1,700` 词**（每人约 `560–580` 词），设计总时长 **`19:20`**（留 **`40 秒`** 交接与翻页机动）：
  - 若现场偏慢（`90 wpm`）：约 **21:05**（仍稳稳 `< 22:00`，不超时）；
  - 若现场偏快（`110 wpm`）：约 **18:10**（仍稳稳 `> 18:00`，不欠时）。
- **CS 本科受众定位与 B1–B2 减负原则**：
  1. **受众对齐**：听众具备 **CS 本科与基础 ML 知识**（不是零基础大一新生）——保留 3b1b 清晰直观的视觉推理，但使用规范 CS/ML 术语并适度引入**真实精简代码片段（2–6 行）**，呼应官方 Moodle PDF（*"showing code snippets or architecture diagrams"*）与课堂录音要求；
  2. **短句易读**：每句 10–16 词，用常见动词，避开拗口长从句；
  3. **“画面担细节，嘴巴讲结论”**：多位小数、完整置信区间、卷积核 stride、代码语法细节留在图表/代码块/脚注里，口播只点核心一行与结论方向；
  4. **Visual First, Symbol Second**：每次引入新变量（`γ`、`HNS`、`Q(s,a)`、`θ⁻`、`Surrogate`）先给图形直觉，再落地精确符号与代码。

### 2. 唯一混合编排结构（38 物理页 = 9 静态 PPTX 页 + 29 Manim 动画页）
- **形态**：5 段核心 `manim-slides` 3b1b 动画（`A1`–`A5`，29 物理页）+ 9 页同款 `#1C1C1C` 3b1b 母版纯 PPTX 静态页（`P1`–`P5`），合并为**单一离线 `.pptx`**（所有 38 页统一标注右下角可见全局页码 `1/38`–`38/38`，从第 1 页进入后共 **37 次前进**）。
- **版本与设备保障**：
  - `A1` 合并时锁定使用 8 页版本 [`s01_rl_basics_1080p60.pptx`](../renders/slides/s01_rl_basics_1080p60.pptx)（不混用旧 7 页 `_gamma.pptx`）；
  - 同步生成**同页码的纯静态 PDF 备用版**，拷入 U 盘提前在教室电脑实测 HDMI/USB-C、自动播放、循环退出、页码不被视频遮挡、以及 Q&A 跳页回翻；
  - 封面按 12 月 6 日约定省略组号展示（注：12 月 15 日 Moodle 上传 Final Report 文件名仍按课程要求使用组号，二者分开）；
  - 持续在页眉/副标题标清当前指标口径：`Single-player score` / `Next ordinary point` / `Two-player match win`。

---

## 二、唯一时间轴、五段映射与 38 页预算总表

> **五段框架对齐说明**：官方 Moodle PDF §2 建议 `5 / 5 / 4 / 4 / 2`（说明为 *"can structure as follows"*）。本方案按实际研究结构排布为：**Part 1 (0:00–3:30) · Part 2 (3:30–7:10) · Part 3 (7:10–10:05) · Part 4 含两项扩展 (10:05–17:30) · Part 5 (17:30–19:20) + 机动 0:40**，并将三人时长均分为 **黄俊皓 6:20 · 沈坤龙 6:30 · 陈博文 6:30**。

| 累计时间 | 段长 | 全局页码 | 讲者 & 模块 | 形式 | 英文词数上限 | 对应 PDF 板块 & 核心口播任务（省略项留图/备注） |
| --- | ---: | :---: | --- | :---: | ---: | --- |
| 0:00–0:25 | 0:25 | 1 | 黄 · `P1.1` 封面与两条实验线 | 纯 PPTX | ~30 | **Part 1**：项目名、三人团队、明确区分单人 DQN 复现 vs 双人合法对抗两条环境线 |
| 0:25–1:15 | 0:50 | 2 | 黄 · `P1.2` 论文贡献、动机与范围 | 纯 PPTX | ~75 | **Part 1 / ML Context (10%)**：Nature DQN 同一算法架构跨 49 游戏分别独立训练；像素端到端减少手工状态设计；算力可行性决定单游戏 Pong + 两条研究问题 |
| 1:15–3:30 | 2:15 | 3–10 | 黄 · `A1` RL 基础与折扣因子 | Manim (8页) | **~190** | **Part 1**：循环 Pong 引入 → 球拍 Agent → 五要素循环 → `+1` 变形为求和 → **4 柱衰减先直觉后命名 `γ=0.99`**（只念 `1.00` 与 `0.13`）→ `84×84` 像素矩阵引出 DQN |
| 3:30–6:20 | 2:50 | 11–17 | 黄 · `A2` DQN 架构与工程法宝 | Manim (7页) | **~265** | **Part 2**：单帧歧义 → 4 帧堆叠 → CNN（为什么选 CNN 而非 Q-table/MLP）→ Experience Replay (200k `uint8`) → Frozen Target (10k gradient updates) → 2×2 闭环 + **10s 交棒**（卷积 stride/总参数量留图） |
| 6:20–7:10 | 0:50 | 18 | 沈 · `P2` 评测协议与偏差表 | 纯 PPTX | ~75 | **Part 2 (Benchmark/Split)**：`ALE/Pong-v5` 在线交互 + 独立 30 局最终检查点评测（无 best-checkpoint 挑选）；只口述最影响解读的三项差异（预算、帧/更新时钟、硬件） |
| 7:10–9:20 | 2:10 | 19–22 | 沈 · `A3` 2.5M 主档 → 5M 配对档 | Manim (4页) | ~185 | **Part 3**：HNS 图形直觉 → 2.5M 三种子主档（−6.722 ± 13.165，低于 9.3）→ **独立分层/分面**展示 4070 配对 2.5M→5M（−14.500→15.356，+29.856，三线均超 9.3）→ 谨慎结论 |
| 9:20–10:05 | 0:45 | 23 | 沈 · `P3.1` 工程启示与数值复现 | 纯 PPTX | ~60 | **Part 3 (Practical) + Part 4 (Repro)**：延长训练在该方案下有效；`uint8` 观测数组降 4× RAM；固定 4 局权重推理 CPU 4/4、默认 CUDA 1/4、关 TF32 4/4（L4 原始日志缺口与平台边界放脚注） |
| 10:05–10:50 | 0:45 | 24 | 沈 · `P3.2` Q 诊断与泛化边界 | 纯 PPTX | ~60 | **Part 4 (Limits & Gen)**：单份 4070 seed-1 权重上 9/30 局部下一分排序一致（区别于全局折扣回报）；1 游戏 Pong 与单人→双人 OOD 泛化边界 |
| 10:50–12:50 | 2:00 | 25–29 | 沈 · `A4` 双人合法对手与因果干预 | Manim (5页) | ~180 | **Part 4 (Security)**：双人冻结协议与普通分/发球罚分分栏 → **21:2 仅 7–8s 短片（明示 23 全普通分、0 发球罚分 + 第 476 帧 8 窗口全赢）** → 64 家族同状态分叉（球路未变前 **61–64/64** 改写动作）→ `14/5/45` 反转 + 交替/分块跨零 + **10s 交棒** |
| 12:50–15:10 | 2:20 | 30–34 | 陈 · `A5` Indago 迁移与 Option Learning | Manim (5页) | ~205 | **Part 4 (Extension)**：旧单人 0 负分（100 开发 + 200 池各测 64）→ 先直觉后命名 Surrogate → 7 像素特征 + family split + 31 合法宏 → 真机回档确认 → 在线 Option Selector（`7→64→64→32`，**正式部署零回档**） |
| 15:10–16:20 | 1:10 | 35 | 陈 · `P4.1` 4,500 局跨目标胜率 | 纯 PPTX | ~100 | **Part 4**：**27 训练 / 45 检查点 × 100 家族 = 4,500 局**（2,700 主臂 + 1,800 等成本臂；另 600 参考局）；同图展示三主臂与 88% 未改学生基线；0 超时 / 0 左侧发球罚分 |
| 16:20–17:30 | 1:10 | 36 | 陈 · `P4.2` 等帧成本对照与集中度 | 纯 PPTX | ~105 | **Part 4 (Depth & Scale)**：等模拟器帧数对照（Indago 差值 `+1.3/+1.0/+1.7 pp` 全部跨零）；`574/576` 重合与 `1–5` vs `25–28` 宏集中现象 + 可扩展性局限 |
| 17:30–18:35 | 1:05 | 37 | 陈 · `P5.1` 一句话总结与后续方向 | 纯 PPTX | ~95 | **Part 5**：**Single-Sentence Takeaway** + 三条证据串讲 + 后续扩大宏空间/多样性搜索与等预算稳健评测的现代 ML 联系 |
| 18:35–19:20 | 0:45 | 38 | 陈 · `P5.2` References、贡献与诚信 | 纯 PPTX | ~75 | **Part 5 / Integrity**：Nature 2015 / TOSEM 2024 Indago / 第三方库归属、三人真实分工、周六/周一双课共享证据声明、AI 辅助与人工核验披露 |
| 19:20–20:00 | 0:40 | 38 | 机动缓冲（不加新内容） | — | 0 | 吸收非母语临场停顿/切页延迟；随后进入独立 **2:00 英文 Q&A** |
| **总计** | **19:20** | **38 页** | **黄 6:20 · 沈 6:30 · 陈 6:30** | **5 Manim + 9 PPTX** | **~1,700 词** | **@100 wpm 精准落位，90–110 wpm 全程稳在 18–22 min 内** |

---

## 三、逐模块精确口径与防踩坑核验清单（直接指导 Clips 03–05 与纯 PPTX 制作）

### 第一棒：黄俊皓（0:00–6:20 · 1–17 页 · ~560 词）
- **`P1.1`–`P1.2`（页 1–2）**：
  - 论文贡献准确英文表述：*"Nature DQN learned policies from pixels and game rewards using the same algorithm and architecture across 49 Atari games—training a separate network per game—and achieved overall performance comparable to a professional tester."*（杜绝“单权重模型每款全超人类”误导）。
  - 现代 ML 联系聚焦可解释实践类比：*"Can a learner turn raw pixels into reliable actions when environment interaction is expensive?"*——引出我们的两个核心问题（RQ1：降规模 Pong 能否超越已发表人类分 `9.3`；RQ2：局部 Q 排序与合法对手下的策略鲁棒性）。
- **`A1`（页 3–10）**：[s01_rl_basics.py](../scenes/s01_rl_basics.py)（8 页版）+ 精简版 B1–B2 讲稿 [script_s01_rl.md](script_s01_rl.md)（≤195 词）。
  - 措辞严格准确：Slide 5 称 *"a processed screen"*；Slide 7 柱图横轴对应 `delay 0, 1, 50, 200 decisions`（`0.99^50 ≈ 0.61`, `0.99^200 ≈ 0.13`），口播仅念 `1.00` 和 `0.13`；Slide 8 明确 `7×7` 是示意裁块、`84×84` 为预处理分辨率。
- **`A2`（页 11–17）**：[s02_dqn_mechanism.py](../scenes/s02_dqn_mechanism.py)（7 页版）+ 精简版 B1–B2 讲稿 [script_s02_dqn.md](script_s02_dqn.md)（≤270 词）。
  - 措辞严格准确：Q 值定义为 *"expected discounted future return given this action"*；用 greedy 场景解释 `argmax Q` 并说明训练/评测含 `ε` 探索；Why CNN over MLP 准确表述为 **局部连接与权重共享（平移等变归纳偏置）**；Replay 说 *"reduces temporal correlation"*（不说“顺序学习必败”或“严格 i.i.d.”）；Target Net 说 *"makes the target more stable between copies"*（不说“保证平滑收敛”）；Reward clip 为 `[−1, +1]`（含 `0`）。

### 第二棒：沈坤龙（6:20–12:50 · 18–29 页 · ~560 词）
- **`P2`（页 18，Benchmark, Deviations & Real PyTorch Core）**：
  - **左栏（Benchmark & 三套时钟对照）**：明确区分三套时钟（页内括注 + 备注）：
    - **Paper (Nature 2015)**：报告 `50M frames`、49 游戏、1M replay；
    - **Released Torch7 driver**：`50M interaction-loop iterations`、50k-state 预热、后续 1M-state `ε` 衰减、10k-state target 周期；
    - **Our Project**：`2.5M / 5M decisions`（约 `10M / 20M nominal raw frames`），up to 4 emulator frames per decision，1 gradient update every 4 eligible decisions after `12.5k`-decision warm-up（期间 `ε` 从 `1.0` 已线性降至 `~0.955`，`250k` 步降至 `0.1`），`200,000 uint8` replay，target 每 `10,000 gradient updates` 同步；评测为独立环境、随机 no-op、每局上限 `18,000` real frames、固定最终计划检查点 30 局平均（无 best-checkpoint 挑选）。
  - **右栏（真实核心代码片段 #1：`miae01_dqn/agent.py` L104–125）**：6 行精简 PyTorch 代码直观落地 TD target（`with torch.no_grad(): next_q = self.target(...).max(1).values` + `.gather()` + `load_state_dict` 同步），直接把数学公式对应到真实工程代码。
  - 口播只讲影响最大的 3 点（预算、时钟、硬件差异），表格与代码留画面作 CS 工程支撑。
- **`A3`（页 19–22，Clip 03：2.5M 主档 → 5M 配对档）**：
  - **严格严禁将 `issue-28` 旧线直接连到 `issue-41` 5M 端点！** 必须采用独立分面或清晰分层标注两个数据来源：
    1. **页 19**：Visual-First 解释 HNS 标尺（Random `−20.7` = `0%`，Published Human `9.3` = `100%`，Paper DQN `18.9 ± 1.3` [跨评测局 SD]）；
    2. **页 20（`issue-28` 主档）**：三条种子曲线最终均值 `8.467`（3080 Laptop seed 1）、`−13.767`、`−14.867`（4070 Ti SUPER seeds 2/3）→ 汇总 **`−6.722 ± 13.165`**（跨 3 种子样本 SD，含跨机差异），HNS **`46.6%`**。全部高于 Random、均低于 Human `9.3`；
    3. **页 21（`issue-41` 4070 同机配对档）**：同轨迹 2.5M 中点 → 5M 终点：`−14.867 → 17.933` / `−13.767 → 18.100` / `−14.867 → 10.033`；配对中点 **`−14.500 ± 0.635`** → 终点 **`15.356 ± 4.610`**，净增 **`+29.856 ± 4.317`**（均标明跨 3 轨迹样本 SD）；
    4. **页 22（审慎结论）**：*"All three matched trajectories improved and their final means exceeded the published Pong human reference (9.3), while remaining below paper DQN (18.9)."*（删去“显著跃升”与“训练时长主导”，改为 *"Longer training helped under our fixed schedule."*；标题问句用 *"Does it exceed the published human score?"*）。
- **`P3.1`–`P3.2`（页 23–24）**：
  - **页 23（Practical Implications, Reproducibility & Code Evidence）**：
    - **真实代码片段 #2（`miae01_dqn/network.py` L45–47）**：2 行 `x = x.to(dtype=torch.float32) / 255.0` 直观展示 `uint8` 观测数组如何将 200k 个 `4×84×84` 栈从 `~22 GB`（float32）压至 `~5.6 GB`（十进制主机 RAM 数组量级）；50k/100k/200k 实测平均峰值 RSS 为 `2.32 / 3.64 / 6.35 GiB`（注：容量实验得分非单调且 200k seed 1 跨硬件，不归因给容量）；
    - **真实代码片段 #3（TF32 后端诊断开关）**：2 行 `torch.backends.cuda.matmul.allow_tf32 = False` / `cudnn.allow_tf32 = False`——4 份 SHA-256 核验权重（3 个 5M 目标 + 学生 29102）在 4 局归档完整回放中，CPU **4/4**、默认 CUDA **1/4**、关闭 TF32 的 CUDA **4/4**（仅支持固定权重推理敏感性，不声称是历史端到端训练差异唯一原因）；
    - 脚注交代：Colab L4 续训留存 8 份哈希核验的操作员导出摘要，原 VM stdout/resume 原始文件随实例删除（另有独立本地精确续训验证）；Windows 跑核心路径，真实双人需 Linux/WSL；权重/快照/ROM 不入 Git。
  - **页 24（Q 诊断与 Generalization 边界）**：
    - 单份冻结 4070 seed-1 checkpoint 上，64 家族产生 256 唯一分叉，仅 **30 对**（来自 28 家族）下一普通分结果相反；DQN 在 **9/30（30%）** 中将赢球动作排更高（family-cluster bootstrap 95% CI：`14.3%–46.7%`；备问 Wilson `16.7%–47.9%`）。称 *"local ranking agreement"*，说明目标量为下一普通分而非全局折扣回报；
    - Generalization 边界：1 款游戏、3 个固定目标、seed-1 开发的基策略，单人到双人分布变化即暴露脆弱性。
- **`A4`（页 25–29，Clip 04：双人合法对手与同状态因果干预）**：
  - 标题用客观问句：*"Can legal opponent moves change a frozen policy's actions?"*（避免 “Fooling / hijacking / 骗晕” 夸张词）；
  - **页 25**：双人环境协议——右侧固定冻结 5M DQN（`ε = 0.05`），左侧为基于像素几何的合法学生策略（`24→64→64→6`，规则教师示范）；普通分、单侧发球罚分、超时与歧义事件**分栏独立计数**，胜负以自然完赛普通比分为准；
  - **页 26**：**7–8 秒 21:2 短片**（`formal-70304`，画面明确标注 **`21–2 · 23 ordinary points, 0 serve penalties`**！）+ 第 476 帧回档检验（8 种 8-decision 窗口左侧均赢下一分 → 录像本身不能证明快速抖动是原因）；（注：#56 的 100 家族胜局 88/100 vs 86/100 及右侧普通分占比差 `−0.0223 [−0.0560, 0.0120]` 移入 Q&A 备问，绝不混为胜率差）；
  - **页 27**：**平行宇宙同状态分叉动画**（64 独立开局族，锁定完整模拟器状态、4 帧栈、双方 RNG 与计数，只改左侧 8 步合法动作；附 **4 行真实接口代码片段 #4**：完整状态克隆 → 8 步干预 → 严格恢复状态与 RNG，让 CS 听众一眼看到因果隔离的工程保证）→ 高亮 **`61–64 / 64` 家族在可观测球路出现差异前，右侧动作已被改写**；
  - **页 28**：单球净反转柱图——`Constant UP` 相对普通学生为 **`14 负→胜 · 5 胜→负 · 45 不变`**（单位：下一普通分）；
  - **页 29**：匹配窗口对照（`Alternating vs Blocked`：`5/12` 与 `7/3` 正/负反转，两探索性区间均跨 0，且边界位置可能饱和）→ 冷静总结并交棒：*"Legal moves can alter a frozen policy through observations. Can we discover useful ones under a fixed budget?"*

### 第三棒：陈博文（12:50–19:20 · 30–38 页 · ~580 词）
- **`A5`（页 30–34，Clip 05：Indago 迁移与 Option Learning）**：
  - **页 30**：问题引入 + 旧单人研究（Issue #25）准确一句带过：*原 laptop 2.5M seed-1 (`ε=0`) 在 100 开发开局全为正分（+2..+21）；从 200 候选池事前选测 random 64 与 surrogate-ranked 64 均 0 负分，单类数据无法验证失败排序，独立归档为阴性结果*（删去“无法拟合二分类代理”绝对说法）；明示双人部分是 **Pong adaptation of Indago**（原 Indago Parking 复现由周一项目另记）；
  - **页 31（Visual-First 解释 Surrogate）**：先用“慢速真机模拟 vs 廉价代理预筛”直觉图示，再命名 `Surrogate`（不编造“一毫秒”虚构数字）；
  - **页 32**：输入 **7 维实时像素几何特征**（排除种子、RAM、未来轨迹、目标 Q 值）+ **31 个合法动作宏**，按 **opening family** 严格划分 cold-start 训练/验证；
  - **页 33**：代理预测相对固定学生的**配对改善**，挑高潜力宏进真机同状态回档确认（回档仅用于离线配对证据收集）；
  - **页 34**：`Option Selector (7→64→64→32)` 用确认配对结果预热，再经 `250k` 适配决策在线学习何时执行宏或保留基策略——高亮声明：**正式完整对局零回档、零未来信息、纯实时运行**。
- **`P4.1`–`P4.2`（页 35–36）**：
  - **页 35（跨目标完整胜率）**：准确分母——**27 个训练过程 / 45 个冻结检查点评测 × 100 封闭家族 = 4,500 学习策略局**（三主臂 ordinary / random-assisted / Indago-assisted 各 900 局 = `2,700` + 两组 ordinary matched-cost 检查点各 900 局 = `1,800`；另有 unchanged student 与 teacher 参考策略 `2 × 3 × 100 = 600` 局；正式研究总计 `85,125,899` 实际模拟器帧）。4,500 局全部自然完赛（0 超时、0 歧义事件、0 左侧发球罚分，右侧发球罚分独立记录）。主图并列三主臂与 **88% 未改学生横线**，9 主臂 95% 交叉自助下界全部 > 50%（Indago：`90.7% / 88.7% / 97.7%`）；
  - **页 36（Equal Emulator-Frame Cost & Scalability）**：普通学习延长至与辅助训练+完整 standalone 搜索相同实际帧数（误差 ≤ 3 帧；拟合/查询墙钟时间单列）。Indago 三组差值 **`+1.3 [−6.7, 9.3]` / `+1.0 [−7.7, 9.7]` / `+1.7 [−3.0, 7.7]` pp** 全部跨 0 线（Random Target 2 `+9.7 [3.0, 16.7]` 备问，属未校正探索性结果）。揭示搜索集中现象与可能解释：31 宏空间下 Sampling 评遍全空间、与 HC 在 **`574 / 576`** 次决策重合、每轮仅选 `1–5` 个宏（随机 `25–28` 个）。补可扩展性一句：*"Replay grows with stored observations, and simulator search adds real interaction cost; one game and 31 macros leave large-scale behavior open."*
- **`P5.1`–`P5.2`（页 37–38）**：
  - **页 37（Single-Sentence Takeaway & Next Steps）**：
    > *"Benchmark scores are only one check: reliable policy evaluation also matches budgets, verifies numerical settings, and tests robustness under controlled changes."*
    - 口头串起三条核心发现（训练预算、局部因果、等帧成本）+ 后续研究（扩大宏空间、引入多样性/不确定性搜索，并用原有等帧对照检验）。
  - **页 38（References, Contributions & Academic Integrity）**：
    - 规范引用：Mnih et al. (*Nature* 2015, Extended Data Table 2 & Torch7 release)；Biagiola & Tonella, *Testing of Deep Reinforcement Learning Agents with Surrogate Models* (*ACM TOSEM* 2024, Indago)；CleanRL / SB3 / ALE-Py / Gymnasium / PettingZoo / Multi-Agent ALE（见 `THIRD_PARTY_NOTICES.md`）；页脚同步注明各页证据编号（Issue #25/#28/#40/#41/#44/#56/#57）；
    - 双课共享声明：*"Saturday's DQN project and Monday's Indago project share the same versioned Pong evidence; the experiments are counted once."*
    - 精确分工（对齐 `docs/course-report.md` Table 11）：
      - 黄俊皓（2260032112）：ReplayBuffer、Trainer 实现与独立 Windows 验收；
      - 沈坤龙（2260031685）：Envs、Trainer 整合修复、checkpoint/resume、预算扩展与历史挑战者；
      - 陈博文（2260031814）：QNetwork、Agent/Runner、独立评测、原 laptop/5880 与数值诊断、当前因果/搜索研究与交付准备。
    - AI 辅助披露：明确 AI 辅助用于代码草稿、分析与汇报材料准备，全部关键数字、图表解读与署名均经团队人工核对（`v1.0` 成员审批以 Issue #30 实际记录为准，现场不提前宣称已审批）。

---

## 四、2 分钟英文 Q&A 快速索引与分工绑定（15% 评分保障）

| Q&A 高频主题（详见 `docs/presentation-notes.md` 15 问） | 秒跳页码 | 主答人 | 20–30 秒英文短答要点 |
| --- | :---: | :---: | --- |
| DQN 概念、CNN vs MLP、Q 值、`uint8` 内存、10k updates | **11–18** | 黄俊皓 | 6 动作输出；`uint8` 观测数组省 4× 主机 RAM；10k gradient updates 显式记入偏差表 |
| 2.5M vs 5M 口径、两种 SD、硬件差异、TF32、Q 诊断 9/30、L4 续训 | **18–24** | 沈坤龙 | 主档跨 3 种子 SD vs 论文跨局 SD；4070 配对消除跨机混杂；TF32 仅证固定权重推理敏感；Q 探针仅测局部下一普通分 |
| 21:2 案例、普通分/发球罚分、64 家族因果、交替 vs 分块、100 家族占比差 | **25–29** | 沈坤龙 | 21:2 全是普通分且 8 窗口全赢；因果来自 64 独立完整状态分叉；交替优势未确立 |
| 旧单人 0 负分、Indago 迁移区别、4,500 局构成、等帧成本、574/576 重合、共享证据与复现入口 | **30–38** | 陈博文 | Pong adaptation 非 Parking 原复现；2,700+1,800=4,500 + 600 参考；等帧差均跨零；共享版本化证据只计一次 |

---

## 五、制作与排练进度

- [x] **A1 (`Clip 01`)**：[`s01_rl_basics.py`](../scenes/s01_rl_basics.py)（8 页步进，含 `γ=0.99` 直觉柱图）+ B1–B2 精简英文稿 [`script_s01_rl.md`](script_s01_rl.md)
- [x] **A2 (`Clip 02`)**：[`s02_dqn_mechanism.py`](../scenes/s02_dqn_mechanism.py)（7 页步进，`arrange_in_grid()`）+ B1–B2 精简英文稿 [`script_s02_dqn.md`](script_s02_dqn.md)
- [x] **Codex (`gpt-6.2-sol`, `high`) 严格审查与修订落地**：[codex-outline-review.md](codex-outline-review.md) 全部 C1–C4 / M1–M9 / m1–m2 均已合入本定稿
- [x] **A3 (`Clip 03`)**：[`s03_replication_budget.py`](../scenes/s03_replication_budget.py)（4 页步进：HNS 直觉 → `issue-28` 主档 → `issue-41` 4070 配对档 → 审慎结论）+ B1–B2 精简英文稿 [`script_s03_results.md`](script_s03_results.md)
- [x] **A4 (`Clip 04`)**：[`s04_causal_challenger.py`](../scenes/s04_causal_challenger.py)（5 页步进：双人协议 → `21–2` 普通分短片 + 第 476 帧 8 窗口 → 64 家族同状态分叉 `61–64/64` + 4 行真实代码 → `14/5/45` 反转 → 交替/分块跨零）+ B1–B2 精简英文稿 [`script_s04_causal.md`](script_s04_causal.md)
- [x] **A5 (`Clip 05`)**：[`s05_indago_search.py`](../scenes/s05_indago_search.py)（5 页步进：旧单人 #25 0 负分 → Visual-First Surrogate → 7 特征/family split/31 宏 → 真机回档确认 → 实时 `OptionSelector 7→64→64→32`）+ B1–B2 精简英文稿 [`script_s05_indago.md`](script_s05_indago.md)
- [x] **P1–P5（9 页同母版纯 PPTX）+ 合并脚本 [`build_final_deck.py`](../scripts/build_final_deck.py) + 38 页全局页码 [`MIAE01-Final-Presentation.pptx`](../renders/MIAE01-Final-Presentation.pptx) + 静态 PDF 备份 [`MIAE01-Final-Presentation-Backup.pdf`](../renders/MIAE01-Final-Presentation-Backup.pdf) + 9 页讲稿 [`script_static_slides.md`](script_static_slides.md)**（待三人定时英文盲练 #47）
