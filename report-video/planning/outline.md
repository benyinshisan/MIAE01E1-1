# MIAE01 Final Presentation 定稿大纲（38 步 Living Pong 故事版 · 19:20）

> **定稿对应产物**：
> - 主演示文稿：`MIAE01-Final-Presentation-LivingPong-38step.pptx`（英文版） / `MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx`（完全中文版）
> - 静态 PDF 备用版：`MIAE01-Final-Presentation-LivingPong-38step-Backup.pdf` / `MIAE01-Final-Presentation-LivingPong-38step-ZH-Backup.pdf`
> - 构建脚本：`report-video/scripts/build_story_deck.py` + `report-video/scripts/build_story_deck_zh.py`
> - 配套文档：[交接与进度总结](handoff-summary.md) · [弱基础极简口语稿](easy-spoken-speech.md) · [15 题高频课堂 Q&A](qa-bank.md)

---

## 一、制作基线与控时安全设计

- **官方要求**：20 分钟全英文汇报（课堂容差 ±10%，即 `18:00–22:00`）+ 独立 `2:00` 英文 Q&A。
- **非母语语速基线**：弱基础极简口语稿全篇约 **`~1,600` 词**，按 **`85–95 wpm`** 稳定落在 **`17:45–19:00`** 安全区。
- **视觉与叙事原则**：
  1. **故事主线优先**：围绕 **5 个 Act** 递进展开（Pixels → DQN → Replication → Anomaly & Causal Fork → Indago Search → Equal-Frame Twist）。
  2. **代码与公式可视化联动**：在 Act 1 与 Act 3 穿插 4 段 1080p TokyoNight 代码执行流动画（`s14` $\varepsilon$-Greedy、`s16` `uint8` Replay Buffer、`s15` Bellman Q-Update、`s17` 64-Env Parallel Fork）。
  3. **一页一结论（Act 5 拆页）**：末尾数据页拆分为 5 页（`P34–P38`），做到“先看胜率 → 再揭等帧反转 → 再解释 31 宏坍缩 → 独立金句总结 → 致谢 Q&A”，不剧透、不堆字。

---

## 二、38 步总览与三人分工时间轴

| 累计时间 | 段长 | 页码 | 讲者 & Act | 形式 / 对应文件 | 英文词数 | 核心叙事任务 |
| --- | ---: | :---: | --- | --- | ---: | --- |
| 0:00–0:25 | 0:25 | **P1** | 黄 · Cover | 静态（`build_p1_cover`） | ~30 | 开场破题：只看像素机器能学会打 Pong 吗？预告 5-Act 故事 |
| 0:25–2:35 | 2:10 | **P2–P9** | 黄 · Act 1A | Manim 8 步（`s01_rl_basics.py`） | ~190 | 纯 Pong 规则（上/停/下、得 1 分、21 分制）→ Agent/Env 闭环 → `+1/-1` 奖励与累积回报 `G` → `γ=0.99` → `84×84` 像素矩阵 |
| 2:35–4:45 | 2:10 | **P10–P16** | 黄 · Act 1B | Manim 7 步（`s02_dqn_mechanism.py`） | ~210 | 单帧速度歧义 → 4 帧堆叠 → Nature CNN → Experience Replay → Frozen Target Network → 2×2 闭环 |
| 4:45–6:25 | 1:40 | **P17–P19** | 黄 · Act 1C | 3 段代码流（`s14` / `s16` / `s15`） | ~145 | `select_action` $\varepsilon$-Greedy 概率带 → `uint8` 环形缓冲省 4× RAM → Bellman Target + Huber Clip + 10k updates 同步 + **交棒沈坤龙** |
| 6:25–7:15 | 0:50 | **P20** | 沈 · Act 2 概览 | 静态（`build_p20_replication`） | ~75 | 单人 `ALE/Pong-v5` 基准标尺（Random −20.7 / Human +9.3 / Paper 18.9）+ 5M 达 +15.36、4× RAM、TF32 4/4 复现总览 |
| 7:15–9:15 | 2:00 | **P21–P24** | 沈 · Act 2 动画 | Manim 4 步（`s19_act2_living_pong_evolution.py`） | ~165 | 现场看 Pong 球拍进化：0M 随机抽搐 (−20.7) → 2.5M 主档 (−6.72 ± 13.17) → 5M 同机配对 (+15.36 ± 4.61，3 种子全超 Human) → 抛出鲁棒性悬念 |
| 9:15–11:25 | 2:10 | **P25–P28** | 沈 · Act 3 动画 | Manim 4 步（`s18_act3_living_pong_anomaly.py`） | ~175 | 冻结 5M DQN 冠军 → 引入合法像素几何对手（左侧）→ 同状态分叉演示左拍合法动作触发右拍 Q 值反转与漏球 → 规模化结论 |
| 11:25–12:35 | 1:10 | **P29** | 沈 · Act 3 代码流 | 1 段代码流（`s17_3b1b_parallel_pong_flow.py`） | ~95 | 64 个独立开局族克隆完整模拟器状态 + 8 步合法宏干预 → 球路分叉前 **61–64 / 64** 动作改写、`14 负→胜 / 5 胜→负 / 45 不变` + **交棒陈博文** |
| 12:35–14:55 | 2:20 | **P30–P33** | 陈 · Act 4 动画 | Manim 4 步（`s20_act4_living_pong_indago.py`） | ~200 | 88.0% 未改学生基线 → 31 合法开局宏 + 随机覆盖 25–28/31 → Indago 代理引导塌缩到 1–5/31（574/576 重合）→ 90.7%–97.7% 胜率抛出“等帧了吗？”悬念 |
| 14:55–15:50 | 0:55 | **P34** | 陈 · Act 5.1 | 静态（`build_p34_act5_winrates`） | ~85 | 4,500 局完整双人对局胜率（`88.7%–97.7%`）、0 超时 / 0 左侧发球罚分、88.0% 基线对照 |
| 15:50–16:50 | 1:00 | **P35** | 陈 · Act 5.2 | 静态（`build_p35_act5_equal_frame`） | ~95 | **全篇反转**：按完全相等模拟器帧数（±3 帧）拉齐后，Indago 净增益 `+1.3 / +1.0 / +1.7 pp` 全部跨 0（~0 pp Δ）；说明 Target 2 Random `+9.7 pp` 属未校正探索项 |
| 16:50–17:45 | 0:55 | **P36** | 陈 · Act 5.3 | 静态（`build_p36_act5_collapse`） | ~85 | 为什么没能进一步加速：31 宏空间太小，Sampling 与 HC `574/576` (99.7%) 决策一致，引导搜索塌缩于 `1–5` 宏 |
| 17:45–18:40 | 0:55 | **P37** | 陈 · Act 5.4 | 静态（`build_p37_act5_takeaway`） | ~90 | 一句话核心总结 + 三大支柱（匹配预算、验证因果与数值、扩大宏空间与多样性搜索） |
| 18:40–19:20 | 0:40 | **P38** | 陈 · Credits | 静态（`build_p38_credits`） | ~60 | 文献归属、三人分工、统一可复现 Pong 归档与 AI 辅助/人工核验声明 → 进入 2:00 Q&A |
| **总计** | **~18:30** | **38 步** | **黄 · 沈 · 陈** | **31 动画 + 7 静态** | **~1,600 词** | **85–95 wpm 全程稳在 18:00–22:00 安全区内** |

---

## 三、不可违背的学术与数据口径红线

1. **Nature 2015 时钟区分**：Paper 报告 `50M frames`（49 游戏各自独立训练）；本项目为 `2.5M / 5M decisions`（约 `10M / 20M nominal raw frames`，`200k uint8` replay，target 每 `10,000 gradient updates` 同步）。
2. **2.5M 与 5M 样本边界**：`issue-28` 主档均值 `−6.722 ± 13.165`（跨 3 种子样本 SD）；`issue-41` 同机 4070 配对轨迹为 `−14.500 ± 0.635 → +15.356 ± 4.610`（净增 `+29.856 ± 4.317`），三条轨迹均超过已发表人类分 `+9.3`。
3. **TF32 复现边界**：固定 4 局归档回放中 CPU `4/4`、默认 CUDA `1/4`、关闭 TF32 的 CUDA `4/4`——仅证明固定权重推理数值敏感性。
4. **双人合法对手与因果口径**：`21:2` 案例为 23 个普通分、0 发球罚分；因果证据来自 64 家族完整状态分叉（球路分叉前 `61–64 / 64` 动作改写、`14 负→胜 / 5 胜→负 / 45 不变`；交替 vs 分块区间跨 0）。
5. **Indago 迁移与 4,500 局口径**：正式对局**零回档、纯实时**；`4,500` 学习策略局 = `2,700` 三主臂 + `1,800` 等帧普通学习控制臂（另有 `600` 参考局，总计 `85,125,899` 实际模拟器帧）；Indago 胜率 `90.7% / 88.7% / 97.7%`，等帧净差 `+1.3 / +1.0 / +1.7 pp` 全部跨 0，Sampling 与 HC `574 / 576` 重合。
