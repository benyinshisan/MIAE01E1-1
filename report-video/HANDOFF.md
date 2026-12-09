# MIAE01 汇报视频与演示文稿 — 当前进度与交接文档

- **更新时间**：2026-12-10 00:08（UTC+8）
- **当前分支**：`feat/report-video`
- **目标交付**：一份 **38 页离线可播放的 3Blue1Brown 风格混合式 PPTX**（29 页 `manim-slides` 交互式动画 + 9 页同母版纯 PPTX 静态页，带全局页码 `1/38`–`38/38` 与静态 PDF 备份），以及 **3Blue1Brown 风格代码执行可视化模板**（`select_action.py` 已定稿，待推广至其余代码动画）。

---

## 一、核心规格与硬性要求（接手必读）

| 维度 | 已锁定规格 | 依据来源 |
| :--- | :--- | :--- |
| **课程与时长** | **19:20 主体汇报 + 0:40 缓冲**（总口播预算 `~1,700` 词）+ 独立 **2:00 Q&A** | 官方 PDF `2609_MIAE01_Presentation_Instruction (1).pdf` + 课堂录音 |
| **语言与语速** | 全英文汇报；三位主讲人均非母语（B1–B2），锁定 **`100 wpm`** | 用户明确要求压缩语速 |
| **听众定位** | **有 CS 基础的本科生**；需穿插 **4 段真实仓库精简代码** 与架构图 | 官方 PDF + 用户要求 |
| **三人分工** | 第一棒 **黄俊皓**（Pages 1–17）；第二棒 **沈坤龙**（Pages 18–29）；第三棒 **陈博文**（Pages 30–38） | [outline.md](planning/outline.md) |
| **视觉风格** | 主体 38 页：`#1C1C1C` 3b1b 底色；代码流专题动画：`TokyoNight`（`#1A1B26`）+ `adithya-s-k/manim_skill` 动效规范 | [style_3b1b.py](scenes/style_3b1b.py) · [s14_3b1b_master_flow.py](scenes/s14_3b1b_master_flow.py) |

---

## 二、当前进度总表（38 页合稿已完成，代码流模板已定稿）

### 2.1 主体 38 页演示文稿（`s01`–`s05` + `build_final_deck.py`）— ✅ 已合成
- [x] **Manim-Slides 29 页动画全部完成并渲染**：
  - `A1` (`s01_rl_basics.py`, 8 页) · `A2` (`s02_dqn_mechanism.py`, 7 页) · `A3` (`s03_replication_budget.py`, 4 页)
  - `A4` (`s04_causal_challenger.py`, 5 页，`script_s04_causal.md`)
  - `A5` (`s05_indago_search.py`, 5 页，`script_s05_indago.md`)
- [x] **9 页同母版静态页与全量合稿完成**：
  - [scripts/generate_static_charts.py](scripts/generate_static_charts.py) + [scripts/build_final_deck.py](scripts/build_final_deck.py) + [planning/script_static_slides.md](planning/script_static_slides.md)
  - 已生成 `renders/MIAE01-Final-Presentation.pptx`（22 MB，38 页离线可播）与 `renders/MIAE01-Final-Presentation-Backup.pdf`（4.9 MB）。

### 2.2 代码执行可视化专题（`s06`–`s14`）— ✅ 旗舰模板已定稿
围绕 `select_action.py`（$\varepsilon$-Greedy）进行了多轮视觉与动效迭代，最终定稿为 **`scenes/s14_3b1b_master_flow.py`（`ThreeB1BMasterFlow`，1080p 60fps）**：
- `s06_code_debugger.py` – `s09_code_flow_select_action.py`：初期代码调试器与概率带方案探索（方案 1 堆叠分段概率带 + 随机游标胜出）。
- `s10_flat_3b1b_select_action.py` – `s12_flat_3b1b_clean_flow.py`：扁平纯黑 3b1b 风格与 `actions`/`greedy`/`eps`/`u`/`act` 1-to-1 变量绑定。
- `s13_tokyo_night_clean_flow.py`：引入 `manim-themes` **TokyoNight** 配色，修复 `else:` 分支切换时的长条闪烁 bug。
- **`s14_3b1b_master_flow.py`（当前最新旗舰模板）**：结合 `adithya-s-k/manim_skill` 重构全部入场、变形与强调动效，并以 **1080p 60fps** 消除顿挫感，经抽帧目检通过。

---

## 三、经验总结与 Manim 3Blue1Brown 规范（Skill 沉淀）

本次已将以下核心经验同步沉淀为可复用 Agent Skill：**`manim-3b1b-codeflow`**。

### 3.1 动效与流畅度核心经验（避坑必看）
1. **禁用 `double_smooth` 做数值/标签位移**：
   - `manim` 的 `double_smooth(t)` 在 $t=0.5$ 处导数为 0，会导致飞跃画面的数字或标签在半路明显“刹停”再二次加速。
   - **正解**：`ReplacementTransform`、`TransformFromCopy` 等跨区域移动统一使用单段 S 型曲线 `rate_func=smooth`（入场生长可用 `rush_from`）。
2. **不要把“出现”与“移动”拆成两段独立 `play()`**：
   - 先 `Write`/`FadeIn` 停稳再 `ReplacementTransform`，会在起飞前留下僵硬顿挫。应使用 `TransformFromCopy(..., path_arc=...)` 直接从源元素弧线拉出。
3. **消除状态切换闪烁（离散槽位 + 平滑透明度）**：
   - 若用单个 `ValueTracker` 从 `-1.0` 连续动画到 `4.0`，会依次扫过中间槽位 `0..3`，导致 `else:` 分支触发时 Explore 子矩形闪一下。
   - **正解**：`hl_slot.set_value(target)` **离散瞬时赋值**，再用 `hl_alpha.animate.set_value(1.0)` 配合 `interpolate_color` 平滑渐亮。
4. **随机数滚动用连续 `ValueTracker` 替代 `wait(0.07)` 换字**：
   - 在 30fps 下 `0.07s` 会跨 2–3 帧产生抖动；改用 `ValueTracker` + `always_redraw` 在 `0.45s` 内按 `smooth` 连续收敛，配合 60fps 渲染极度顺滑。

### 3.2 `manim_skill` + `manim-themes` 视觉与结构规范
1. **1-to-1 变量绑定原则**：右上角伪代码（`select_action.py` 共 8 行）中出现的每一个变量（`actions`, `greedy`, `eps`, `u`, `act`），必须在左侧画布或右下角小窗有明确对应的几何或数值映射，绝不出现“死变量”。
2. **Progressive Disclosure（渐进式揭示）**：按阅读流依次展开：`Write(title)` → `Create(nline)` → `LaggedStart` 展开刻度与代码行 → `GrowFromEdge(strips, LEFT, rate_func=rush_from)`。
3. **Transform, Don't Replace + 视觉聚焦**：`greedy` 选中先用 `Circumscribe(q_up_rect)` 框选再弧线飞入 Exploit 区间；`u` 落地与球拍击球加 `Flash`；底部用 `CubicBezier` 自绘大括号动态标注 $P(\text{greedy} = \text{``UP''}) = 1 - \varepsilon = 0.95$。
4. **TokyoNight 高对比配色（已实测最佳）**：
   - 背景 `#1A1B26`、面板 `#141620`、边框 `#3B4261`
   - 概率带渐变 `#243559 → #2E4C80 → #2F6C94 → #2A858C`，高亮激活态使用深翠绿 `#256E5E`（确保白色文字高对比度），未选中压暗 `#202436`
   - 强调色：青 `#7DCFFF`、绿 `#9ECE6A`、焦点黄 `#FFD447`
5. **无 LaTeX 环境兼容**：当系统缺失 `standalone.cls` 时，禁用 `MathTex`/`Tex`，改用 `MarkupText`（`DejaVu Serif` 斜体变量 + `Liberation Mono` 代码）+ `scripts/vscode_highlight.py` 语法高亮。
6. **强制质检流程**：所有场景以 `manim -r 1920,1080 --fps 60` 渲染，并用 `ffmpeg` 抽取开场、Explore、Exploit 关键帧目检无重叠后再交付。

---

## 四、学术与数据口径红线（不可违背）

1. **Nature 2015 时钟区分**：Paper `50M frames`、Torch7 `50M iterations`、本项目 `2.5M / 5M decisions`（`10M / 20M nominal raw frames`）及 target 每 `10,000 gradient updates` 同步。
2. **Clip 03 样本边界**：`issue-28` 混合 GPU 与 `issue-41` 同机 4070 配对不可混接。
3. **Clip 04（`issue-56` / `21:2`）**：禁用 `Fooling / hijacking / 骗晕` 等夸张词；`21:2` 实为 23 个普通分、0 个发球罚分；因果证据来自 64 家族状态分叉（`61–64 / 64` 动作改写、`14/5/45` 净反转）。
4. **Clip 05（`issue-57` & `issue-25`）**：明确为 **Pong adaptation of Indago**；`issue-25` 代理已拟合且 0 负分（不要说“无法拟合代理”）；4,500 学习策略局 + 600 参考局；Indago 胜率 `90.7% / 88.7% / 97.7%`，等帧差跨 0，Sampling 与 HC 在 `574 / 576` 决策重合。

---

## 五、下一步接手清单

1. **推广 `s14_3b1b_master_flow.py` 模板至其余三段代码动画**：
   - `Q-Update`（TD target / Bellman 误差更新）
   - `Replay Buffer`（经验池环形写入与均匀采样）
   - `Parallel Pong`（多环境并行步进）
2. **集成与最终交付**：
   - 将定稿后的代码动画 MP4 嵌入/更新至 `MIAE01-Final-Presentation.pptx`（如需要），重新导出 `MIAE01-Final-Presentation-Backup.pdf`。
   - 进行三人全英文（`100 wpm`）计时盲练与现场离线播放验证。
