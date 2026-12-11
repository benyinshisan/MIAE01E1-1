# MIAE01 汇报视频与演示文稿 — 当前进度与交接文档

- **更新时间**：2026-12-12（37 页中英文动画版）
- **当前分支**：`feat/report-video`
- **当前交付**：[中文动画 PPT](../docs/deliverables/MIAE01-Final-Presentation-LivingPong-37step-ZH.pptx) · [英文动画 PPT](../docs/deliverables/MIAE01-Final-Presentation-LivingPong-37step-EN.pptx)。两版各 37 张（30 张内嵌视频 + 7 张静态页），共用[逐页大纲](planning/outline.md)和[逐字稿](planning/easy-spoken-speech.md)。英文版每页附英文演讲者备注。页码、动画和统计口径见[交接摘要](planning/handoff-summary.md)。第二、三节保留历史制作记录。

---

## 一、核心规格与硬性要求（接手必读）

| 维度 | 已锁定规格 | 依据来源 |
| :--- | :--- | :--- |
| **课程与时长** | 主体 18:00–22:00，当前 1,674 词并留 45 秒指图、翻页与交棒。Q&A 另计 2:00 | [逐页大纲](planning/outline.md#控时与分工) |
| **语言与语速** | 全英文，B1–B2，边放边讲，按 88–95 wpm 预计主体 18:22–19:46 | [逐字稿](planning/easy-spoken-speech.md) |
| **听众定位** | CS基础本科生；3段教学简化代码 + 架构图 | 当前37页大纲 |
| **三人分工** | 黄俊皓 P1–P18；沈坤龙 P19–P28；陈博文 P29–P37 | [outline.md](planning/outline.md) |
| **视觉风格** | 两版画布使用 `#0F1115`。英文衬线正文和公式使用 Cambria。P16–P18 共用 Consolas 代码面板和四空格缩进 | [逐页大纲](planning/outline.md) |

---

## 二、历史制作记录（早期 38 页合稿与代码流模板）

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
2. **样本与视频边界**：`issue-28`混合硬件2.5M −6.722±13.165，与`issue-41`同机 RTX 4070 Ti SUPER 配对 −14.500±0.635→+15.356±4.610 分开统计，配对增益+29.856±4.317。P20 左侧为跨种子实存权重的技能示例，中段调整 epsilon；D01–D16 来自多个存档。右侧独立使用真实三种子评估，随机−20.7 为论文参考线。
3. **Clip 04（`issue-56` / `21:2`）**：禁用 `Fooling / hijacking / 骗晕` 等夸张词；`21:2` 实为 23 个普通分、0 个发球罚分；因果证据来自 64 家族状态分叉（`61–64 / 64` 动作改写、`14/5/45` 净反转）。
4. **Clip 05（`issue-57` & `issue-25`）**：明确为 **Pong adaptation of Indago**；旧代理已拟合且0负分；31宏、7特征、在线Option Selector正式零回档；4,500学习策略局+600参考局共85,125,899实际帧，0超时/0左罚分。90.7/88.7/97.7%；等帧±3帧，+1.3/+1.0/+1.7pp的95%区间跨0，未检出可靠优势而非证明零效应；T2 Random +9.7pp为探索性结果；Sampling与HC 574/576同选。
5. **推理与示意边界**：TF32 OFF 在固定权重推理回放中恢复 4/4 一致；P25–P27 的球路与 Q 值为机制示意，P28 的因果证据来自独立 64 家族审计。Constant UP 的 14/5/45 为下一普通分结果，交替与分块的对比区间跨 0。

---

## 五、当前交付复核

1. 两份成品均已通过 PowerPoint 全页导出和 OfficeCLI 结构校验。每版 37 页、30 个内嵌视频、7 张静态页，无版面越界警告。P16–P18、P25 已从成品视频逐帧验证小字入场。
2. 使用桌面 PowerPoint 打开下载的 PPTX，按逐字稿演练。指图、翻页和交棒共预留 45 秒。演讲设备的离线播放待现场确认。
