# 视觉与动画规范（3Blue1Brown 风格 · 对齐 `manim_skill`）

本规范依据 [`adithya-s-k/manim_skill`](https://github.com/adithya-s-k/manim_skill) 中的 `manim-composer` 与 `manimce-best-practices` 提炼而成，确保全系列 8 段动画具备原汁原味的 **3Blue1Brown** 数学教学美学（而非普通深色 UI/PPT 卡片风）。

## 1. 画布与基础规格

- **画幅与帧率**：`1920 × 1080 @ 60fps`（预览 `720p30`）
- **经典 3b1b 背景**：纯哑光深炭灰 **`#1C1C1C`**（不叠加多余的背景网格与装饰性角标；仅在坐标系/函数图场景才绘制 `Axes` 或 `NumberPlane`）
- **容器风格**：采用 3b1b 标志性的**低饱和半透明填充（`fill_opacity=0.22–0.30`）+ 清晰单色细描边（`stroke_width=2.5`）**，用 `DrawBorderThenFill` 入场，不使用发光霓虹边框或弹窗式卡片。

## 2. 语义色彩规范（Manim 原生 3b1b 色阶）

| 语义角色 | Manim 常量 | Hex | 适用场景 |
| --- | --- | --- | --- |
| 画布背景 | `BG_3B1B` | `#1C1C1C` | 全局背景 |
| 屏幕底色 | `COURT_BG` | `#111111` | Pong 画面底色 |
| **Agent / DQN / Action** | `BLUE_C` / `BLUE_E` | `#58C4DD` | 右侧球拍、策略网络、动作流 |
| **State / Pixels / Frame** | `TEAL_C` / `TEAL_E` | `#5CD0B3` | 屏幕观察、帧堆叠、特征输入 |
| **Reward / Aha 高亮** | `YELLOW` / `GOLD_C` | `#FFFF00` | 奖励信号、`Circumscribe` 重点圈注 |
| **Positive / Win** | `GREEN_C` / `GREEN_E` | `#83C167` | `+1` 得分、胜率提升 |
| **Negative / Opponent** | `RED_C` / `RED_E` | `#FC6255` | `-1` 丢分、挑战者/干扰序列、异常隐患 |
| **Environment / Fork** | `PURPLE_C` / `PURPLE_E` | `#9A72AC` | 环境规则、同状态回档分叉 |
| 主/次文字 | `WHITE` / `GREY_B` | `#FFFFFF` / `#BBBBBB` | 标题、注释与辅助说明 |

## 3. 核心 3b1b 动效与叙事法则（来自 `manim_skill`）

1. **Show, don't just tell**：不用文字弹窗解释“输入是原始像素”，直接用镜头放大 Pong 局部区域，展开 `7×7` 像素数值矩阵让听众亲眼看见。
2. **新变量引入铁律（Visual First, Symbol Second）**：每次引入新数学符号或变量（如 `γ`、`ε`、`θ⁻`、`Q(s, a)`、`HNS`）前，必须先用图形/动画直观展示“为什么需要它、它在现实中对应什么变化”，等观众建立直觉后再命名符号并变形写入公式；严禁直接空降未解释的变量。
3. **网格化相对布局**：禁止硬编码大跨度世界坐标，多元素排布统一使用 `VGroup.arrange_in_grid()`、`VGroup.arrange()` 与 `.next_to()`。
4. **Progressive Disclosure（渐进揭示）**：公式随叙事逐项长出，绝不一次性整块塞给观众。
5. **Transform, Don't Replace**：尽量用 `ReplacementTransform`、镜头缩放平移（`MovingCameraScene`）保持空间连续性，避免生硬切页。
6. **CS 本科视角与精简真实代码片段（呼应 Moodle PDF）**：面向具备 CS 本科与基础 ML 知识的听众，在关键机制与工程页精选 **4 处 2–6 行真实仓库 PyTorch/系统代码**（深底 `#111111` + `Consolas` + 3b1b 语法高亮），仅作工程视觉锚点，口播点关键一行、不逐字念语法。
7. **标志性 3b1b 动画原语**：
   - `MovingCameraScene` 镜头推近特写 + `Restore` 拉远全景
   - `TracedPath(..., dissipating_time=0.4)` 运动轨迹尾迹
   - `ShowPassingFlash` 沿弧线传输的能量流光
   - `DrawBorderThenFill` + `LaggedStart` 错峰构建视觉元素
   - `Circumscribe(..., color=YELLOW)` 与 `Indicate` 制造“顿悟时刻（Aha Moment）”
8. **Fast-fast-SLOW 节奏**：铺垫轻快（0.5–0.8s），核心概念与顿悟瞬间放慢（1.2–1.8s + 留白呼吸）。
