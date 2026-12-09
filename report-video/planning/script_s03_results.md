# Clip 03 演讲稿：2.5M 主档复现与 5M 同机配对扩展（B1–B2 精简版 · `s03_replication_budget`）

- **主讲人**：沈坤龙（第二棒）
- **对应全局页码**：**Pages 19–22**（共 4 页 · [`s03_replication_budget_1080p60.pptx`](../renders/slides/s03_replication_budget_1080p60.pptx)）
- **目标语速与时长**：约 **175–185 词**，按 B1–B2 稳健语速 `~95–105 wpm` 加上曲线绘制动画停顿，合计约 **2 分 05 秒 – 2 分 15 秒**（对应总排期 `7:10–9:20`）。
- **设计要点**：
  - 全程短句易读，具体每条种子的三位小数和跨硬件备注保留在画面，口播只读关键锚点（`9.3`、`-6.72`、`46.6%`、`-14.50`、`+15.36`、`18.9`）；
  - 严格落实 Codex 审查意见（C2 / M1 / M3 / M4）：绝不将 `issue-28` 混合硬件曲线拼接到 `issue-41` 5M 端点；明确区分跨种子样本 SD 与论文跨评测局 SD；慎用归因词（用 *"Longer training helped under our fixed schedule"* 代替“训练时长主导”）。

---

## 逐页翻页同步演讲稿（`/` 表示自然换气停顿）

### Slide 1（全局页 19）· HNS 标尺（Visual First, Symbol Second）· ~30 秒 · 48 词
> **操作**：切入第 19 页，等温度计标尺与右侧公式卡片淡入、黄色圈出 `Human +9.3` 后开口。

> "Before showing our curves, / let's define the scale. Raw Pong scores / run from minus 21 to plus 21. Human-Normalized Score sets random play / at zero percent, / and the published human score of 9.3 / at 100 percent. Notice this is a normalized score, / not a match win rate."

*(提示：画面已标明 Paper DQN `18.9 ± 1.3` 是跨评测局 SD，不必口播重复，留给 Q&A 或第 22 页轻带。)*

---

### Slide 2（全局页 20）· 主档 2.5M 决策（`issue-28` 真实 CSV）· ~35 秒 · 48 词
> **操作**：`[Click]` 三条真实曲线依次绘出，右侧 3 张统计卡弹出并圈出红框 `Below Human`。

> "Here is our primary 2.5-million-decision archive / across three seeds. All three learn well above random, / yet every seed stays below the 9.3 human line. The mean is minus 6.72, / or 46.6 percent HNS, / with mixed GPUs across seeds. So 2.5 million decisions / does not exceed human play."

---

### Slide 3（全局页 21）· 同机 4070 配对扩展 2.5M → 5.0M（`issue-41` 真实 CSV）· ~35 秒 · 46 词
> **操作**：`[Click]` 先出现左侧 3 个 2.5M 起点，随后三条箭头同步爬过 `Human 9.3` 虚线并在终点闪光。

> "Was 2.5 million decisions / simply too short? To test budget fairly / without mixing hardware, / we pair 2.5M midpoints / and 5M finals / inside three 4070 runs. Every single trajectory climbs above 9.3, / jumping from minus 14.50 / to plus 15.36—a paired gain of nearly 30 points."

---

### Slide 4（全局页 22）· 审慎结论与过渡到工程复现（`P3.1`）· ~28 秒 · 41 词
> **操作**：`[Click]` 1×3 对比卡依次出现，绿框高亮 `Matched 5.0M`，底部过渡语淡入后切下一页纯 PPTX（Page 23）。

> "So our verdict is clear. At 2.5M decisions, / we stay below human level. At 5M on fixed hardware, / all three runs pass 9.3, / while staying below paper DQN's 18.9. Longer training helped under our schedule. Next: / engineering and reproducibility."

---

## 现场高频 Q&A 英文短答（20 秒内，B1–B2 顺口版）

- **Q: Why not connect Seed 1 (+8.47) from 2.5M directly to the 5M line?**
  - **A:** "Because Seed 1 at 2.5M ran on a 3080 Laptop, / while the 5M runs all used a 4070 Ti SUPER. Mixing GPUs on one curve would confound hardware with training budget, / so we only pair midpoints and finals / inside the same 4070 runs."
- **Q: Why is your 5M mean (15.36) still below the Nature paper's 18.9?**
  - **A:** "Our 5M run is 20 million nominal frames / with a 200k replay buffer, / whereas the Nature paper trained for 50 million frames / with a 1-million buffer. Also, our SD is across three training seeds, / while the paper's 1.3 is across evaluation games."
- **Q: Is the +29.86 gain statistically significant?**
  - **A:** "With only three seeds, / we avoid strong significance claims. What we can show clearly is / all three paired runs moved in the same upward direction / by 24.9 to 32.8 points."
