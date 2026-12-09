# MIAE 报告视频设计与制作目录（`report-video/`）

本目录专用于 **MIAE01 — Nature DQN (Pong) 复现与对抗研究** 课程报告视频的策划、分镜、动画源码与合成工作。

> 选用独立顶层目录 `report-video/` 而非 `docs/` 或 `videos/` 的原因：
> - 仓库根 `.gitignore` 已忽略 `videos/`（原用于强化学习回放录像），避免视频设计与源码被 Git 误忽略；
> - `docs/` 保持纯文档与正式报告/演讲交付物的整洁，避免混入动画代码、素材和本地渲染缓存；
> - 本目录内置独立 `.gitignore`，仅跟踪策划文档、分镜、动画源码和脚本，不提交大体积渲染视频与音频成品。

## 目录结构

```text
report-video/
├── README.md              # 本说明与上游数据/素材索引
├── .gitignore             # 忽略本地渲染产物、预览视频与缓存文件
├── planning/              # 策划、大纲、分镜与视觉规范
│   ├── outline.md         # 视频结构与时长规划
│   ├── storyboard.md      # 分镜与旁白脚本
│   └── visual-spec.md     # 画幅、帧率、配色、排版与动效规范
├── scenes/                # 动画源码（如 Manim / Remotion / Python / HTML 动画）
├── assets/                # 视频专用素材（配音、音效、自定义图形等；原图表优先直接复用 docs/report-figures/）
├── scripts/               # 辅助工具（数据提取、字幕/配音处理、FFmpeg 合成等）
└── renders/               # 本地渲染输出与预览成片（Git 忽略）
```

## 上游权威材料索引（只读参考）

制作视频时，所有数字、结论与图表口径均以仓库现有归档文档为准：

- **完整英文报告**：[`docs/course-report.md`](../docs/course-report.md) · [`docs/deliverables/MIAE01-DQN-report.pdf`](../docs/deliverables/MIAE01-DQN-report.pdf)
- **演讲稿与幻灯片（16 页 / 约 20 分钟）**：[`docs/presentation-notes.md`](../docs/presentation-notes.md) · [`docs/deliverables/MIAE01-DQN-presentation.pptx`](../docs/deliverables/MIAE01-DQN-presentation.pptx)
- **项目总览与交付清单**：[`README.md`](../README.md) · [`docs/course-delivery.md`](../docs/course-delivery.md)
- **已有报告图表**：[`docs/report-figures/`](../docs/report-figures/)
  - `main-learning.png`（主实验 2.5M 三随机种子学习曲线）
  - `budget-pairs.png`（2.5M → 5M 配对预算扩展对比）
  - `causal-effects.png`（因果干预效应）
  - `cross-target-wins.png`（跨目标胜率对比）
  - `option-training-scores.png`（训练得分曲线）
  - `search-cost-curves.png`（搜索开销曲线）
- **核心数值证据**：
  - 2.5M 主实验：[`docs/evidence/issue-28/`](../docs/evidence/issue-28/)
  - 5M 预算扩展：[`docs/evidence/issue-41/`](../docs/evidence/issue-41/)
  - Q 值动作排序诊断：[`docs/evidence/issue-44/`](../docs/evidence/issue-44/)
  - 对抗挑战者正式实验：[`docs/evidence/issue-57/`](../docs/evidence/issue-57/)

## 约定与注意事项

1. **大文件不入库**：`renders/` 下所有视频/中间帧及各类音视频二进制文件均由本目录 `.gitignore` 忽略；仅将脚本、配置和可复现生成代码提交到 Git。
2. **口径一致**：涉及 2.5M 主实验、5M 扩展、Q-value 排序诊断及双人 Pong 对抗实验时，区分各自环境、指标与结论边界（参见 [`docs/replication-claims.md`](../docs/replication-claims.md) 与 [`docs/deviations.md`](../docs/deviations.md)）。
3. **技术栈已定（Manim）**：采用 **Manim Community Edition** 制作 8 段独立短动画（`1920×1080 @ 60fps` MP4，英文画面标签，嵌入课程 PPT），详见 [`planning/outline.md`](planning/outline.md)。后续在 `scenes/` 中按 `s01_` ~ `s08_` 组织各段场景源码。
