# MIAE01 Pong DQN 期末展示交接文档（Handoff Summary — 38 页定稿版）

- **更新日期**：2026-12-11
- **仓库与分支**：`benyinshisan/MIAE01E1-1` · 分支 `feat/report-video`
- **当前阶段**：**38 页中文定稿版（Living Pong 3Blue1Brown 故事版）已本地全量渲染、实机视频合成并经 PowerPoint 逐页视觉核验**。
- **核心成品**：`report-video/renders/MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx`（20.43 MB，31 页自动播放内嵌视频 + 7 页静态页，页脚 `1/38`–`38/38`）。

---

## 1. 最新 38 页结构总览（中文定稿版）

| 页码 | 幕次 / 场景 | 负责人 | 核心内容与最新改动 |
| --- | --- | --- | --- |
| P1 | 封面（静态） | 黄俊皓 | 标题、双人 Pong 架构图、五幕总览 |
| P2–P9 | `RLBasicsPong`（8 页动画） | 黄俊皓 | **已修复 P2**（纯 Pong 规则，不剧透奖励）；**已修复 P9**（中英文同步明确区分左侧天青框「完整 `84 × 84` 全场灰度图，含左对手拍 + 球 + 右 DQN 拍 + 计分板」与右侧碧青框「`7 × 7` 局部像素放大」） |
| P10–P16 | `DQNMechanism`（7 页动画） | 黄俊皓 | **已修复 P13**（6 个 Q 值面板排版与首次出现的 `Q / s / a` 符号解析条）与 Noto SC 上标字形 |
| P17–P19 | `s14 / s16 / s15`（3 页代码动画） | 黄俊皓 | $\varepsilon$-Greedy、200k `uint8` ReplayBuffer（省 4× 内存）、Bellman TD 更新代码流 |
| P20 | 第二幕复现总览（静态） | 沈坤龙 | 高亮 **★ 本项目复现 2.5M（`−6.72 ± 13.17`）** 与 **★ 本项目复现 5.0M（`+15.36 ± 4.61`）**、`4×` RAM、TF32=OFF `4/4` 精确回放 |
| **P21** | **4×4 实机学习演化单页动画**（`p21_learning_montage_zh_1080p60.mp4`） | 沈坤龙 | **旧 P21–P24 整合升级为单页 1080p60 旗舰动画**：左侧 0.00M–5.00M 16 阶段真实 6× 加速 ALE Pong 逐格展开成 4×4 矩阵（持续实时播放），右侧同步绘制 `runs/pong-budget-5m-seed{1,2,3}/evaluations.json` 真实 3 种子均值 `±1σ` 曲线至 `+15.36 ± 4.61` 并衔接挑战者压力测试 |
| **P22–P25** | **`ChallengerStoryBridge`（4 页转折动画，P24 为实机合成）** | 沈坤龙 | P22 冻结 5M DQN 提出合法挑战者 → P23 `ball_tracker` 79,484 示范 + 24 维几何 + MLP 行为克隆（98.09% 准确率）→ **P24 左侧 `258/300`（86.0%）胜利卡片 + 右侧叠入仓库真实 `21:2` 对局录像后半段（`25.0s–50.57s`，`17:0 → 20:1 → 20:2 → 21:2`）** → P25 目标升级为 `min Score(冻结 DQN)` |
| P26–P29 | `Act3LivingPongAnomaly`（4 页动画） | 沈坤龙 | 第三幕同状态因果分叉（`61–64 / 64` 动作翻转）；**已删去原 P30 并行代码页**，并在 P29 补入 `净逆转：14 负转胜 · 5 胜转负 · 45 不变` 与过渡句 `→ 下一步：用 Indago 搜寻薄弱点` |
| P30–P33 | `Act4LivingPongIndago`（4 页动画） | 陈博文 | 第四幕：Indago 适配 Pong（31 个合法开局宏、7 维特征、在线 Option Selector、正式对局零回滚） |
| P34–P38 | 第五幕与结尾（5 页静态） | 陈博文 | 4,500 局胜率初看（`90.7% / 88.7% / 97.7%`）→ 严格等帧反转（`+1.3 / +1.0 / +1.7 pp`，95% CI 全跨 0）→ 31 宏空间坍缩（`574/576 = 99.7%`）→ 总结金句 → 成员分工与 Q&A |

---

## 2. 本地一键复现命令

```powershell
# 1. 重建 P21 1080p60 动画（若调整视觉参数）
.\.venv-train\Scripts\python.exe report-video\scripts\render_p21_learning_montage.py --clips-dir report-video\cache\montage_clips --out report-video\renders_zh\p21_learning_montage_zh_1080p60.mp4

# 2. 重合成 P24 实机 21:2 动画
.\report-video\.venv\Scripts\python.exe report-video\scripts\compose_p24_real_demo.py

# 3. 装订 38 页中文 PPTX 并用本机 PowerPoint 导出全页 QA 拼图
.\report-video\.venv\Scripts\python.exe report-video\scripts\build_story_deck_zh.py
.\report-video\.venv\Scripts\python.exe report-video\scripts\qa_story_deck_zh.py
```
