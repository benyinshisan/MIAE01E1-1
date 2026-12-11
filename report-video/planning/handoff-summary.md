# MIAE01 Pong DQN 期末展示交接文档（Handoff Summary — 38 页定稿版）

- **更新日期**：2026-12-11
- **仓库与分支**：`benyinshisan/MIAE01E1-1` · 分支 `feat/report-video`
- **当前阶段**：**38 页中文定稿版（Living Pong 3Blue1Brown 故事版）已本地全量渲染、实机视频合成并经 PowerPoint 逐页视觉核验**。
- **核心成品**：`report-video/renders/MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx`（31 页自动播放内嵌视频 + 7 页静态页，页脚 `1/38`–`38/38`；最新大小与验证见 `cache_zh/qa_zh38/validation.json`）。
- **本次审计**：[presentation-audit.md](presentation-audit.md)；口播精确1,641词（738/500/403），88–95 wpm加45秒明确停顿，约18:01–19:24；Q&A另2分钟。

---

## 1. 最新 38 页结构总览（中文定稿版）

| 页码 | 幕次 / 场景 | 负责人 | 核心内容与最新改动 |
| --- | --- | --- | --- |
| P1 | 封面（静态） | 黄俊皓 | 标题、双人 Pong 架构图、五幕总览 |
| P2–P9 | `RLBasicsPong`（8 页动画） | 黄俊皓 | **已修复 P2**（纯 Pong 规则，不剧透奖励）；**已修复 P9**（中英文同步明确区分左侧天青框「完整 `84 × 84` 全场灰度图，含左对手拍 + 球 + 右 DQN 拍 + 计分板」与右侧碧青框「`7 × 7` 局部像素放大」） |
| P10–P16 | `DQNMechanism`（7 页动画） | 黄俊皓 | **已修复 P13**（6 个 Q 值面板排版与首次出现的 `Q / s / a` 符号解析条）与 Noto SC 上标字形 |
| P17–P19 | `s14 / s16 / s15`（3 页代码动画） | 黄俊皓 | 明示四动作教学简化（正式六动作）；95% 指利用分支概率；200k `uint8`；非终止 TD 示例，Huber 对 TD 误差的导数限幅、updates 计数同步 |
| P20 | 第二幕复现总览（静态） | 沈坤龙 | 主档混合硬件 `−6.722 ± 13.165` 与独立同机配对 `−14.500 ± 0.635 → +15.356 ± 4.610` 分开；增益 `+29.856 ± 4.317`；论文50M帧/49独立模型 vs 本项目2.5M/5M决策；TF32固定权重4/4 |
| **P21** | **4×4 实机技能示例与独立评估曲线** | 沈坤龙 | 左侧 D01–D16 是示例序号：0–1M实存快照+跨种子2.5M/5M存档，中段调整epsilon，**不是单次训练的连续检查点**；右侧独立加载三份 evaluations.json，只画真实评估点（2.5M配对−14.50→5M+15.36±4.61），论文随机−20.7只作参考线 |
| **P22–P25** | **`ChallengerStoryBridge`（4 页转折动画，P24 为实机合成）** | 沈坤龙 | P22 冻结5M目标；P23 79,484示范、24维几何MLP动作准确率98.09%，100%另指开发像素待发检测召回；P24 258/300=86.0%与真实 21:2 的 17 连得分片段（源片 t=4.0–23.4s，左拍停顶边抖动，1.5× 播放）；P25目标升级为极小化冻结DQN得分 |
| P26–P29 | `Act3LivingPongAnomaly`（4 页动画） | 沈坤龙 | 明示球路/Q值为机制示意；真实统计为按干预不同 `61–64/64`，Constant UP 下一普通分14负转胜/5胜转负/45不变；交替vs分块区间跨0；不从21:2单录像推出因果 |
| P30–P33 | `Act4LivingPongIndago`（4 页动画） | 陈博文 | 第四幕：Indago 适配 Pong（31 个合法开局宏、7 维特征、在线 Option Selector、正式对局零回滚） |
| P34–P38 | 第五幕与结尾（5 页静态） | 陈博文 | 4,500学习策略局+600参考局；90.7/88.7/97.7%；等帧+1.3/+1.0/+1.7pp均跨0，表述为未检出可靠优势，不能证明零效应；31宏/574÷576；扩展P38文字区域避免内容越出；**P38 分工按实际交付署名**：黄俊皓＝回放缓冲区·训练主循环·跨模块测试·Windows 独立验收；沈坤龙＝Atari 环境·断点续训·5M 延展·像素挑战者·**当前 38 页中英文动画 PPT**；陈博文＝QNetwork·Agent/Runner·独立评估器·因果与等帧实验·课程报告及 16 页初版 PPT |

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
