# MIAE01 汇报视频与演示文稿 — 当前进度与交接文档

- **更新时间**：2026-12-09 18:21（UTC+8）
- **工作区路径**：`D:\orca-workplace\MIAE01E1-1\动画工作树\report-video`
- **目标交付**：一份 **38 页离线可播放的 3Blue1Brown 风格混合式 PPTX**（29 页 `manim-slides` 交互式动画 + 9 页同母版纯 PPTX 静态页，带全局页码 `1/38`–`38/38` 与静态 PDF 备份）及配套 B1–B2 英文逐页演讲稿。

---

## 一、核心规格与硬性要求（接手必读）

| 维度 | 已锁定规格 | 依据来源 |
| :--- | :--- | :--- |
| **课程与时长** | **19:20 主体汇报 + 0:40 缓冲**（总口播预算 `~1,700` 词）+ 独立 **2:00 Q&A** | 官方 PDF `2609_MIAE01_Presentation_Instruction (1).pdf` + 课堂录音 `MIAE01-1_requirements(1).pdf` |
| **语言与语速** | 全英文汇报；三位主讲人均非母语（B1–B2），锁定 **`100 wpm`**（安全区间 `90–110 wpm` → `18:10–21:05`） | 用户明确要求压缩语速 |
| **听众定位** | **有 CS 基础的本科生**（非零基础大一）；需穿插 **4 段真实仓库精简代码（2–6 行）** 与架构图 | 官方 PDF + 用户要求 |
| **三人分工** | 第一棒 **黄俊皓**（0:00–6:20，Pages 1–17，`~560` 词）；第二棒 **沈坤龙**（6:20–12:50，Pages 18–29，`~560` 词）；第三棒 **陈博文**（12:50–19:20，Pages 30–38，`~580` 词） | [outline.md](planning/outline.md) |
| **视觉风格** | 3Blue1Brown `#1C1C1C` 深炭黑底色 + `Cambria / Cambria Math / Consolas` + `adithya-s-k/manim_skill` 规范 | [visual-spec.md](planning/visual-spec.md) · [style_3b1b.py](scenes/style_3b1b.py) |
| **审校基准** | 已通过 Codex（`gpt-6.2-sol`, `high`）全量核验，全部 `C1–C4` / `M1–M9` / `m1–m2` 问题已合入定稿大纲 | [codex-outline-review.md](planning/codex-outline-review.md) |

---

## 二、当前进度总表（已完成 19/29 页动画，整体制作进度 ~55%）

### 2.1 基础设施与规划文档（100% 完成）
- [x] **隔离环境与工具链**：`report-video/.venv`（Python 3.12，`manim==0.22.1`, `manim-slides==5.7.1`, `python-pptx==1.0.2`, `imageio-ffmpeg==0.8.2`, `av==19.0.2`）；`manim_skill` 已克隆至 `report-video/cache/manim_skill`。
- [x] **统一 3b1b 样式库**：[scenes/style_3b1b.py](scenes/style_3b1b.py)
- [x] **一键渲染与多格式导出脚本**：[scripts/render.py](scripts/render.py)（自动输出 1080p60 MP4 + `manim-slides` PPTX + 单文件离线 HTML，含 Windows PPTX 文件占用自动降级 `_latest.pptx` 机制）。
- [x] **总大纲与视觉/分镜规范**：
  - [planning/outline.md](planning/outline.md)（38 页混合结构 + 逐模块防踩坑口径 + 4 处代码片段规划 + Q&A 索引表）
  - [planning/codex-outline-review.md](planning/codex-outline-review.md)（Codex 审查原报告，归档留痕）
  - [planning/visual-spec.md](planning/visual-spec.md)（配色、字体、Visual-First 与 `arrange_in_grid()` 规范）
  - [planning/scenes.md](planning/scenes.md)（Clip 01–03 分镜脚本，Clip 04–05 待追加）

### 2.2 逐模块交付状态

| 模块 | 全局页码 | 类型 | 主讲人 | 状态 | 产物与核验指标 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`P1.1–1.2`** | 1–2 | 纯 PPTX | 黄俊皓 | ⬜ 待做 | 标题/成员/论文准确贡献/现代 ML 问题与 RQ1–RQ2 |
| **`A1` (Clip 01)** | 3–10 | Manim 动画 | 黄俊皓 | ✅ **已完成并目检** | [s01_rl_basics.py](scenes/s01_rl_basics.py) · **8 页** [PPTX](renders/slides/s01_rl_basics_1080p60.pptx) / [HTML](renders/slides/s01_rl_basics_1080p60.html) / [MP4](renders/s01_rl_basics_1080p60.mp4) · 讲稿 [script_s01_rl.md](planning/script_s01_rl.md)（**196 词**） |
| **`A2` (Clip 02)** | 11–17 | Manim 动画 | 黄俊皓 | ✅ **已完成并目检** | [s02_dqn_mechanism.py](scenes/s02_dqn_mechanism.py) · **7 页** [PPTX](renders/slides/s02_dqn_mechanism_1080p60.pptx) / [HTML](renders/slides/s02_dqn_mechanism_1080p60.html) / [MP4](renders/s02_dqn_mechanism_1080p60.mp4) · 讲稿 [script_s02_dqn.md](planning/script_s02_dqn.md)（**267 词**） |
| **`P2`** | 18 | 纯 PPTX | 沈坤龙 | ⬜ 待做 | Benchmark 三套时钟对照 + **代码片段 #1**（`miae01_dqn/agent.py` L104–125 TD target/同步） |
| **`A3` (Clip 03)** | 19–22 | Manim 动画 | 沈坤龙 | ✅ **已完成并目检** | [s03_replication_budget.py](scenes/s03_replication_budget.py) · **4 页** [PPTX](renders/slides/s03_replication_budget_1080p60.pptx) / [HTML](renders/slides/s03_replication_budget_1080p60.html) / [MP4](renders/s03_replication_budget_1080p60.mp4) · 讲稿 [script_s03_results.md](planning/script_s03_results.md)（**183 词**） |
| **`P3.1–3.2`** | 23–24 | 纯 PPTX | 沈坤龙 | ⬜ 待做 | 工程复现与 **代码片段 #2**（`network.py` L45–47 `uint8/255.0`）、**#3**（TF32 开关 4/4 vs 1/4）；Q 诊断 9/30（30%）与泛化边界 |
| **`A4` (Clip 04)** | 25–29 | Manim 动画 | 沈坤龙 | ⬜ **下一优先** | 5 页步进：双人协议 → 7–8s `21–2` 普通分短片 + 帧 476 检验 → 64 家族同状态分叉 `61–64/64` + **代码片段 #4**（状态克隆/恢复）→ `14/5/45` 净反转 → 交替/分块跨零 |
| **`A5` (Clip 05)** | 30–34 | Manim 动画 | 陈博文 | ⬜ 待做 | 5 页步进：旧单人 #25 0 负分 → Visual-First Surrogate → 7 像素特征/family split/31 宏 → 真机回档确认 → 实时 `OptionSelector 7→64→64→32` |
| **`P4.1–4.2`** | 35–36 | 纯 PPTX | 陈博文 | ⬜ 待做 | 4,500 学习局 + 600 参考局完整胜率（Indago 90.7%/88.7%/97.7% vs 88% 基线）；等帧成本差跨零、574/576 搜索集中与可扩展性 |
| **`P5.1–5.2`** | 37–38 | 纯 PPTX | 陈博文 | ⬜ 待做 | 一句话总领结论 + 后续方向；References、三人贡献、共享证据单次计量声明、AI 声明与跨课程边界 |
| **合稿与质检** | 1–38 | 脚本构建 | 全员 | ⬜ 待做 | `scripts/build_final_deck.py` 合并 9 静态 + 29 动画页为单份离线 `MIAE01-Final-Presentation.pptx`（全局页码 `1/38`–`38/38`）+ 静态 PDF 备份 + 三人定时英文盲练 |

---

## 三、开发规范与不可违背的红线

### 3.1 Manim 动画与视觉排版红线
1. **禁止硬编码大跨度世界坐标**：所有主体排版必须使用 `VGroup.arrange_in_grid()`、`VGroup.arrange()`、`.next_to()`、`.to_edge()`、`.move_to(ORIGIN)` 与 `.scale_to_fit_width()`。
2. **Visual First, Symbol Second**：每次引入新数学符号或新概念（如 Clip 01 的 `γ`、Clip 03 的 HNS、Clip 05 的 `Surrogate`），必须先用直观图形动画展示其作用，再出现符号或公式。
3. **顶部安全区规则**：居中标题放 `to_edge(UP, buff=0.28)`，副标（如 `Metric: ...`）必须放在标题下划线正下方居中（`next_to(underline, DOWN, buff=0.11)`），**禁止放右上角**（会撞长标题，也需为最终合并 PPTX 留出页码角标空间）。
4. **渲染后强制逐页抽帧目检**：每次渲染完必须按 `cache/slides/<Scene>.json` 抽出每一页的定格末帧 PNG，用 `read_file` 逐张检查重叠、压线、截断，修复至零瑕疵再进入下一段。

### 3.2 学术与数据口径红线（Codex 审校锁死，严禁跑偏）
1. **Nature 2015 贡献与时钟**：同一算法/架构在 49 款 Atari 游戏上**分别独立训练**（绝不说单一模型每款都超人类）；严格区分 Paper `50M frames`、Torch7 `50M iterations`、本项目 `2.5M / 5M decisions`（`10M / 20M nominal raw frames`）及 target 每 `10,000 gradient updates` 同步。
2. **Clip 03（已落实，P3/P5 复述须一致）**：`issue-28` 主档混合 GPU（3080 Laptop seed 1 `+8.47` + 4070 seeds 2/3）与 `issue-41` 同机 4070 配对（`-14.50 ± 0.64 → +15.36 ± 4.61`）不可混接；明确区分跨种子样本 SD 与论文跨评测局 SD（`18.9 ± 1.3`）。
3. **Clip 04（`issue-56` / `21:2`）**：
   - 标题用客观问句 *"Can legal opponent moves change a frozen policy's actions?"*（禁用 `Fooling / hijacking / 骗晕` 等夸张词）；
   - `21:2` 录像（`formal-70304`）实为 **23 个普通分、0 个发球罚分**，且帧 476 处 8 种 8-decision 窗口左侧均赢下一分——**绝不能说 `21:2` 证明发球失灵或快速抖动有效**；
   - 因果证据来自 64 个独立完整状态分叉：**`61–64 / 64`** 家族在球路分叉前右侧动作已改写；`Constant UP` 单球净反转为 **`14 负→胜 / 5 胜→负 / 45 不变`**；`Alternating vs Blocked` 两个探索性区间均跨 0。
4. **Clip 05 & `P4`（`issue-57` & `issue-25`）**：
   - 明确声明双人部分是 **Pong adaptation of Indago**（原 Parking 复现属另一门课）；
   - 旧单人研究（`issue-25`）：100 开发开局全正分（`+2..+21`），从 200 候选池事前测得 random 64 与 surrogate-ranked 64 均 0 负分（注意代理已拟合，**不要说“无法拟合代理”**）；
   - 4,500 学习策略局 = **27 训练过程 / 45 冻结检查点 × 100 封闭家族**（`2,700` 三主臂 + `1,800` 两组等帧普通臂），另有 `600` 参考局，总计 `85,125,899` 实际帧；
   - Indago 胜率 `90.7% / 88.7% / 97.7%`（未改学生 `88%`），等帧对照差 `+1.3 / +1.0 / +1.7 pp` 全部跨 0；Sampling 与 HC 在 `574 / 576` 决策重合（仅选 `1–5` 宏 vs 随机 `25–28` 宏）。

---

## 四、常用命令与环境踩坑速查

### 4.1 标准渲染、抽帧与验词命令（均可直接在沙盒内运行）
```powershell
# 1. 渲染并导出 1080p60 MP4 + PPTX + 单文件 HTML
report-video\.venv\Scripts\python.exe report-video\scripts\render.py report-video\scenes\<scene_file>.py <SceneClass> -q h --slides --html

# 2. 抽取各页定格末帧用于视觉目检（将 <SceneClass> 替换为实际类名）
report-video\.venv\Scripts\python.exe -c "import json, subprocess, pathlib, imageio_ffmpeg; root = pathlib.Path('report-video/cache'); out = root / 'qa_<tag>'; out.mkdir(exist_ok=True); cfg = json.loads((root / 'slides/<SceneClass>.json').read_text(encoding='utf-8')); ff = imageio_ffmpeg.get_ffmpeg_exe(); [subprocess.run([ff, '-y', '-sseof', '-0.08', '-i', str(root / s['file']), '-frames:v', '1', str(out / f'slide_{i+1:02d}.png')], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for i, s in enumerate(cfg['slides'])]; print('Extracted:', len(cfg['slides']))"

# 3. 精确统计英文讲稿口播词数（排除 Q&A 部分）
report-video\.venv\Scripts\python.exe -c "import re, pathlib; txt = pathlib.Path('report-video/planning/<script>.md').read_text(encoding='utf-8').split('## 现场高频')[0]; lines = [l[2:].strip().strip(chr(34)) for l in txt.splitlines() if l.startswith('> ' + chr(34))]; counts = [len(re.findall(r'[A-Za-z0-9]+(?:-[A-Za-z0-9]+|[.][0-9]+|[a-z]+)?', q)) for q in lines]; print('Per-slide:', counts, 'Total:', sum(counts), f'(@100wpm={sum(counts)/100*60:.0f}s)')"
```

### 4.2 已解决的环境与 Manim 坑点（避免重踩）
1. **MiKTeX 未初始化（`latex failed`）**：不要使用 `MathTex` / `Tex`；统一使用 `style_3b1b.py` 提供的 Pango 文本函数 `make_math()`、`math_var()`、`make_serif()`（`Cambria` / `Cambria Math`），渲染快 10 倍且零 LaTeX 依赖。
2. **`manim-slides render -qh` 参数冲突**：`-h` 会被拦截成 `--help`，统一走 `report-video/scripts/render.py`（先调 `python -m manim render -qh` 生成 `cache/slides/<Scene>.json`，再调 `manim-slides convert`）。
3. **背景色类型错误**：`camera.background_color` 必须用 `ManimColor("#1C1C1C")`（已封装在 `setup_3b1b_scene(self)`），传 raw `str` 会导致 `manim-slides` 崩溃。
4. **Windows PPTX 锁文件**：注意当前目录下存在 `~$s01_rl_basics_1080p60.pptx` 与 `~$s03_replication_budget_1080p60.pptx`（用户正在 PowerPoint 打开预览）。重导同名 PPTX 若遇 `PermissionError`，`render.py` 会自动输出 `*_latest.pptx`；最终合并前请关闭 PowerPoint 预览。
5. **Manim 细节坑**：`Text` 会剥离首尾空格（公式词元间用 `.arrange(RIGHT, buff=...)`）；`Transform` 前景元素需抬高 `z_index` 防止被深色矩形遮挡；`Arrow` 显式传 `tip_length=0.18–0.20`；`Circumscribe` 后必须加 `self.wait(0.20)` 避免停帧残留淡出框。
6. **沙盒内 `git` / `orca` 限制**：本目录为 Orca worktree，沙盒内 `git status` 会因 `.git` 指向外部主仓报错，联网安装或调用 `orca` CLI 需使用 `BypassSandbox: true`；所有 Manim 渲染与 `python-pptx` 合成在沙盒内均可正常运行。

---

## 五、下一步接手清单（按顺序执行）

### Step 1：制作 **Clip 04（`A4` · Pages 25–29）** — 双人合法对手与因果干预
- **输入数据与真实代码参考**：
  - 因果汇总与视频诊断：`docs/evidence/issue-56/causal-study-v1/summary.json`、`docs/evidence/issue-56/causal-study-v1/video-diagnostic.json`、`docs/evidence/issue-56/README.md`
  - 真实代码片段 #4（状态克隆/8步干预/恢复）：`miae01_dqn/pong_intervention.py` 与 `miae01_dqn/pong_arena.py`
- **交付目标**：
  - `report-video/scenes/s04_causal_challenger.py`（5 页 `manim-slides`，含 4 行精简真实快照代码卡片 + 7–8s 风格化或真实截取 `21–2` 普通分演示）
  - 渲染 `1080p60` MP4/PPTX/HTML + 5 页抽帧目检通过
  - `report-video/planning/script_s04_causal.md`（B1–B2，**≤180 词**，含 Q&A）
  - 同步补充 `planning/scenes.md` 并勾选 `planning/outline.md`

### Step 2：制作 **Clip 05（`A5` · Pages 30–34）** — Indago Pong 迁移与实时 Option Learning
- **输入数据与真实代码参考**：
  - 旧单人阴性结果：`docs/evidence/issue-25/single-player-v1/summary.json`、`docs/evidence/issue-25/README.md`
  - 双人代理搜索与选项学习：`docs/evidence/issue-57/pilot/behaviour-pilot-v1/summary.json`、`docs/evidence/issue-57/formal/results.md`、`miae01_dqn/pong_failure_search.py`、`miae01_dqn/pong_option_learning.py`
- **交付目标**：
  - `report-video/scenes/s05_indago_search.py`（5 页 `manim-slides`，第 31 页严格按 Visual-First 解释 `Surrogate`）
  - 渲染 `1080p60` MP4/PPTX/HTML + 5 页抽帧目检通过
  - `report-video/planning/script_s05_indago.md`（B1–B2，**≤205 词**，含 Q&A）
  - 同步补充 `planning/scenes.md` 并勾选 `planning/outline.md`

### Step 3：生成 **9 页同母版 3b1b 纯 PPTX（`P1`–`P5`）** + 统一合并脚本
- **脚本目标**：编写 `report-video/scripts/build_final_deck.py`（使用已安装的 `python-pptx`）：
  1. 以与 Manim 一致的 `#1C1C1C` 背景、`Cambria` / `Consolas` 字体和 3b1b 配色生成 9 页静态页：
     - `P1.1–1.2`（Pages 1–2）
     - `P2`（Page 18：三套时钟表 + 真实代码片段 #1 `miae01_dqn/agent.py` L104–125）
     - `P3.1–3.2`（Pages 23–24：真实代码片段 #2 `miae01_dqn/network.py` L45–47 + #3 TF32 开关 + Q 诊断 9/30 图/数据 `docs/evidence/issue-44/summary.json`）
     - `P4.1–4.2`（Pages 35–36：直读 `docs/evidence/issue-57/formal/analysis/outcomes.csv`、`contrasts.csv`、`costs.csv`、`search.csv`）
     - `P5.1–5.2`（Pages 37–38：Single-Sentence Takeaway + 后续 + References + 贡献与声明）
  2. 将 9 页静态页与 5 份 `manim-slides` PPTX（`s01` 8页 + `s02` 7页 + `s03` 4页 + `s04` 5页 + `s05` 5页 = 29 页）按 [outline.md](planning/outline.md) 顺序合并为单一离线演示文件 `report-video/renders/MIAE01-Final-Presentation.pptx`（共 **38 页**），统一加印右下角全局页码 `1/38`–`38/38`。
  3. 同步导出 9 页静态页的 B1–B2 口播稿（补齐整场 `~1,700` 词合稿），并在合并前清理历史冗余产物：
     - `report-video/renders/slides/s01_rl_basics_1080p60_gamma.pptx`（旧 7 页版本，**切勿误合并**）
     - `report-video/renders/s01_rl_basics_720p30.mp4`（早期 720p 样片）
  4. 导出静态 PDF 备份（供教室设备视频解码异常时兜底），并安排三人定时英文盲练与现场离线播放验证。
