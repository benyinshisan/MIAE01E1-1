# MIAE01 汇报大纲严格审查

## 1. 总体判定（Executive Verdict）

**Needs Revision。建议修订后再制作 Clips 03–05。** 原始实验材料足以支撑一场有分析深度的课程汇报，最有说服力的三条证据是同轨迹延长训练、双人同状态干预、以及加入总帧成本后仍无法确立 Indago 优势。当前大纲同时保留两套交接时间，且会把 Nature 的 49 游戏结论、21:2 的计分和 4,500 局的构成讲错或讲得含混。2.5M 与 5M 的主要汇总值可从归档 CSV 重算，问题集中在图如何连接、数字如何标注，以及口播如何界定结论。

依据已直接提取并通读的两份本地 PDF。下文 **M** 指 [Moodle Presentation Instruction](<C:/Users/shenk/Downloads/2609_MIAE01_Presentation_Instruction (1).pdf>)，页码按文件印出的 1–2 页，封面另计。**C** 指 [课堂录音整理要求](<C:/Users/shenk/Documents/xwechat_files/wxid_y5311a3vosf322_a729/temp/RWTemp/2026-12/671972b18e977c5b46fe26bf63ec3927/MIAE01-1_requirements(1).pdf>)，页码按 1–3 页。证据缩写 **O**、**R**、**N**、**D**、**L** 分别指 [大纲](outline.md)、[课程报告](../../docs/course-report.md)、[已有讲稿及问答](../../docs/presentation-notes.md)、[偏差表](../../docs/deviations.md)、[交付记录](../../docs/course-delivery.md)。本次查阅了两个现有 Clip 的逐页脚本和 PPTX 包结构。未进行教室设备测试或三人实录，时长为桌面估算。

| Moodle 评分项 | 当前大纲估计 | 主要扣分风险 |
| --- | ---: | --- |
| Technical Accuracy（25%） | 17–20 / 25，高 | 49 游戏措辞、论文帧钟换算、视频归因、主臂与成本臂的计数。Clip 02 还需明确 discounted return。 |
| Analytical Depth（25%） | 17–21 / 25，中高 | 有配对、反例和等成本对照。训练时长的“主导”措辞、跨目标外推和可扩展性分析仍薄弱。 |
| Presentation Efficiency（25%） | 12–17 / 25，高 | 两套时间表，高密度数字与多媒体切换。按现有材料的代表情景约 22:40，存在超出 22:00 的风险。 |
| Q&A Competence（15%） | 8–11 / 15，中高 | 旧稿已有 15 条问题，但新页码、答题人、英文短答和现场回翻尚未绑定。 |
| ML Context（10%） | 7–8 / 10，中 | Pong 的直觉链清楚。现代联系需具体到可迁移的评测做法，避免把 DQN 与后来的系统概括为直接承继。 |
| **合计** | **61–77 / 100** | 审阅人对当前方案的风险区间，无官方计分预测含义。现场表现与问答尚无实测。 |

## 2. 双 PDF 合规矩阵

M §2 使用 “can structure your presentation as follows”，五段 5/5/4/4/2 是建议框架。M 将正式演讲与 Q&A 分开，C 明确给出演讲约 ±10% 的扣分边界。安排应以 20:00 为目标，18:00–22:00 为课堂容差，随后单独计 2:00 英文 Q&A。正式通知直接支配课堂时段。

| 项目 | Moodle M | 课堂摘要 C | 当前状态及审查结论 |
| --- | --- | --- | --- |
| 时长与衔接 | p.1 §1、p.2 §3，演讲 20 分钟、Q&A 2 分钟，评分看控时、取舍和逻辑 | p.1 §3，约 18–22 分钟，超界扣分，建议排练 | **待修**。O 13、29–37、74–124 有两套相冲突的模块时钟，缺真实转场和技术余量。 |
| 参与、英语 | p.1 §1，人人参与，未参与无分，演讲及 Q&A 英文 | p.1 §3，三人可各约 6–7 分钟 | **计划符合**。6:30/6:30/7:00 合理；分开记录三人有效口播，三人都备英文答题。姓名可用团队确认的拼写，学号保留。 |
| 格式、全局页码 | p.1 §1，PPT 或 PDF，加页码 | p.1 §3，必须标页码以便交流 | **计划符合，成品待验**。O 16、171 应锁定逐步页与总页码的关系，并实测媒体播放时数字可见。 |
| 媒体与离线 | p.1 §1，提前测试演示、多媒体和教室 HDMI 或 U 盘 | p.1 §3，建议优先录 MP4/GIF、试 HDMI/USB-C、U 盘备份、避免现场下载或调试 | **计划基本符合**。O 16 有本地 PPTX、U 盘和接口测试。补媒体嵌入、实际教室电脑检查、编号静态 PDF 备用；HTML 可留排练。 |
| 易读与受众 | p.1 General Expectations，图示是限时解释方法的重要工具；p.2 §3，关注清晰度和实用性 | p.1 §3、p.2 §4.1、p.3 §§5–6，CS 本科基础，流程、架构、图表、关键句，避免大段文字和完全依赖 AI | **部分符合**。A1→A2 有连续视觉例子，P2/P3/P4/P5 有文字墙与数字墙风险。 |
| Part 1：ML context | p.1 §2，明确具体 ML challenge | p.2 §4.1，补领域和关键概念 | **部分符合**。P1/A1 用同一 Pong 例子连接观察、动作和分数，需在讲机制前先讲“怎样判定学会”的两个项目问题。 |
| Part 1：motivation、paper contribution 与意义 | p.1 §2，具体准确性、成本或鲁棒性动机以及论文贡献 | p.2 §4.1，原研究为何做、贡献对应用意味着什么 | **待修**。具体成本动机已写。跨 49 游戏的同一方法与每个游戏的具体得分须准确表述，点明从像素学习减少手工状态设计。 |
| Part 2：architecture、input/output、flow | p.1 §2，架构或框架图 | p.2 §4.2，输入、输出、整体架构与分阶段流程 | **覆盖**。A2 有 4 帧 → CNN → 6 个 Q 值及学习闭环。加“选择动作时在线网，训练靶值用延迟拷贝”的图例。 |
| Part 2：data、benchmarks、collection/split | p.1 §2，数据使用、采集与切分 | p.2 §4.2，技术细节、数据集和 Benchmark | **部分符合**。P2 在线采集、独立环境、最终 30 局评测方向正确。补随机 no-op 与独立随机状态，A5 补代理按 opening family 切分及封闭评测家族。 |
| Part 2：engineering decisions 与备选 | p.1 §2，解释为何选此架构 | p.2 §4.2，解释组件如何起作用 | **部分符合**。A2 已列局部视觉结构、随机回放与延迟靶值。修正 MLP 论述，并保证一句 CNN 取舍进入真实英文稿。 |
| Part 3：量化、基线、差异与图 | p.1 §2，ML 量化结果、基线对照、图表 | p.2 §4.3，结果对照论文及相关基线，硬件、数据差异与原因，复现无需同分 | **部分符合**。A3 有目标数字和学习曲线，须明确主档与配对档。P2/P3 将硬件和计数差异带回结果。P4 应并列主要对照，现场读结论与区间方向。 |
| Part 3：practical implications | p.1 §2，结果如何改变设计与训练 | p.2 §4.3，解释差异及主要发现 | **部分符合**。P3.1 给出训练前定预算、回放内存和后端验证的工程行动。把“dominates”改为受控对比仅支持该方案下训练时长有影响。 |
| Part 4：scalability | pp.1–2 §2，能否扩至大数据/大模型 | p.2 §4.4，更大数据/模型是可选扩展 | **偏弱**。P3 与 P4 可增加一句容量影响 RSS、环境交互预算和实际帧成本，说明为何一款游戏及 31 宏的数据支撑有限，明确扩规模还需新测试。 |
| Part 4：generalization | p.1 §2，其他数据、域或任务 | p.2 §4.4，其他任务、域、模型可选 | **覆盖但有外推风险**。一款游戏，3 个固定目标，seed-1 开发的基策略，各目标分别适配。不能由此推到未见游戏或统一攻击策略。 |
| Part 4：security | p.2 §2，讨论方法安全含义 | p.2 §4.4，安全风险与攻击鲁棒性是可选方向 | **覆盖但需重写**。A4 用合法实时动作造成输入分布变化的模拟器鲁棒性问题。分别陈述 21:2 案例、独立分叉的机制与快速换向对照。 |
| Part 4：reproducibility | p.2 §2，发布代码能否供别人复现 | p.2 §4.4，代码、README、环境及脚本 | **部分符合**。P3.1 有后端及平台边界，补可执行入口、冻结版本、权重/ROM 获取约束、L4 原始证据缺口。扩展方向可选，M 要求分析四项局限。 |
| Part 5：takeaway、当前实践与后续 | p.2 §2，一句话、现代实践或后续研究 | p.2 §4.5，2–3 个结论、复现经验和研究启发 | **结构符合**。可缩为一句总领及三条证据。后续研究说清要扩大什么、用何种原有对照检验。 |
| 引用、独立理解、AI | p.2 Academic Integrity，少量直引并注明来源，架构解读与分析需原创，禁止使用未经评估的生成内容 | p.3 §6，借用文献内容页内注明并在尾页列 References，用自己的语言，允许经理解与核验的 AI 辅助 | **部分符合**。P5.2 尾页已有方向，需补页内图/数字/录屏出处、双课共用同一证据版本、实际 AI 使用与人工核对。 |
| Q&A 与评分口径 | p.2 §3 给出 25/25/25/15/10，考查准确、限时作答及追问 | p.3 §5 给 Q&A 15、ML Context 10，前三项以 Moodle 为准，重复 3–5 次和统计检验只是例子 | **待排练**。旧问答可复用并绑定新页码。评估不额外要求统一种子数或补显著性检验。 |
| 日期、Tag 与报告提交 | M 为汇报规范 | p.1 §§1–2、p.3 §§6–7。12/6 版本检查；12/12 小测/汇报具体时段由 Moodle 确认；12/15 一组一份报告，按组号命名。录音提及“10月29日”有疑点，报告模板等另查。 | **课务另跟踪**。本地只读查到 `v1.0` 指向 `c531521`，创建于 12/6。L 29–37 对三个成员的批准记录仍列 Pending，实际审批、远端评阅状态和 Moodle 上传未核。报告文件名规则与封面是否展示组号是两件事。 |

## 3. 按严重性列出发现

### CRITICAL

**C1｜交接有两套时钟，制作人员无法据此锁定分镜。** O 76–113 给 P2/A3/P3/A4 以 1:00/2:30/1:30/1:30，再把 A4b 放在 13:00–14:40，同时 A5 在 13:00 开始。若依次播放 A4b，结束将顺延到 21:40，且陈的块为 8:40。O 114–122 的修订说明改成 0:50/2:00/1:30/2:10，其总和是 6:30，但正确 A4 起点为 **10:50**，与括号里的 11:00 冲突。第二节五段总计确为 20:00，分配却无法从明细重建，例如 P1+A1 实为 3:30，P3.1 与 P3.2 合计仅 1:30，A5+P4 就已占 5:00。用第 4 节单一时间表替换第二节、模块标题与全部交接注释，删除独立 A4b 条目。M §3 的严格控时与 C §3 的成员时长均依赖这一步。 [O 29–37](outline.md#二20-分钟五段框架与-3-位讲者时间总表)

**C2｜论文基准和训练时钟有两处技术误报。** O 49 的“首次证明单一端到端 CNN 在 49 款都达到甚至超越人类”会被听成一个权重模型在所有游戏逐个达到人类。改为 “Nature DQN learned policies from pixels and game rewards using the same algorithm and architecture across 49 Atari games, with a separate network trained for each game and overall performance comparable to a professional tester.” O 81 的 “12.5M decisions（50M 帧）”删去。论文报 50M frames，发布的 Torch7 驱动请求 50M interaction-loop iterations，有另外的原始帧计数。项目写 2.5M / 5M decisions，约为 10M / 20M **nominal raw frames**。O 78 用 “up to four emulator frames per decision; one gradient update every four eligible decisions after warm-up”，避免把 `update = agent_step ÷ 4` 当总计恒等式。表格至少用括注区分 paper、released code 与 project。 [Mnih et al. 2015](https://www.nature.com/articles/nature14236) · [R §§2–2.1](../../docs/course-report.md#2-implementation-and-experimental-setup) · [D A2/D5–D9](../../docs/deviations.md) · [计数审计](../../docs/paper-code-audit.md)

**C3｜Clip 04 的 21:2 不能充当发球罚分或快速抖动的证据。** O 102–121 的 “Fooling”“骗晕/发球异常”“causally hijack” 和录像并列，会把异常、输局和机制捆绑。案例 `formal-70304` 的 **23 分全是普通分，serve penalties = 0**。首个左侧普通分在 emulator frame 476，2× 视频约 4.32s，回档后的八个 8-decision 行为窗口中左侧都赢了下一普通分。使用标题 “Can legal opponent moves change a frozen policy’s actions?”。先标 “21–2, ordinary points only”，再切独立的 64 家族干预图。若展示另案发球异常，应标 case ID 与独立事件计数。无法提供该素材时仅解释计分规则。整局胜负以自然完赛及普通比分为准，普通分、单侧发球罚分、超时与歧义事件应分栏。 [R §§5–5.3](../../docs/course-report.md#5-two-player-pong-and-causal-action-interventions) · [21:2 归档](../../docs/evidence/pong-imitation/README.md) · [#56 核验](../../docs/evidence/issue-56/README.md)

**C4｜4,500 局乘式少了两组等成本评测。** O 137 写 `3 × 3 × 3 × 100 = 4,500`，左式为 **2,700**。修为 **27 个训练过程 / 45 个冻结检查点评测 × 100 家族 = 4,500 学习策略局**。三主臂 ordinary / random-assisted / Indago-assisted 各 900 局，另有两个 ordinary matched-cost checkpoint 组各 900 局，合计多出 1,800。参考策略是 unchanged student 和 teacher，`2 × 3 × 100 = 600` 局。**85,125,899 actual emulator frames** 是整个正式研究总账，包含搜索、学习训练、学习策略与参考的整局评测、封闭开局准备。先导、因果试验和旧单人搜索各有独立预算。4,500 局自然完赛，0 超时、0 歧义事件、0 **左侧**发球罚分，右侧罚分单独记录。 [R §§6–6.3](../../docs/course-report.md#6-search-assisted-learning-across-frozen-targets) · [N 第 12 页及 Q&A](../../docs/presentation-notes.md#12-cross-target-complete-match-results) · [正式结果](../../docs/evidence/issue-57/formal/results.md)

### MAJOR

**M1｜A3 应画两个数据来源，严禁从旧线接到新端点。** O 88–90 的基准数值核对通过。归档三种子最终均值为 **8.467、−13.767、−14.867**，各自先平均 30 局，再对三个均值计算 **−6.722 ± 13.165** 的样本 SD。主档混合 RTX 3080 Laptop（seed 1）和 RTX 4070 Ti SUPER（seeds 2/3），离散性包含机器差异。论文 **18.9 ± 1.3** 的 SD 跨评测局。画 9.3 人类与 −20.7 随机两条发布基线，HNS = 100 × (score − random)/(human − random)，得 46.6%，是归一化分数，单位有别于胜率。三条主档均值均高于 random 并低于 human。“同一坐标系横向延伸”容易错接，改用独立分面或在同图明确标两层数据。配对组 RTX 4070 Ti SUPER 相同条件下，seed 1/2/3 的 2.5M→5M 为 **−14.867→17.933 / −13.767→18.100 / −14.867→10.033**。配对中点总体 **−14.500 ± 0.635**，终点 **15.356 ± 4.610**，差 **+29.856 ± 4.317**，均为跨三轨迹的样本 SD。三条有实际意义的上升、终点点估计均过 9.3、总体均值低于论文 18.9。删“显著跃升”和“训练时长主导”，明确 3 条轨迹、固定 buffer 与 schedule，尚未分离容量、探索日程对原论文差距的贡献。“Beat a human player?” 改成 “Does it exceed the published human score?”。 [R Tables 3–5](../../docs/course-report.md#3-primary-reproduction-results) · [主档 CSV](../../docs/evidence/issue-28/learning_curve_per_seed.csv) · [配对 CSV](../../docs/evidence/issue-41/training_budget_comparison.csv)

**M2｜Q probe 和数值后端结论需各加限定条件。** O 97–99 的数字正确。Q 图写明 **一份冻结 4070 seed-1 checkpoint**、同状态比较 UP/DOWN、之后固定 greedy continuation。64 家族产生 256 个唯一分叉，30 对来自 28 家族且下一分结果相反，其余 226 同结果。**9/30 = 30%** 来源于这 30 个条件样本，**14.3%–46.7%** 是事后 family-cluster bootstrap 95% 区间，备问可列描述性 Wilson 区间 16.7%–47.9%。它检验局部动作排名，目标量为下一普通分，DQN 训练目标仍为长期折扣回报；“calibration”宜改 “local ranking agreement”。TF32 图写 **4 个已归档完整对局、同一批权重、同一 CUDA 环境切换 matmul 与 cuDNN TF32 开关，按比分/帧数/事件判匹配**。CPU 4/4、默认 CUDA 1/4、关闭 TF32 的 CUDA 4/4，支持固定权重推理的后端敏感性；历史训练差异还横跨 OS、Python 等条件。四份哈希匹配权重为三份 5M 目标加学生 29102，与四场回放是两种计数。 [R §§3.3–4](../../docs/course-report.md#33-next-point-q-value-diagnostic) · [N 第 7–8 页](../../docs/presentation-notes.md#7-q-ranking-a-local-decision-diagnostic) · [L 14–17](../../docs/course-delivery.md#course-delivery-and-release-review)

**M3｜A4 三层证据的统计量与因果范围应固定在分镜里。** O 105–107 的 `24→64→64→6`、冻结目标 ε=0.05 与规则教师示范已核实。**88/100 vs 86/100** 是 #56 中同一 seed-1 目标、同 100 个新开局家族上学生与教师各自的胜局数，200 局自然完赛。**−0.0223 [−0.0560, 0.0120]** 指“学生减教师”的**右侧普通分占比**，按家族配对 bootstrap，单位是比例，别放在胜率差下。A4 的独立机制试验按完整模拟器状态、四帧栈、双方 RNG 和计数分叉，只替换左侧 8 次决策，此后回到同一学生。**61–64/64** 按干预类型统计在**可观测球路出现差异前**已经观察到右侧动作差异。单球净反转用 constant UP 对普通学生的 **14 负→胜、5 胜→负、45 不变**，单位是下一普通分。交替与分块的两个匹配窗口对照有 5/12 与 7/3 的正/负反转，两区间跨零，九个机制对比为探索性，动作次数和窗口匹配但边界处实际位置可能不同。用此归因解释对手像素及动作变化通过观测影响固定策略，权重始终冻结，结论限定给定分叉与实验对手。 [#56 统计与设计](../../docs/evidence/issue-56/README.md) · [R Table 7](../../docs/course-report.md#52-same-state-interventions)

**M4｜A5 缺少代理训练/验证划分，且旧单人研究把候选当成了实测。** O 127 的 “100 开发 + 200 留出开局全为正分 +2..+21”应改为 **原 laptop 2.5M seed-1、ε=0，100 个开发开局均正分，范围 +2 至 +21；200 是候选池，在看到结果前分别选出并实测 random 64 和 surrogate-ranked 64，两组均 0 负分**。单类开发数据无法验证失败排序或跨种子迁移，归档实际拟合过代理，删“无法训练二分类代理”的绝对说法。双人 A5 的 7 维实时像素几何、31 宏、`7→64→64→32`（基策略 + 31 宏）、250k **适配决策**和正式局零回档/零未来信息均可保留。补上下文特征与候选宏共同入代理排序、按 opening family 划分 cold-start 拟合/验证、真机同状态确认和普通在线适配的分工。代理比较对象为固定学生，真实回档仅用于收集配对证据，部署用当前观测。原 Indago 以环境配置预测失败，Pong 改用合法对手宏和配对改善，Parking 原方法复现由周一项目另行记录。删去未经场景定义的“一毫秒猜分快”，动画用“先廉价排序，再在模拟器验证”。 [R §§6、6.4](../../docs/course-report.md#6-search-assisted-learning-across-frozen-targets) · [#25 原始记录](../../docs/evidence/issue-25/README.md) · [Biagiola & Tonella](https://arxiv.org/abs/2305.12751) · [Mondayindago #17](https://github.com/benyinshisan/Mondayindago/issues/17)

**M5｜P4 的胜过目标、超过基策略和节省预算是三个问题。** O 139–142 中 **90.7 [85.3,95.3]、88.7 [83.0,93.7]、97.7 [94.0,100.0]%** 正确，是 Indago 臂对三个冻结目标。九个主臂单元的 95% 区间下界均高于 50%，按 3 个方法种子与共用家族交叉重抽样。主图同时显示 ordinary 与 random-assisted，88% 横线标为**未改学生对每个目标均 88/100**。等成本控制按辅助训练加该方法完整 standalone 搜索的实际帧数延长普通训练，包含冷启动、前缀回放、配对确认，误差最多 3 帧，另列墙钟拟合/查询时间；图表叫 “Equal emulator-frame cost”。Indago 三差值 **+1.3 [−6.7,9.3] / +1.0 [−7.7,9.7] / +1.7 [−3.0,7.7] pp** 第三列亦跨零。Random-assisted Target 2 **+9.7 [3.0,16.7] pp** 属目标特定、未经多重比较校正的探索结果。**574/576** 是相同选择次数，**1–5 对 25–28** 是每运行所选不同宏数。Sampling 的确评遍 31 宏，HC 可增加的代理最优空间有限，称“集中现象与可能解释”，保留更大空间和多样性/不确定性搜索为待检验方向。三目标均为 Pong 固定权重，各目标可以重新适配；统计单元与任务规模决定外推范围。 [R Tables 8–10](../../docs/course-report.md#61-complete-match-outcomes) · [正式结果](../../docs/evidence/issue-57/formal/results.md)

**M6｜现有 A1/A2 脚本出现可避免的定义歧义。** O 60 的四柱数值正确，横轴标 **delay 0, 1, 50, 200 decisions**，`0.99^50≈0.61`、`0.99^200≈0.13`。A1 Slide 5 的 “State … the current screen” 改为 “the agent observes a processed screen”，A2 再说堆叠四个处理后的灰度观测能给网络运动线索。`7×7` 是示意裁块，`84×84` 是预处理尺寸，三种移动方向只是课堂示意，项目动作头有六项。减分来自对手得普通分，单次挥空未必等于 −1。A2 的 Q 值讲成 “expected discounted future return given this action”，并用 greedy 场景解释最高 Q，训练/评测含 ε 探索。普通 MLP 缺少 CNN 的局部连接与权重共享，CNN 卷积提供平移等变的归纳偏置。把 “converges smoothly” 改成 “makes the target more stable between copies”。随机抽样降低时间相关性，避免宣称独立同分布或顺序学习必败。训练 reward clip 到 [−1,+1]，包含 0。DQN 的 3 层卷积、512 FC、6 输出、1,687,206 参数、200k `uint8` replay、batch 32、10k **gradient updates** target sync、8 模块均匹配仓库。 [Clip 01 讲稿](script_s01_rl.md) · [Clip 02 讲稿](script_s02_dqn.md) · [R §2](../../docs/course-report.md#2-implementation-and-experimental-setup)

**M7｜P3.1 应把工程数字、可扩展性与证据层级讲清。** O 96 的 ~22 GB 降到 ~5.6 GB 是 200k 个 `4×84×84` observation stacks 从 float32 到 uint8 的**数组量级**，GB 按十进制，主要在主机 RAM，不能当整机峰值或显存。**2.32/3.64/6.35 GiB** 是 50k/100k/200k 归档容量下实测平均峰值 RSS。容量固定预算对比得分非单调，200k seed 1 同时跨硬件，不能把分差归给容量。核对 P2 的 project ε 从 1.0 在线性衰减 250k 决策至 0.1，12.5k 决策 warm-up 期间已衰减到约 0.955，发布代码以不同计数及 warm-up 起点运行。加评测每 1M nominal training frames、随机 no-op、最多 18,000 real frames、最终检查点与独立环境 RNG。实际展示只读关键三行。可扩展性一句建议 “Replay grows with stored observations, and our simulator search adds real interaction cost; one game and 31 macros leave large-scale behavior open.” 复现说明给代码/README、冻结 tag 或 run SHA、命令及环境索引和哈希。Windows 可复现核心路径，当前真实双人依赖 Linux/WSL，权重、快照、ROM 在 Git 外。L4 写“操作员导出的续训与对照摘要，8 个保存文件哈希已独立核验。原 VM stdout、resume 记录和逐次对照文件随实例删除，无法从留档重算等价标记。另有独立本地精确续训测试”。 [R Tables 1–2、§§3.2、4、8](../../docs/course-report.md) · [D §§A–D](../../docs/deviations.md) · [N Q&A](../../docs/presentation-notes.md#discussion-questions-and-concise-answers)

**M8｜参考文献和贡献需要有可读的署名链。** O 151–159 的两篇论文基本引用和三名成员学号正确。用正式标题 `Testing of Deep Reinforcement Learning Agents with Surrogate Models`，将 Indago 作为方法名列在图例，列 Nature Extended Data Table 2、Torch7 版本、CleanRL/SB3 归属、环境/库及许可证来源，在 A3/A4/A5/P4 页脚按证据编号就地引用。P5.2 加一句 “Saturday’s DQN project and Monday’s Indago project share the same versioned Pong evidence; the experiments are counted once.” AI 披露按 R 264，列实现、测试、数据分析、草稿与汇报准备，标团队如何复核关键数字、解释和署名。P1.1 按 L 35 的 12/6 约定省略展示组号；report 上传文件名按 C §6 使用组号。P5.2 按 R Table 11 细化，黄俊皓负责 ReplayBuffer/Trainer 和独立 Windows 验收；沈坤龙负责环境、Trainer 整合修复、checkpoint/resume、预算扩展与历史挑战者；陈博文负责 QNetwork、Agent/Runner、独立评测、原 laptop/5880 与数值诊断、当前因果/搜索研究和交付。把独立验收和发布批准分别据 #13/#39 与 #30，现场避免宣称批准已查实。 [R §8](../../docs/course-report.md#8-reproduction-artifacts-responsibilities-and-contributions) · [L 22–38](../../docs/course-delivery.md#release-decision) · [第三方声明](../../THIRD_PARTY_NOTICES.md) · [Mondayindago #17](https://github.com/benyinshisan/Mondayindago/issues/17)

**M9｜现有旧讲稿不能直接带进新 deck 的 Q&A。** O 37 声称五项评分全覆盖，但没有为 15% 的现场问答分配答题人和页码。N 147–177 已有 **15 个**技术问题。把 RQ/统计、因果、方法与公平成本映射到新页码，主答每题约 20–30 秒，补充只在追问时接话。做一次盲练，总时长单独 2:00；确认停留在结尾时如何直接跳到证据图和返回。正式媒体文件在教室电脑测试 autoplay、翻页笔、循环退出、音频、投影清晰度及离线可用性。补一份同页码的静态 PDF 或静态 PPTX。 [N 问答与排练](../../docs/presentation-notes.md#discussion-questions-and-concise-answers) · [O 13–19、171](outline.md)

### MINOR

**m1｜现代 ML 联系收成一个可解释的实践类比。** O 50、149 的 AlphaGo、机器人、LLM/RLHF 和“同构”把可行性动机挤散。可在 P1 问 “Can a learner turn pixels into good actions when interaction is expensive?”，在 P5 用一句话说明：高名义基准分之外，还要用合法分布变化和等预算基线审计策略。把 “equal-cost adversarial audits” 改成易懂的 “budget-matched robustness tests”，例子限制在模拟器及方法层面的启示。O 18 的大一受众定位保留。 [M §3 的 ML Context 与 P5 要求](<C:/Users/shenk/Downloads/2609_MIAE01_Presentation_Instruction (1).pdf>) · [R §7](../../docs/course-report.md#7-interpretation-and-research-value)

**m2｜色彩、数字与中英文显示逐页验收。** O 16 的深色母版要在投影上验证，保留字号与对比度。种子同时用线型和标签，普通分/发球处罚用独立图例，差值图把 **pp**、0 参考线与 95% 区间写进图内。把“惊人现象”“显著跃升”“稳稳击败”等强调词改成可核对的标题句。A3/P4 读关键数字与方向，完整小数与区间放图或备注。组员名字可保留原名并按团队确认方式显示英文拼写，画面说明与口播统一英文。 [O 16、89–90、106、139](outline.md) · [N 排练清单](../../docs/presentation-notes.md#rehearsal-and-classroom-record-47)

## 4. 具体控时和幻灯片预算

### 现有内容的压力测试

从两份脚本的英文引语按空格分词，A1 **304 词**、A2 **429 词**，高于各自自报的约 280 与 310 词。逐段自报合计 A1 119 秒、A2 136 秒，单讲稿分别约 **153 与 189 wpm**，数字和符号读法还会占额外时间。即使按自报上界 145 wpm，A1 需约 **126 秒**，A2 需约 **178 秒**，A1 已超 2:00，A2 的 3:00 仅余约 2 秒给新增 CNN 取舍、动画停顿和交接。两份常规导出的媒体元数据分别约 **35.0 秒/8 页**与 **25.9 秒/7 页**（单次播放和，不含循环续播）。可以边播边讲，不能把整段媒体与发言时长机械相加，也需要为关键图显现、问答式停顿、切页或循环退出留实测余量。A1 的 Slide 7 文本 74 词/25 秒，A2 的 Slides 4–7 共 330 词/100 秒，局部明显过满。 [Clip 01 讲稿](script_s01_rl.md) · [Clip 02 讲稿](script_s02_dqn.md) · [Clip 01 PPTX](../renders/slides/s01_rl_basics_1080p60.pptx) · [Clip 02 PPTX](../renders/slides/s02_dqn_mechanism_1080p60.pptx)

以下桌面模拟选用 130–140 wpm 的解释性英文，并按密集图表预留少量观看和切换时间。A1/A2 基于脚本长度，A3–A5 与 P 页按大纲信息量估算。两次交接已分别计入 A2/A4，A4 假定只播短片。若播放全部 3,034 帧 / 60 fps 约 50.6 秒，A4 还会挤占干预图说明。

| 模块 | 原详细标题 | 后置修订方案 | 现内容预计 | 代表情景累计 | 主要瓶颈 |
| --- | ---: | ---: | ---: | ---: | --- |
| P1 封面 + 定位 | 1:30 | 1:30 | 1:10–1:35 | 1:20 | 两个研究问题与成本动机优先，现代应用只点一项。 |
| A1 RL | 2:00 | 2:00 | 2:25–2:45 | 3:55 | 折扣页和循环停留耗时。 |
| A2 DQN | 3:00 | 3:00 | 3:25–3:50 | 7:30 | 四项机制、架构技术参数、与 P2 的交棒。黄合计估 7:00–8:10。 |
| P2 协议 | 1:00 | 0:50 | 1:05–1:25 | 8:45 | 50 秒内容易读完整对照表，现场只讲差异最大三项。 |
| A3 归档 → 配对 | 2:30 | 2:00 | 2:20–2:50 | 11:15 | HNS 教学、三条种子线、SD 解释和配对转场。 |
| P3 工程 + Q/泛化 | 1:30 | 1:30 | 1:55–2:25 | 13:25 | 两页承载内存、TF32、L4、平台、Q 与泛化。 |
| A4 案例 + 因果 | 1:30 + 重叠的 1:40 | 2:10 | 2:25–3:05 | 16:05 | 双人协议、录像、同状态动画、反转、对照不确定性。沈合计估 7:45–9:45。 |
| A5 代理 + 策略 | 2:30 | 2:30 | 2:10–2:45 | 18:25 | 旧单人阴性、代理、按家族切分与部署相互争时。 |
| P4 两张结果图 | 2:30 | 2:30 | 2:20–2:55 | 20:50 | 区间与分母不能逐格念，主要对照和等成本解释都要留时间。 |
| P5 总结 + 引用 | 2:00 | 2:00 | 1:35–2:10 | **22:40** | 团队归属、AI 及跨课来源合并成短句。陈合计估 6:05–7:50。 |

合计情景范围 **20:50–25:45**，不含 Q&A。视速度与顺序，可能落在课堂容差内，代表情景已超上限，且讲者 2 内容负担最高。解决方法是限定口播和图的任务，保留完整数据作页注或备问材料。

### 建议作为唯一制作基线的逐页计划

以 **19:45 讲完**为目标，留 15 秒给迟缓切页或交接，Q&A 另计 2:00。从第一句话首计到最后一句结束。黄 6:30，沈 6:30，陈 6:45。大纲五段用 **Part 1 0:00–3:30，Part 2 3:30–7:20，Part 3 7:20–10:05，Part 4 10:05–17:45，Part 5 17:45–19:45**。Part 4 明示包含两项课堂允许的扩展及其结果，五段站位与建议分钟数的差异公开列出。若老师现场重申偏好原始 5/5/4/4/2，应减少扩展内容并按其通知重排。

| 时间 | 全局页 | 讲者 / 内容 | 现场预算与省略项 |
| --- | --- | --- | --- |
| 0:00–0:30 | 1 | 黄，标题和两条实验线 | 约 35 词。 |
| 0:30–1:30 | 2 | 黄，论文贡献、Pong 动机及研究问题 | 约 100 词，问题只留两条。 |
| 1:30–3:30 | 3–10 | 黄，A1 | 8 页约 **220 词**。本地页 1–2/3/4/5/6/7/8 分配 **18/9/11/17/17/28/20 秒**。在球场循环开始即说，折扣页只念 1.00 与 0.13，其他数字标轴。 |
| 3:30–6:30 | 11–17 | 黄，A2 | 7 页约 **325–335 词**。本地页 1–2/3/4/5/6/7 分配 **20/20/40/32/36/32 秒**，最后一组含 8–10 秒交棒。只口述输入、卷积结构的理由、两个稳定性设计和输出。参数总数、卷积 stride 留图。 |
| 6:30–7:20 | 18 | 沈，P2 评测协议 | 约 85 词。两个预算、最终 30 局、偏差表中最影响解读的帧钟与硬件。 |
| 7:20–9:20 | 19–22 | 沈，A3 两档实验 | 约 200–215 词。四步 **20/35/35/30 秒**，依次是基准/HNS、归档、配对连线、结论。每张图只讲一个数字或方向，图注明示各 SD 的统计单位。 |
| 9:20–10:05 | 23 | 沈，P3.1 工程实践与复现 | 约 75 词。口述预算与固定推理三栏，数组/RSS、L4 原始日志界线和平台信息用脚注或备注。 |
| 10:05–10:50 | 24 | 沈，P3.2 局部诊断及适用范围 | 约 70 词。用下一普通分图说 9/30 和固定 checkpoint，区间、Wilson 及技术释义备问。 |
| 10:50–13:00 | 25–29 | 沈，A4 | 5 步 **18/22/32/30/28 秒**，依次环境、短片/案例、同态分叉、反转、换向对照及交棒。约 205–220 词，短片只取 7–10 秒并计入第二步，最后一页留约 8 秒交接。100 家族胜局与占比差移入备问。 |
| 13:00–15:15 | 30–34 | 陈，A5 | 约 220–230 词。5 步 **18/24/30/36/27 秒**，依次问题及单人零失败一句、代理直觉、7 特征与家族划分、配对确认、在线选择与真实对局。取消虚拟毫秒指标。 |
| 15:15–16:30 | 35 | 陈，P4.1 胜率 | 约 125 词。口述分母、3 个固定目标、88% 基线和结果概况，三主臂图展示比较。 |
| 16:30–17:45 | 36 | 陈，P4.2 帧成本 | 约 125 词。读一组差值和“全部跨零”，最后讲 574/576 与可扩展性。完整区间与随机 Target 2 细节备问。 |
| 17:45–18:55 | 37 | 陈，P5.1 takeaway 和下一步 | 约 110 词。三条结论串成同一段，最后给待验证的扩大宏空间设想。 |
| 18:55–19:45 | 38 | 陈，P5.2 References 与分工 | 约 75–85 词。画面给完整署名与来源，口播概述人工核验、共享研究、最后一句。 |
| 19:45–20:00 | 38 | 机动 | 剩余时间可用于交接延迟。讲完后由主持人启动 2:00 英文问答。 |

**页数与物理点击。** 检查了大纲链接的现有 PPTX，A1 为 8 个物理页，A2 为 7 个物理页，逐页含嵌入 MP4。另有 A1 `_gamma.pptx` 为 7 页，合并时要锁定使用脚本对应的 8 页文件。按原计划新片 4–5、约 5、约 5 步，加 9 静态页约 **38–39 个物理页**。上表锁定 **38 页**，从第一页进入后共 **37 次前进**，其中 24 次在 Clip 内前进、9 次跨模块、4 次在纯 PPTX 模块内切页。逐页自动启动且每次按键只前进一页是前提，手动播放触发、Loop 停止或额外动画触发可能增加点击。旧版 16 页是 N 的另一套演讲文件，可做备用内容来源。新文件在每个物理页显示编号并保留相同编号的静态离线备份。测试视频画面及首尾停格是否盖住页码，回翻时是否重新播放延误答题。 [N 5–15、179–189](../../docs/presentation-notes.md) · [O 23–37、165–171](outline.md)

**课堂视觉的验收标准。** 保留 A1 先看动作反馈再命名折扣、A2 用单帧歧义导出四帧、A3 用人类/随机线先定读图口径、A4 先同状态再讲因果、A5 先代理排序再命名正式术语。课件右上或副标题持续标当前指标 “single-player score / next ordinary point / two-player match win”。P2 一页只放协议与关键偏差，P3 两页各一个主图，P4 主图突出 88% 横线和差值 0 线，P5 参考与署名短读。可把补充材料留在离线报告和演讲者备注。要最快速定位，问答标记见第 5 节。

## 5. 制作前按优先级修改大纲

1. **先锁时间和页码。** 以第 4 节唯一表覆盖 O 第二节及所有模块时标，删 A4b 独立标题，P2→A3→P3→A4 的 6:30 归沈完整负责。写入 9 静态页、29 动画页及 37 次前进的前提。预留 15 秒演讲机动及独立 2 分钟 Q&A。
2. **先冻结数据和证据边界，再制作 Clip 03。** 改 P1.2 的 49 游戏表述，改 P2 的 paper/released/project clock。A3 脚本标出 `issue-28` 主档和 `issue-41` 配对档，CSV 横轴统一用项目 decisions 或 nominal frames，并同时标基准来自论文。文案写 “All three matched trajectories improved and their final means exceeded the published Pong human reference.” 将训练时长“主导”改成 “Longer training helped under our fixed schedule.” P3 图脚注明跨种子 SD、跨评测局 SD 及硬件差异。
3. **重排 Clip 04 五个镜头。** 25 页定义合法对手和计分，26 页放带 “23 ordinary points, 0 serve penalties” 的短片及 8 分支同结果说明，27 页从完整状态加随机流分叉并标 **61–64/64**，28 页画 **14/5/45**，29 页展示 alternating vs blocked 不确定性。讲者以 “Why can legal moves matter, and can we discover useful ones under a fixed budget?” 交棒。
4. **再锁 Clip 05 与 P4。** O A5 替换旧单人样本数说法，开头一句本项目是 Pong adaptation，图中分清代理拟合、真实配对确认、线上学习与正式实时评估；补 family split。P4 重写 2,700+1,800 和 600 的关系。同一页显示普通学习、随机辅助、Indago 辅助及未改学生参考；下一页显示三组 Indago 相对等帧普通对照的差值，并注明跨零与宏重合，保持这两页对比任务独立。
5. **压缩 A1/A2 和静态页口播，补 P5 归属。** 依 M6 纠正概念，以现有可用画面配 220/330 词，其他技术细节做图注。执行 M7–M8 的 L4、版本、许可、跨课引用与人工核查补注。P5 可用 “Benchmark scores are only one check: reliable policy evaluation also matches budgets, verifies numerical settings, and tests robustness under controlled changes.” 随后口头提炼训练时间、局部因果与等成本三条发现。
6. **用新稿做一次三人英文盲练和离线验收。** 建议排练时记录段末实测秒数和额外触发数。快速问答索引设 **18–24 页**对应比较口径、SD、TF32/Q，**25–29 页**对应 21:2、普通分与干预，**30–36 页**对应旧单人试验、代理/部署、分母与等帧成本，**38 页**对应复现入口和署名。黄主答网络/概念，沈主答配对预算、后端和干预，陈主答方法、成本与证据来源。保留带页码的离线备份，使用放映电脑验证 U 盘、接口、影片、循环、跳页和字体。把实测成绩与版本确认写进既有 #47 记录。
