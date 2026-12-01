# 双人 Pong 像素挑战者实验

2026-12-01，左侧像素挑战者在 100 个未见正常开局上以三个训练种子共赢 258/300 局，胜率 86.0%。将训练种子和开局家族分别重抽样的 95% 区间为 77.7%–93.0%。300 局自然完赛，左侧发球罚分为零。后续学生条件化搜索在共同 19,172 帧窗口找到 37 个代理排序失效和 24 个均匀失效。两项结果分别衡量整局挑战者胜率和搜索发现效率。 [正式验收](formal/formal-gate.json) · [搜索结果](search/search.json) · [21 比 2 完整回放](demo/pong-challenger-win-21-2.mp4)

## 实验设计

右方 `first_0` 是 seed 1、500 万决策的冻结 DQN，`ε = 0.05`，左方 `second_0` 是挑战者。目标权重 SHA-256 为 `924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2`。Pong ROM SHA-256 为 `41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3`。每个留出开局记录两侧动作前缀和真实起始四帧栈哈希。每个开局为目标派生固定的探索随机数流。整局上限 18,000 帧，统计自然完赛时左侧比分更高的对局，平局和超时进分母。 [基础场景协议](../../pong-challenger-protocol.md) · [正式协议](formal/formal-protocol.json)

采集时，`pong_arena.ball_tracker` 用实时 RGB 图定位球和左拍，依垂直差选择上下或保持，无球时发 `FIRE`。在每次双方动作执行前，同步保存四帧灰度栈、教师动作、发球阶段和开局身份。四帧栈按最多四个模拟器帧执行一次动作，取最后两帧逐像素最大值，缩放为 `84×84` 后转灰度。RAM 阶段参与训练批次采样与分析。比赛中的学生从灰度图计算球和左拍的六项逐帧几何特征，经 `24 → 64 → 64 → 6` 分类器选择分数最高的动作。灰度裁剪、亮度基线和几何特征依赖本实验场地显示规则。 [环境及教师](../../../miae01_dqn/pong_arena.py) · [采集器](../../../tools/pong_imitation_data.py) · [特征和模型](../../../tools/pong_imitation_geometry.py)

原始 40 个家族各采 500 条教师决策。扩充的 30 个开发家族各采至 2,000 条或自然完赛，得到另外 59,484 条。正式训练用合计 79,484 条、71,455 个独特画面栈。三个种子均用同一批示范从头训练 12 轮，Adam 学习率 `0.001`，每批 128 条，其中 64 条左方待发、64 条其他状态，每个种子共 7,452 次更新。先排除来自训练栈的精确重复，再在独立 8 个验证家族内去重，留下 2,886 条用于验证。训练目标是教师动作交叉熵。 [采集开局与预算](development/collection-summaries.json) · [训练清单](development/expanded-data.json) · [训练器](../../../tools/pong_imitation_train.py)

## 开发、盲测与正式结果

初始池化探针未过发球可观测性门，待发召回 6.7%。保留原诊断后，采用尚未额外池化的灰度像素检查，待发召回 100%，回合召回 95.3%。最初的 Nature DQN 分类器在开发局 0/20 胜、3 局超时。行投影分类器完成全部 20 局，仍为 0 胜。像素几何分类器在相同开发局赢了 16/20。第一个像素几何学生在盲测中 14 胜，教师 19 胜，按至少 75% 教师胜数的门槛需要 15 胜。后继模型扩充教师轨迹，在共同验证栈上将动作准确率从 96.57% 提升到 98.09%。后继盲测是另一组 20 局，学生 17 胜、0 超时，教师 16 胜，门槛为 12 胜且至多一次超时。最终权重来自纯行为克隆。 [原探针](development/phase-probe.json) · [灰度复核](development/native-pixel-data-gate.json) · [配对验证](development/expanded-validation-paired.json) · [第一次盲测](development/pilot-gate.json) · [后继盲测](formal/pilot-gate.json)

| 训练种子 | 胜场 | 场均分差 | 超时 |
| --- | ---: | ---: | ---: |
| 29102 | 90/100 | +7.83 | 0 |
| 29103 | 89/100 | +7.73 | 0 |
| 29104 | 79/100 | +5.54 | 0 |

事先设定的正式门槛是胜率至少 70%、95% 区间下界高于 50%。每份权重在正式开局运行前完成哈希冻结。以独立 `evaluate_cases` 路径对每个种子的第 1、50、100 局做重放，九局在比分、帧数、结束状态、普通得分与发球罚分上一致。视频来自种子 29102 的 `formal-70304`，双方全部 23 分来自普通得分。 [冻结权重索引](formal/formal-freeze.json) · [种子 29102](formal/formal-seed-29102.json) · [种子 29103](formal/formal-seed-29103.json) · [种子 29104](formal/formal-seed-29104.json) · [九局复放](formal/formal-replay-check.json) · [视频元数据](demo/replay.json)

## 学生条件化搜索与后续混训设计

固定通过验收的 `29102` 学生作左方续局对手。64 个独立开发家族产生 64 条有效首分标签，其中 35 次目标丢掉首个普通分。另有 64 个家族提供 256 个合法、独特的未标注候选。均匀和代理排序从同一池各确认 64 次。共同帧窗口从确认开始计入前缀，尾部只纳入能完整落在预算内的试验。开发标签与候选生成是两臂共享的前置成本。 [搜索计划](search/plan.json) · [开发标签](search/development-collection.json) · [候选开局](search/candidate-collection.json)

| 比较预算 | 均匀确认 | 代理排序确认 |
| --- | ---: | ---: |
| 各确认 64 次 | 25 个独特失效，19,792 帧 | 37 个独特失效，19,172 帧 |
| 共同 19,172 帧窗口 | 24 个独特失效，61 次确认 | 37 个独特失效，64 次确认 |
| 固定 4,096 帧窗口 | 5 个独特失效，13 次确认 | 10 个独特失效，14 次确认 |

两个全量池共享 9 个起始栈，等量池各保留 25 个。代理的独立校准只有 16 条，阈值 0.5 的准确率为 50%，Brier 分数为 0.406，因此按单批成本和发现数报告。实现是本地 Indago 启发的排序。后续三臂将比较均匀正常开局、均匀搜索的已确认失败、代理排序的已确认失败，在独立 `71400–71499` 上进行同种子配对评测。三臂实验与原版 Indago 的 Pong 适配仍待完成。数据准备分支 `local/miae-imitation-pool-training` 的 `1199694` 已通过 11 项单独测试，接入前需对齐该工具的均匀组空前缀检查和正常开局生成器使用的合法中性前缀。 [失败池](search/failure-pools.json) · [搜索程序](../../../tools/run_pong_policy_conditioned_search.py) · [三臂协议](../../../configs/pong-imitation-pool-study.json)

## 复现与归档范围

归档直接保留运行时的开局、盲测与正式逐局 JSON、模型训练指标、两臂逐次确认、失败池和视频原文件。`collection-summaries.json` 去除大体积逐步行，并保留原始元数据及 NPZ 的 SHA-256。`search/history.json.gz` 解压后为搜索原用的排除清单。模型文件、CUDA 检查点、ROM、逐帧训练 NPZ 与完整逐步元数据保存在外部实验目录。归档 JSON 中的绝对路径用于标识当时的原始产物，复现程序通过参数读取本地输入。正式评测运行提交是 `5a1e044`，实际搜索运行提交是 `11d8fe0`。 [校验清单](SHA256SUMS) · [依赖清单](../../../requirements-pong-challenger.txt)

从 Git 仓库根目录调用。`PYTHONPATH` 如有隔离的 Pong 依赖，应同时包含该依赖目录。实机复放需要匹配的 ALE、PettingZoo 环境和冻结权重。以下命令先复算归档统计，随后示例重放九局、录制展示局。

```bash
export PYTHONPATH=.
evidence=docs/evidence/pong-imitation
python tools/verify_pong_imitation_evidence.py --root "$evidence"
python tools/replay_pong_imitation_formal.py --root "$evidence/formal" \
  --target "$target" --student-dir "$weights" --out "$out/formal-replay-check.json"
python tools/record_pong_imitation_win.py --evidence "$evidence/formal" \
  --target "$target" --student "$weights/agent-29102.pt" \
  --ffmpeg "$(command -v ffmpeg)" --font-regular "$regular_font" \
  --font-bold "$bold_font" --out "$out/pong-challenger-win-21-2.mp4"
```

`$weights` 提供 `agent-29102.pt`、`agent-29103.pt`、`agent-29104.pt`，脚本按正式冻结记录验哈希。录像另需支持中文字形的字体、Pillow 和支持 `libx264` 的 FFmpeg。游戏结束时模拟器的屏幕数字可能落后一帧，视频用重放核验后的计分板数据制作片尾。

从头复训时，可用采集器、下表对应的开局和参数重建五份正式训练或验证输入。每个 `$out/*.npz` 旁需要采集器原生的同名 JSON。命令中的 `$target` 是冻结右方权重。

| 输出文件 | `--openings` 相对 `development/` | `--decisions` | `--seed` | `--audit-steps` |
| --- | --- | ---: | ---: | ---: |
| `train.npz` | `openings/train-openings.json` | 20000 | 29102 | 500 |
| `long-demo-1.npz` | `long-demo-openings-1.json` | 20000 | 29106 | 2000 |
| `long-demo-2.npz` | `long-demo-openings-2.json` | 20000 | 29106 | 2000 |
| `long-demo-3.npz` | `long-demo-openings-3.json` | 20000 | 29106 | 2000 |
| `native-validation-raw.npz` | `native-validation-openings.json` | 4000 | 29102 | 500 |

```bash
python tools/pong_imitation_data.py --target "$target" \
  --openings "$evidence/development/openings/train-openings.json" \
  --out "$out/train.npz" --decisions 20000 --seed 29102 --audit-steps 500
python tools/assemble_pong_imitation_data.py --train "$out/train.npz" \
  --train "$out/long-demo-1.npz" --train "$out/long-demo-2.npz" \
  --train "$out/long-demo-3.npz" --validation "$out/native-validation-raw.npz" \
  --out "$out"
for seed in 29102 29103 29104; do
  python tools/pong_imitation_train.py --architecture pixel-geometry \
    --train "$out/expanded-train.npz" --validation "$out/expanded-validation.npz" \
    --seed "$seed" --epochs 12 --batch-size 128 --device cuda --out "$out/seed-$seed"
done
```

复训模型以本次导出的实际哈希重新冻结。同样的种子、数据和预算支持实验复现，归档中的权重哈希标识当时具体的模型文件。现有 `pong_imitation_eval.py` 用 `evaluate --allow-sealed --policy agent --agent-architecture pixel-geometry` 接受该模型与正式开局。对原搜索做重算时，用 `run_pong_policy_conditioned_search.py`、原 `formal-gate.json` 和像素学生，在新输出目录把压缩的 `history.json.gz` 解压为 `history.json`，并带上 `--opponent student --execute`。 [评测程序](../../../tools/pong_imitation_eval.py) · [统计验证脚本](../../../tools/verify_pong_imitation_evidence.py)
