# Pong 200k 结果汇总

生成时间（UTC）：`2026-12-05T00:37:03.946224+00:00`
扫描目录：`runs`
参考容量：`200000`｜请求种子：`[1, 2, 3]`｜实际种子：`[1, 2, 3]`

## 需要处理

- 容量消融: 未找到 200000 以外的完整运行（依赖 Issue #27）

## Paper vs Ours

| 项目 | 最终 30 局原始分 | 种子数 | 说明 |
|---|---:|---:|---|
| 论文 DQN | 18.9 ± 1.3 | — | Extended Data Table 2 |
| **本复现** | **-6.722 ± 13.165** | 3 | 种子均值的均值 ± 样本标准差（ddof=1） |
| 专业人类 | 9.3 | — | 论文基线 |
| 随机策略 | -20.7 | — | 论文基线 |

人类归一化分数：**46.6%**（论文 DQN：132.0%）；预注册判定：**not supported: above random but not positive**。

## 逐种子最终结果

| Seed | 运行目录 | 最终帧 | 局数 | 最终均值 | 总体标准差 | 归一化 | 耗时 (s) | 峰值 RSS (GiB) | 检查点 SHA-256 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `runs/seed1_cap200k_complete` | 10000000 | 30 | 8.467 | 7.894 | 97.2% | 11690.3 | 6.28 | `d69c13b900d9…` |
| 2 | `runs/seed2_cap200k_complete` | 10000000 | 30 | -13.767 | 4.153 | 23.1% | 3566.2 | 6.27 | `7444566305ef…` |
| 3 | `runs/seed3_cap200k_complete` | 10000000 | 30 | -14.867 | 3.243 | 19.4% | 2217.7 | 6.50 | `aaed2754db34…` |

## 学习曲线

![每种子与跨种子评测曲线](learning_curve.png)

曲线按每 1M 名义训练帧的 30 局评测均值绘制；阴影/误差条为跨种子样本标准差。

## 容量消融

未接入：没有 50k/100k 的完整配对运行；该部分依赖 Issue #27。

## 训练预算对比（10M vs 20M 名义帧）

仅比较显式选择的运行；同一运行的两个名义帧评测必须各有 30 局原始分数。配对差值为 20M 均值减去 10M 均值。

| Seed | 运行目录 | 实际硬件 | 10M 均值（局数） | 20M 均值（局数） | 配对差值 | 状态 |
|---:|---|---|---:|---:|---:|---|
| 1 | `runs/pong-budget-5m-seed1` | NVIDIA GeForce RTX 4070 Ti SUPER | -14.867（30） | 17.933（30） | 32.800 | 完整 |
| 2 | `runs/pong-budget-5m-seed2` | NVIDIA GeForce RTX 4070 Ti SUPER | -13.767（30） | 18.100（30） | 31.867 | 完整 |
| 3 | `runs/pong-budget-5m-seed3` | NVIDIA GeForce RTX 4070 Ti SUPER | -14.867（30） | 10.033（30） | 24.900 | 完整 |

配对差值：均值 **29.856**，样本标准差 **4.317**（ddof=1，n=3）。
20M 配对种子均值 **15.356**，与专业人类基线差 **6.056**，与论文 DQN 差 **-3.544**。

![训练预算实验的逐种子学习曲线](training_budget_learning_curve.png)

实际硬件：NVIDIA GeForce RTX 4070 Ti SUPER；NVIDIA GeForce RTX 4070 Ti SUPER；NVIDIA GeForce RTX 4070 Ti SUPER。

## 失败搜索

未接入：未选择 --failure-search-root；默认基线不内嵌失败搜索证据

## 产物

- `summary.json`：机器可读的完整汇总与警告
- `per_seed.csv`：逐种子最终结果
- `learning_curve_per_seed.csv`：每种子逐轮评测
- `learning_curve_aggregate.csv`：共同评测帧上的跨种子均值与样本标准差
- `learning_curve.png`：学习曲线图
- `training_budget_comparison.csv`：显式选择的训练预算配对明细
