# 训练与评测：尚未完成的事项

更新日期为 2026-12-06。本轮复核从 `eddf90e2cb18849e4fe682c3b3cba7009b1ecd8d` 开始。
本文只列训练、评测和实验证据侧的开放范围；论文、Pre、发布流程见各自 Issue。
跨仓库交接见 Mondayindago
[PR #15](https://github.com/benyinshisan/Mondayindago/pull/15) 和
[`docs/miae01-pong-handoff.md`](https://github.com/benyinshisan/Mondayindago/blob/main/docs/miae01-pong-handoff.md)。

## 已归档并复核的结果

| Issue | 已完成 | 仓库内证据 |
| --- | --- | --- |
| [#39](https://github.com/benyinshisan/MIAE01E1-1/issues/39) 训练验收 | 同机重复短跑一致。12 月 5 日另行核验当前版本的 5,000 步 CPU 冒烟、230 项测试与结果汇总，仍待非实现组员签收当前版本 | [12 月 5 日复核](evidence/issue-39/verification-2026-12-05.md)、[原始验收](evidence/issue-39/readiness.md) |
| [#41](https://github.com/benyinshisan/MIAE01E1-1/issues/41) 训练预算 | 三个种子都已到 500 万决策步和 1,246,875 次更新；配对增益 32.800 / 31.867 / 24.900，均值 29.856 ± 4.317；5M 均值 15.356 ± 4.610 | [汇总](evidence/issue-41/summary.md)、[对照说明](training-budget-comparison.md)、`runs/pong-budget-5m-seed{1,2,3}/` |
| [#27](https://github.com/benyinshisan/MIAE01E1-1/issues/27) 容量消融 | 50k / 100k 各三个种子已完成，均跑满 2.5M 决策步和 30 局评测。相对 200k 的配对差：50k 均值 +3.744（-6.400 / +7.400 / +10.233），100k 均值 -1.589（-13.967 / +2.467 / +6.733）；平均耗时约 3,833 / 3,815 秒，峰值 RSS 2.32 / 3.64 GiB | [汇总](evidence/issue-28/summary.md)、`runs/seed{1,2,3}_cap{50k,100k}_complete/`、[验证记录](validation.md) |
| [#44](https://github.com/benyinshisan/MIAE01E1-1/issues/44) Q 值排序 | 在 4070 seed 1、250 万步重训权重上完成 64 个开局、256 个分叉和 30 个有效配对，9/30 胜分动作 Q 更高。12 月 5 日在 CPU 完整复跑，分叉记录和动作轨迹逐字节匹配 | [证据](evidence/issue-44/summary.md) · [复跑记录](validation.md) |
| [#28](https://github.com/benyinshisan/MIAE01E1-1/issues/28) 结果汇总 | 汇总已接入等预算失败搜索机器可读结果、128 次确认明细、19,172 帧预算图和 50k/100k 容量消融；`capacity_ablation` 不再为空，`warnings` 为空 | [汇总](evidence/issue-28/summary.md)、[验证记录](validation.md) |
| [#43](https://github.com/benyinshisan/MIAE01E1-1/issues/43) 主张与来源 | 已复核两条主张、论文和代码计数、归档来源及适用范围 | [主张](replication-claims.md)、[偏差表](deviations.md) |

## 仍缺训练证据

| Issue | 还缺什么 | 依赖 / 说明 |
| --- | --- | --- |
| [#24](https://github.com/benyinshisan/MIAE01E1-1/issues/24) 权重交接 | seed 1 原 RTX 3080 权重只有保管人确认，尚未在本机重新取回并计算哈希；seed 3 原权重没有任何可访问副本。seed 2 已实测匹配 `74445663…` | [交接说明](evidence/issue-24/canonical-checkpoint-handoff.md)、`verify_canonical_checkpoints.py`。取回后先跑 `--expected` 和 `--artifact` |
| [#25](https://github.com/benyinshisan/MIAE01E1-1/issues/25) 失败集 | 5M 冻结目标上的失败集已完成。Seed 2 原权重已验哈希，seed 3 副本和跨种子复测仍待完成 | [失败池](evidence/pong-imitation/search/failure-pools.json) · [归档权重交接](evidence/issue-24/canonical-checkpoint-handoff.md) |
| [#26](https://github.com/benyinshisan/MIAE01E1-1/issues/26) 代理筛选 | 单目标、单学生已做 64 次对 64 次确认；代理独立校准仅 16 条，准确率 50%，Brier 0.406，因此只能按“发现数 + 单批成本”报告。跨种子复测和三种子训练比较未做 | 需要 #24 权重；三臂训练见下节 |
| [#38](https://github.com/benyinshisan/MIAE01E1-1/issues/38) 跨 GPU 偏差 | 原 3080 权重未取回，尚未在 3080 上复跑，也未在当前 GPU 上评测 `d69c13b9…`。现有证据只能排除配置、代码版本和 NumPy，不能单独归因 GPU/驱动/cuDNN | 与 #24 seed 1 是同一阻塞。最便宜的一步是拿到原权重后在 4070 上只做评测 |
| [#40](https://github.com/benyinshisan/MIAE01E1-1/issues/40) 跨会话续跑 | 本地 CPU 和 4070 的“中断—恢复—连续对照”已通过；托管 Colab 的 Drive 取回、跨会话恢复、断点体积和耗时未验证 | [续跑说明](checkpoint-resume.md)、[Colab 交接](colab-training.md)。需实际 Colab 运行 |
| [#42](https://github.com/benyinshisan/MIAE01E1-1/issues/42) Colab 长跑 | 已有 T4 单会话 250 万步产物（`seed1_colab_20261201T105134253774Z`）；缺少当前版本的干净环境复验、200k 容量成本探针、CCU 实测、500 万步正式长跑、seed 2/3 排期 | [Colab 运行手册](colab-training.md)。Colab 连接器当前不可用，需人工在浏览器中执行 |
| [#44](https://github.com/benyinshisan/MIAE01E1-1/issues/44) Q 值复测 | 结论只覆盖一个 250 万步、4070 重训 checkpoint。seed 2/3 或其他检查点未复测，不能外推到 5M 冻结目标或论文 | 需要 #24 权重或新的同协议 checkpoint |
| [#29](https://github.com/benyinshisan/MIAE01E1-1/issues/29) 从零复跑 | 当前指引、汇总和失败回放入口已核对，待非实现组员按当前 `main` 从干净环境复跑并回填 #13 | [复跑配方](reproduction-recipes.md) · [自动复核](evidence/issue-39/verification-2026-12-05.md) |

## 三臂混训（跨仓库，尚未启动）

`configs/pong-imitation-pool-study.json` 已冻结设计：

- 三个训练种子：`29201`、`29202`、`29203`；
- 三臂：均匀中性开局、均匀搜索确认失败、代理排序确认失败；
- 每臂 10–20 个开局，每个开局最多 400 决策；12 轮、batch 128；
- 留出开局 `71400–71499`，主比较为 `ranked-failure - random-failure` 的交叉 bootstrap 下界是否大于 0。

当前阻塞：

1. 数据准备工具 `tools/prepare_pong_pool_training.py`（分支
   `local/miae-imitation-pool-training`，提交 `1199694`）要求均匀臂
   `prefix_steps == 0`，但 `prepare_pong_pool_openings.py` 生成的中性开局带有
   合法 12 步左右的前缀。两条接口需要对齐；应允许 `failure=False` 的合法中性
   前缀，或生成真正空前缀的 0:0 开局，然后跑一次小规模冒烟。
2. 中性家族 `71200+` 的 NPZ 尚未采集；两个失败臂的 NPZ 也需按冻结清单重新生成。
3. 三臂 × 三种子的训练与 100 个留出开局评测尚未排期。

## 建议顺序

1. **#24 seed 1 / seed 3 权重取回**：同时解锁 #38、#25/#26 跨种子和 #44 复测。
2. **#38 原权重评测**：拿到 seed 1 后先在现有 4070 上只做评测，成本最低。
3. **#42 成本探针 → 500 万步托管长跑**：先量 T4 吞吐、峰值内存和 CCU，再决定种子数。
4. **#40 托管 Drive 恢复**：在 #42 的同一运行上验证，避免重复占卡。
5. **三臂混训**：先修 `1199694` 的前缀接口并冒烟，再开正式训练。
6. **#44 跨种子复测**：有 seed 2/3 权重后，用同一 `46000–46063` 开局协议复跑。

## 证据与保管边界

权重、完整 checkpoint、ROM、逐帧 NPZ 和完整逐步元数据继续放在 Git 外。
仓库只保留配置、逐局/逐轮记录、哈希、脚本和图。不要把 `agent.pt`、`checkpoint.pt`
或私有绝对路径写进提交。
