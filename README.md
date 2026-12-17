# SigmaDesign v6

本仓库收录环位点修饰头（Decoration Head）的化学审计、模型代码、训练权重和验证结果。给定蛋白口袋和去除可逆修饰后的三维配体骨架，模型为环上的可用方向预测 H、F、Cl、CH₃、OH 或 NH₂。

[中文晨报](MORNING_REPORT_ZH.md) · [v6-0 化学审计](runs/v6_0_audit/V6_0_AUDIT_ZH.md) · [v6-1 权重](runs/v6_1_decoration/best_decoration.pt) · [10 组 SDF](runs/v6_1_decoration/cases.zip)

## v6-2a 裸核端口并集与官方配对复测

[中文报告](runs/v6_2a_bare_port_union/REPORT_V6_2A_ZH.md) · [裸核库接口](sigmadesign6/bare_bank.py) · [构库审计](runs/v6_2a_bare_port_union/BANK_AUDIT.json) · [参考树可达性](runs/v6_2a_bare_port_union/reachability_compare.csv) · [147 条配对记录](runs/v6_2a_bare_port_union/paired_147.csv) · [8 组 SDF](runs/v6_2a_bare_port_union/cases/) · [读取与复现](runs/v6_2a_bare_port_union/REPLAY_ZH.md)

冻结模型与刚体初态，切换至 2,184 个裸核模板的端口并集库。48 例多片段的参考树可达数从 31 增至 38。7 例原缺库面板的端到端 Pass@3 从 4/7 升至 6/7。42 例对照中，裸核二维正确数从 29/119 增至 32/125，门控后端到端成功数从 103/126 降至 94/126。

## v6-1a 几何修复与官方串联

[中文报告](runs/v6_1a_geom_and_e2e/REPORT_V6_1A_ZH.md) · [验证审计](runs/v6_1a_geom_and_e2e/DEEP_AUDIT.json) · [7 例新解锁](runs/v6_1a_geom_and_e2e/official_7_unlocked.csv) · [42 例对照](runs/v6_1a_geom_and_e2e/official_bare_subset.csv) · [7 组 SDF](runs/v6_1a_geom_and_e2e/cases/) · [复核说明](runs/v6_1a_geom_and_e2e/REPLAY_ZH.md)

冻结权重后，桥头方向修复消除了原 200 例回放中的碰撞。清除全部手性标记后，桥头非氢 PR-AUC 从 0.9963 降至 0.7161，原验证分数受到标签相关特征影响。官方 100 例按预定条件筛出 49 例，三种子共 147 条轨迹。42 例多片段对照中，安全预检后全流程通过 103/126，含立体精确还原 2/126。以下 v6-1 部分保留修复前的封存记录。

## 未见父体验证

训练使用 7,600 个规范父体，验证使用另外 512 个父体、5,600 个复合物。两组均已剔除 CrossDocked2020 官方测试集的全部规范父体。以下结果来自参与早停和选模的验证集，统计 63,139 个可替换方向。最佳权重来自第 20,000 步。

| 方案 | 非氢 PR-AUC | 非氢 F1 | Macro-F1 | Top-1 | Top-3 |
|---|---:|---:|---:|---:|---:|
| 正常口袋 | **0.8589** | **0.7644** | **0.7103** | 92.71% | 99.22% |
| 环原子类型先验 | 0.1446 | 0.0000 | 0.1542 | 86.07% | 95.83% |
| 遮蔽口袋 | 0.4566 | 0.3853 | 0.3662 | 86.92% | 97.89% |
| 跨父体打乱口袋 | 0.3420 | 0.3363 | 0.3399 | 82.87% | 96.98% |

消融结果支持模型利用了口袋信息。遮蔽与随机替换会改变输入分布，无法仅凭这些结果确定具体的物理相互作用。

三维验收抽取 200 个独立父体，151 例实际新增修饰。200 例均通过 RDKit 检查，未发现低于 1.50 Å 的蛋白碰撞。1 例产生低于 1.60 Å 的分子内非键碰撞，详见[配对 9167 分析](runs/v6_1_decoration/CLASH_DIAGNOSIS.json)。

## 文件索引

- [修饰词表](runs/v6_0_audit/VOCAB_LOCK.json)、[多变体环及端口门控](runs/v6_0_audit/GATE0.json)和[切分统计](runs/v6_0_audit/top30.csv)
- [数据划分](runs/v6_1_decoration/SPLIT_AUDIT.json)、[训练配置](runs/v6_1_decoration/CONFIG.json)与[十个验证点](runs/v6_1_decoration/LIVE_PROGRESS.md)
- [SE(3) 数学推导](runs/v6_1_decoration/SE3_DIAGNOSIS_ZH.md)、[误差分解](runs/v6_1_decoration/SE3_DIAGNOSIS.json)与[开训前单测](runs/v6_1_decoration/UNIT_TESTS.json)
- [完整指标](runs/v6_1_decoration/RESULTS.json)、[各类精确率和召回率](runs/v6_1_decoration/classes.csv)、[逐父体碰撞记录](runs/v6_1_decoration/physical_200.csv)与[配对结构索引](runs/v6_1_decoration/cases/index.csv)
- [模型和实验源码](sigmadesign6/)、[v5 交接](MEMORY_V5_TO_V6.md)与[原实验复核记录](runs/v6_1_decoration/VERIFICATION.json)

## 下载后验证

在仓库根目录执行下列命令。校验脚本只依赖 Python 标准库，检查文件摘要、权重身份、训练与验证隔离、最佳步数、消融配对、三维验收统计及 SDF 压缩包。

```bash
python3 verify_release.py
```

实验源码依赖 v4、v5 的修复模板、r7.2-port-repaired、SigmaDock EMA、CrossDocked2020 及原始帧记录。发布的权重仅含修饰解码器和选模元数据。完整训练需要单独准备这些上游资产及本地环境。仓库不包含原始数据集、运行时缓存、预训练主干或服务器启动凭据。

公开副本使用相对数据路径和父体 SMILES 的 SHA-256，去除了设备唯一标识。训练入口从环境变量 `EXPECTED_GPU_UUID` 读取预期设备标识。实验 JSON 与权重中保留原始输入摘要，变更前后的文件摘要见 [PUBLICATION.json](PUBLICATION.json)，公开副本以 [ARTIFACTS.sha256](ARTIFACTS.sha256) 为准。
