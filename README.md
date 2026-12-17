# SigmaDesign v6

本仓库收录环位点修饰头（Decoration Head）的化学审计、模型代码、训练权重和验证结果。给定蛋白口袋和去除可逆修饰后的三维配体骨架，模型为环上的可用方向预测 H、F、Cl、CH₃、OH 或 NH₂。

[中文晨报](MORNING_REPORT_ZH.md) · [v6-0 化学审计](runs/v6_0_audit/V6_0_AUDIT_ZH.md) · [v6-1 权重](runs/v6_1_decoration/best_decoration.pt) · [10 组 SDF](runs/v6_1_decoration/cases.zip)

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
