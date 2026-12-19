# SigmaDesign v6-4a 中止报告

**FAILED_INTEGRITY · Stage 0.5 · 2026-12-19 00:54:57 +08:00**。第二个开发参考袋的裸核 SDF 回读改变了一个磷原子的立体标记。程序在一致性断言处停止，未执行训练或测试。现有结果无法判断口袋条件是否改善片段组成、EquiformerV2 是否优于纯几何化学输入，或生成片段袋的完整分子通过率。

## 停止现场

- 固定计划见 [SMOKE_PLAN.json](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/SMOKE_PLAN.json)。第 2 个袋为开发参考组成，种子 642014，核编号依次为 922、1144、399、1708、1074、1013。
- [smoke4.py 第 63 行](code/smoke4.py#L63) 检查带原子映射的立体 SMILES 是否逐字相同。[裸核 SDF](smoke_sdf/smoke_1_bare.sdf) 的映射号 15 在写出前为 `[P:15]`，回读后为 `[P@:15]`。元素、原子映射、键与电荷检查已通过，坐标误差检查尚未执行。该磷连接两个带不同映射号的羟基。现有证据只确认标记改变，无法据此判定真实构型发生翻转。
- 计划 5 袋中完整跑完 1 袋，第 2 袋中止，余下 3 个重组袋未运行。第 1 袋裸核及修饰后结构均完成世界坐标回读，逐原子最大误差均为 0.000066371 Å。非法 token、不可行树、碰撞的预期拒绝检查已记录。整套冒烟未通过，不能用第 1 袋推断成功率。
- [ERROR.json](ERROR.json) 保存原始异常与完整调用栈。[INCIDENT.json](INCIDENT.json) 记录进程、任务、停止点和缓存内现场文件的摘要。另见 [原始日志](logs/backend_smoke.log) 和 [冒烟部分结果](BACKEND_SMOKE_TEST.json)。没有跳过失败、自行修补、改阈值或补抽。

## 已完成的数据与暴露审计

| 集合 | 保留记录 | 唯一口袋 | 备注 |
|---|---:|---:|---|
| CD train | 74,880 | 74,438 | 原 77,279 对，剔除 2,399 对 |
| val_select | 5,120 | 5,103 | 2,361 个口袋的 2,369 对满足口袋及骨架双未见 |
| test_dev | 30 | 30 | 仅锁定元信息与参考父体，三档各 10 例 |
| GEOM train | 137,048 | 不适用 | 按过滤后骨架频次重算 K=5 权重 |
| GEOM val | 2,407 | 不适用 | 411 个实际训练未见骨架验证样本 |

CD 训练集按 InChIKey 前 14 位保守排除 1,730 对，另剔除 669 对 N 超限记录。原验证集 5,197 对中 39 对 N 超限，包含 1 对命中保守排除标识的记录。三个最终集合两两口袋交集均为零。测试与训练共享 25 个靶点标识、29 个 PDB 标识。测试参考有 26 个不同规范父体，均也存在于选模池。详见 [切分审计](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/POCKET_SPLIT_AUDIT.json)。

按提议器计划训练池，30 个测试口袋中有 9 个同时满足骨架未见。C0 历史训练以及 C1b 和 Deco_ArmA 历史选模均覆盖 30 个口袋。SigmaDock 历史曝光缺完整凭证，标记 unknown。**全链条严格未见 n=0，指标 NA**。详见 [暴露审计](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/EXPOSURE_AUDIT.json)。

[词表审计](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/VOCAB_AUDIT.json) 记录 2,183 个活跃核及 920 隔离状态。CD 与 GEOM 训练池分别有 348 和 1,545 个零频核。CD 验证标签中 540 / 24,423 个核 token 未在 CD 训练池出现。96 个开发袋的 [求解器校准](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/WITNESS_TESTS.json) 得到 83 个合法见证与 13 个预算超限，锁定 25,000 节点及 250,000 布局上限。预算超限的袋没有被判为已证明不可行。

## 已完成的数值检查

采用已定位口袋，纯蛋白规范化后固定 t=1.0。16 个开发口袋的时间诊断见 [UNIT_TESTS.json](UNIT_TESTS.json)。配体篡改最大差为 0，三个刚体变换误差均为 0，单条与拼批最大差为 1.3411 × 10⁻⁶，无跨样本边。训练与选模共 79,541 个唯一口袋已缓存并回读，摘要见 [CACHE_development.json](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/CACHE_development.json)。测试口袋特征未提取。

## 尚无结果的阶段

提议器训练前单测与显存预检均未运行。特征短对照和正式训练合计执行 0 / 71,000 步，无最佳输入、权重、训练臂或温度。Test B、配对置信区间、药化、新颖性和可选打分未执行。四组 360 个测试槽均未启动，Real、Null、Donor、Reference-Bag 的通过数和 Pass@3 均为 NA。没有正式案例，smoke_sdf 仅保存开发冒烟现场。目录中的提议器和训练代码尚未经本轮验收。

## 现场核查

物理 GPU 3 在启动时通过型号、UUID、PCI、显存和利用率检查。冒烟进程退出码 1，退出后该卡无计算进程，复查显存 1 MiB、利用率 0%。七项资产文件 SHA256 及切分清单保持一致，受保护目录的文件元数据快照无变化。冒烟结束处的内存参数复核因中断未执行。实验保持停止。此次归档保留中止状态，发布副本中的本机路径与硬件标识已脱敏，详见 [PUBLICATION.json](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/PUBLICATION.json)。起点与工作区记录见 [START.json](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/START.json)。[ARTIFACTS.sha256](https://github.com/zwy721/sigmadesign_v6/blob/92d82dcfe7da728f36154fd11c9feebc377b9cae/runs/v6_4a_pocket_proposer/ARTIFACTS.sha256) 覆盖本次中止记录的发布副本，排除自身、临时目录和外部缓存。
