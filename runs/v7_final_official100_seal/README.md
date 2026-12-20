# SigmaDesign v7-final · Official CrossDocked 100

[中文报告](REPORT_V7_FINAL_OFFICIAL100_ZH.md) · [四级演进](PROGRESSION.svg) · [配对效应](PAIRED.svg) · [三个世界坐标案例](CASE_INDEX.json)

预登记的 **Active / DecoV2_D2** 完整通过 871/1,000，严格通过 551/1,000，96/871 个完整分子存在蛋白软碰撞。新增原子引起的软碰撞为 0。主比较的 862 个可评分通过槽上，Vina Score、Min 和 Dock 均值依次为 −4.114、−5.929 和 −7.333 kcal/mol。

## 离线核验

在本目录执行以下命令。第二条仅需要 Python 3 和 NumPy，独立从逐槽 CSV 重算三层面板的关键 ID 聚类区间，不会初始化 GPU 或调用 Vina。

```sh
sha256sum --quiet -c ARTIFACTS.sha256
python3 -B code/verify.py
```

## 读表

- [SCORES.csv](SCORES.csv) 共 8,000 行。Base 是 v6-5，另有 A3 的三个组合和 Active 的四个组合。每组严格保留 1,000 槽，按 arm、slot 唯一定位，ID、种子固定。空单元格为不适用或无评分。ID 24 保留结构结论。strict 要求通过并有实际新增原子。clash75 统计整分子，new_clash 只统计新增原子。
- [PAIRED_CI.csv](PAIRED_CI.csv) 中 delta 为 comparison 减 reference，比例用 0 到 1。deco、model、combined、progression 依次对比 v7-2b、同门控 ArmA、v6-6b 和 v6-5。endpoints 保留所有槽。own_pass、common_pass、both_added、either_added 依次表示各自通过、双方通过、双方新增、任一新增。Vina 还要求可评分。HA 表示比原生配体能量更低的比例。interaction 与 interaction_D2 给出两种门控参照下修饰效应的差中差。edited_common 是其中实际换核且共同通过的槽。
- [SUMMARY.json](SUMMARY.json) 包括三层分组、失败标签、对应的转移数及指标。metrics 中每个三元组依次为点估计、95% 区间下限、上限。transitions 中的 01 表示仅比较组通过，10 表示仅参照组通过。
- [DECISION_LOCK.json](DECISION_LOCK.json) 的 index 为每个面板的 1,000 槽映射。空值表示封存失败。a 前缀对应 A3，e 前缀对应已采纳的换核。records 按唯一裸核、修饰方案记录挂接、几何与完整结构哈希。actions 每项依次为锚点原子、位点、首选类别与实际类别，编号从 0 开始，类别为 H、F、Cl、CH3、OH、NH2。
- [SCORING.json](SCORING.json) 与 [CONTROL.json](CONTROL.json) 记录评分来源、受体核验和 10 槽独立实测。bare_source 为 not_archived 的 101 个 Active 裸核没有可用的历史评分。alias_full_* 单列本轮恰好相同的完整结构结果，不回填历史账本。
- 每例包含 bare.sdf、base.sdf、v7_final.sdf、native_ligand.sdf 与 metrics.json。案例中的 base 指同一换核后的 ArmA_D0 对照，逐槽 CSV 中的 Base 则是 v6-5。

## 实施顺序

本轮已经封箱。历史权重、受体、临时结构及逐任务缓存不入库，锁中的缓存路径仅用于追溯。以下为实际实施顺序，完整执行依赖原机器的只读归档。

1. code/gpu.sh 启动固定入口 infer.py，核对独占锁、UUID 和权重后调用 replay_seal.py。仅从封存裸核推理，未进行训练、重新提议或扩散。guard71.py 提供本轮独立的只读运行环境。两个无环位点的结构沿用历史处理。
2. GPU 退出且结构锁通过后，CPU 执行 eval_cpu.py 的 10 槽复算。plan_cpu.py 精确去重并调用 dock_worker.py。复用原受体、盒子与历史实现，单任务单核，结果按任务保存。局部结果齐备后由 collect.py 复核化学与几何，Dock 完成后用 collect.py finish 汇总。
3. paired.py 复用 v6-5 统计函数。examples.py、figures.py、report.py 输出案例、矢量图和报告。verify.py 独立检查发布数据。GPU 权重、软件、输入哈希和逐原子核验见 [冻结记录](FROZEN_AFTER.json) 和 [单元测试](UNIT_TESTS.json)。
