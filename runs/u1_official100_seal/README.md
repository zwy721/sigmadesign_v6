# U1 · CrossDocked 100 盲测封箱

[中文报告](REPORT_U1_OFFICIAL100_ZH.md) · [三面板图](PROGRESSION_U1.svg) · [逐槽结果](SLOTS.csv) · [逐槽差](SLOT_DELTAS.csv) · [配对区间](PAIRED_CI.csv)

四个 U1 臂各有 100 个口袋、每口袋 10 个固定种子。B 复用 R1 袋，C 从蛋白自提袋。NN 不使用手写外力，A3 仅在触发后缀时引入手写排斥。所有 U1 评分臂均使用 D2。D0 用于碰撞诊断。

## 如何读取数据

- `CONFIG.json` 固定面板、种子、检查点摘要与推理配置。口袋编号从 0 开始，槽号等于口袋编号乘 10 加种子下标。
- `SLOTS.csv` 每行对应一个方法与槽。历史四级方法来自 v7-final 的生成结果表。历史行中不属于该方法的 U1 专有字段为空。失败槽保留，缺失能量留空。ID 24 继承封存的受体缺失状态。
- `SLOT_DELTAS.csv` 每行对应一次配对，按 comparison 减 reference 计算。通过率和严格通过率的逐槽差取 −1、0 或 1。软碰撞及能量只比较共同通过且可测的槽。
- `PAIRED_CI.csv` 中 endpoints 使用所有槽或口袋。own_pass 使用各方法自己的通过集，common_pass 使用共同通过集。比例差为小数，乘 100 得百分点。每张面板按原口袋聚类重采样 2,000 次。逐槽表不含重采样产生的重复行。
- `AUDIT.json` 记录提袋、修饰、编辑回滚与几何检查。`VERIFY.json` 记录世界坐标独立复核与先封锁再评分的时序。`FINAL_CHECKS.json` 包含从逐槽差独立复算的数值误差。
- `CASE_INDEX.json` 固定样例顺序与文件哈希。三个 SDF 各含四臂的裸核与最终分子，坐标单位为 Å，无参考配体。

## 校验与执行记录

在本目录运行 `sha256sum --quiet -c ARTIFACTS.sha256` 可校验轻量发布文件。实际执行依赖本机只读 U1 代码与检查点、静态表、纯蛋白缓存、已封存的盒子和受体、历史生成逐槽表以及 sigmadock 和 vina_work 环境。权重和工作区缓存未随发布上传。

本次从仓库根目录以 `bash runs/u1_official100_seal/code/gpu.sh` 启动。GPU 4 空闲后通过 `code/parallel.sh` 加入正在运行的 GPU 3 作业。并行进程使用相同检查点、不同输出目录和逐槽排他锁。每个 C 进程禁读 R1 输入。两个 GPU 均释放、生成锁摘要匹配后，才执行 `code/score.sh`。最后在本地环境运行 `code/verify.py` 和 `code/finish.py`。已封箱目录不再生成新槽。工程恢复过程见 `RECOVERY.json`，未提交的原始日志与逐分子轨迹保存在本机。

统计结果仅用于该固定盲测。未根据本面板重新训练、调参或选择权重。Vina 结果属于计算代理指标。
