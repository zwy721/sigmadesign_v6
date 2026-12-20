# SigmaDesign v7-2b

[一次性盲测报告](REPORT_V7_2B_OFFICIAL100_ZH.md) · [三层面板及置信区间](PAIRED_CI.csv) · [案例](CASE_INDEX.json)

在本目录执行 `sha256sum --quiet -c ARTIFACTS.sha256` 可离线核验发布文件。封存任务不得重启编辑或重新评分。历史权重、受体、封存输入和本轮逐槽缓存均未入库。

## 执行顺序

1. `code/gpu.sh` 固定 GPU 3，仅用于首次执行或未封存时恢复。加排他锁后检查已用显存低于 500 MiB，30 秒复检仍被占用即停机。绑定运行时 UUID 后复用经 SHA256 验证的 edit72 和原冻结后端。当前目录的 guard72.py 提供独立盲测环境，Official 只读提供封存口袋与原始终态，不构造训练数据源。
2. `code/score.sh` 仅在全量决策锁定后可用。仅对新采纳的完整分子调用 Vina，读取底层封存记录核验未修改槽。已有决策、单分子局部评分和 Dock 结果均按文件恢复。若有 STOP.json，禁止继续。遇工程故障先归档，再按阶段限额修复。
3. 统计与审计在 CPU 上依次使用 metrics.py、cases.py、audit.py、report.py 和 seal.py。完整复核依赖相同的本机环境和只读归档。发布包已包括最终统计、逐槽决策、各策略评分、采纳分子的世界坐标和优化后结构。SCORED.jsonl.gz 含化学性质，SCORES.csv 中空值对应不可评分的槽。未通过槽仅在 TASKS.jsonl 中保留。

`TASKS.jsonl` 的 accepted 是共享候选几何回滚结果，按方案分析须使用 use。fire、use、why 依次为各策略触发、实际采纳和原因。Active_RescueOnly 对原通过槽不执行换核。PAIRED_CI.csv 中基线为 A3_D0，区间与差值使用原始单位，比例采用 0 到 1。
