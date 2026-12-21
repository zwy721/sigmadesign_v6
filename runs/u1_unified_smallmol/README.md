# U1 统一小分子实验

结果入口为 [中文晨报](REPORT_U1_UNIFIED_SMALLMOL_ZH.md)、[逐槽配对区间](PAIRED_CI.csv) 和 [完整审计](UNIT_TESTS.json)。锁定的推理模型为本机本目录下的 `best_unified.pt`。冻结消融另用 `stage1_frozen_best.pt`。两份文件均是完整模型，分别独立加载，SHA-256 见 `DECISION_LOCK.json`。Git 仓库只保存代码和验证证据。

## 数据和权重

- 数据读取入口在 `code/safety.py` 与 `code/dataset.py`。只有已审计的训练、选模和开发集标识能通过访问检查。开发集结构在训练选模锁存在后才可用于评测。训练和评分使用只读、不可变的 SQLite 连接。
- 四个新头与原生力块由 `UnifiedModel` 注册。口袋提议以蛋白图为唯一输入，训练时切断该任务返回主干的梯度。推理仍需上游网络代码、刚体核库、化学字典、数值表和开发集几何协议。它们不提供学习到的任务头。
- A 项的 SigmaDock 基线在独立模型实例中直接读取原版 EMA。该实例销毁后，U1 与冻结消融各自只加载一份完整权重。B 项仅复用 90 个袋的离散编号和配对种子。C 项由内部提议头和化学可行性检查产生片段袋。
- `VAL_CURVES.jsonl` 保留每次验证，包括触发回退的记录。选模按两个对接比值同时达标，再最小化连接、编辑和修饰损失相对 Step-0 的均值。若无达标点，优先最小化较差的那个对接比值。
- `incidents/` 保存前次预检及工程排查现场。子目录内的旧报告和 STOP 文件只对应当时运行。当前结果由本目录根部的检查、锁文件与报告给出。

## 本机执行

依赖本仓库的环境、只读历史开发集代码与缓存。下面各条命令从仓库根目录执行。GPU 入口分别用本地作业锁和跨作业的显卡锁避免重复运行。完成态由落盘的锁文件标识。入口检测到本阶段已完成时会退出。

```bash
bash runs/u1_unified_smallmol/code/train.sh
bash runs/u1_unified_smallmol/code/evaluate.sh
bash runs/u1_unified_smallmol/code/score.sh
```

第一条依次执行 CPU 隔离审计、GPU 检查、Gate-0、冻结热身和全量解冻。未完成训练时可从最近一次事务断点恢复，通常每 100 步保存。第二条可在训练运行中排队，获得作业锁后复核选模摘要。每个槽独立记录已完成的主轨迹、后缀轨迹与编辑决策。第三条仅在生成结果锁定后进行 CPU 评分，按受体和世界坐标分子去重。已完成的 Score/Min 和 Dock 分别记账。

```bash
source runs/u1_unified_smallmol/code/env.sh
"$PY" -B code/checks.py
"$PY" -B code/report.py
"$PY" -B code/seal.py
sha256sum --quiet -c ARTIFACTS.sha256
```

环境脚本切换至实验目录。报告依赖本地保留的逐槽记录和 Vina 日志。发布入口为仓库根目录下的 `bash runs/u1_unified_smallmol/code/publish.sh`，只稀疏检出 U1 路径并验证提交范围。推送核验后由 `code/seal.py --clean` 回收临时优化器和轨迹张量。输出清单对已发布文件逐一计算 SHA-256，权重另由选模锁单独校验。
