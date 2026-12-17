# v6-2a 接口与复核

## 直接读取

在仓库根目录使用已配置的 RDKit 和 PyTorch 环境。读取已发布的裸核模板与 RDKit 原子顺序不需要 GPU、蛋白口袋或模型权重。

```python
from sigmadesign6.bare_bank import BareBank

bank = BareBank.load("runs/v6_2a_bare_port_union")
key = "0/c1ccccc1"
molecule = bank.reference_mol(key)
body = bank.body(key)
print(body["q"].shape, len(body["tip"]), len(body["patterns"]))
```

`bodies_bare_union.pt` 是兼容 v5 Layouts 的字典，按 `core_id/裸核规范异构 SMILES` 索引。配套 `BARE_REFS.json` 保存同一原子顺序的 RDKit 分子。加载时检查化学门控以及两个文件的 SHA256。三个没有通过 M2 的状态集合和四个原有的短接触见 [建库审计](BANK_AUDIT.json)。空候选条目无法承担跨片段连接。

## 接入无口袋数据

`bare_fragment(molecule, core_id, pairs, ports)` 接受切断外连键后已补氢的**单片段**分子。需要上游提供 r7.2 的切分、核心 ID、允许剥离的局部原子对（锚点、修饰原子）及已占用端口。该函数返回裸核键、RDKit 分子、保留的原局部索引和重编号的占用集合。切分与同构映射使用固定的 v5 模板代码。

1. 对各个源分子读入真实 3D 构象，按原切分顺序收集片段。先识别未知核心，再检查裸核键是否存在。
2. `bank.orders(key, bare)` 返回所有保持手性的候选排列。以 `source_xyz[kept]` 为输入，通过 `fit_core` 将源原子映射到代表几何顺序，保留占用端口和独立的构象元数据。
3. `bank.layouts().get(tuple(keys))` 可构造无口袋的模板布局。以原始端口条件和联合模式检查真实连接合法性。切勿将未覆盖的真值边标成负样本。无口袋预训练还需独立的父体去重、测试集隔离和手性特征处理。

[geom_smoke.py](code/geom_smoke.py) 中的 `map_molecule` 演示了接入过程。另有 [未用口袋或模型的接口检查](NO_POCKET_INTERFACE.json) 和 [本地历史 GEOM 小样本结果](GEOM_PILOT.json)。小样本未进入建库、参数更新或官方选型。

## 在原研究环境复现

先在独立工作副本准备 v6 的本地 `env.sh`、v4/v5 只读工程、r7.2-port-repaired、模板镜像修复 run_205327、封存 run_232038 和 v6-0、v6-1、v6-1a 目录。环境变量见 [v6-1a 复核说明](../v6_1a_geom_and_e2e/REPLAY_ZH.md)。v5 的 `banklib` 从封存别名和证据表展开 19 个别名行。公开包不含外部数据、冻结上游模型或本机环境。按仓库根目录相对路径执行。

单命令在 CPU 重建模板并校验静态可达性。

```bash
bash runs/v6_2a_bare_port_union/build.sh
```

推理、复核和汇总步骤如下。复现时将输出写入新工作副本，避免改动已发布结果。

```bash
S=runs/v6_2a_bare_port_union
bash "$S/check_ports.sh"
source "$S/env.sh"
"$PY" -B "$S/code/retention.py"
bash "$S/gpu.sh"
bash "$S/score.sh"
```

可选 GEOM 试点接受本地 manifest，每条含已校验的 source_sha256、source_archive_member_sha256 和 pickle_path。只读取首个构象。

```bash
"$PY" -B "$S/code/geom_smoke.py" "$GEOM_PILOT_JSONL"
```

- [端口静态可达性](reachability_compare.csv) 与 [候选保留](PORT_RETENTION.json) 仅作诊断。参考匹配组合不进入采样。生成器获得原始顺序的模板键、蛋白图与预先校验的刚体初态。C0 分析在采样结束后执行。
- [逐条配对](paired_147.csv) 在相同复合物和种子上比较。空化学指标表示没有连通合法输出，原轨迹仍计入总分母。v5 为已知全修饰输入，使用封存的终版表和 SDF 化学分数，未运行 v5 全修饰模型。
- W1 沿用冻结触发与采纳规则。raw 与 gated 对同一获选裸核分别关闭和启用三维挂接预检。C0 的诊断分数来自 W1 前的终端刷新，W1 不改变连接端点。成分相同但参考端点不同的情形以去手性规范 SMILES 为二维正确性的最终口径。
- [原库计时](TIMING_control.json) 与 [并集计时](TIMING_union.json) 以相同顺序、相同批量独立运行。用单调时钟和 CUDA 同步测量组装主循环，包含写入轨迹与触发续跑，排除模型加载、先验检查和后续修饰推理。Tree DP 计时包围每次 `tree_decode.solve`，含开放树桥接检查与锁定端点续跑。open_decode_s 包含开放树的部分 DP，二者不可相加。单机共享 GPU 的墙钟时间会随外部负载变化。

## 初次构库时的检查记录

CPU 调试时有三项检查中止过构库，均在 GPU 复测前完成复查。

1. 发布记录中的元组写入 JSON 后成为列表。两侧统一为 JSON 类型后逐行比较，未忽略字段。
2. 原参考行和裁剪后的首个供体有时不同。例如 10/OC1CCNCC1 的原参考行为 3487，供体行为 8458。此时使用原参考几何，另行投影供体。纯几何占位行不贡献端口或额外模式。
3. 最初的绝对短接触检查报告 4 个 1–3 短接触。逐一回查原库后，依照本次“新增为零”的要求，仅当整个模板逐字段相同且该接触原已存在时才计为继承。重新构库后缓存与参考分子的 SHA256 均保持不变。M2 筛选函数未改动。

## 校验交付物

在仓库根目录执行以下命令。校验不依赖外部数据或 GPU，第二条需要 NumPy、RDKit 和 PyTorch。

```bash
(cd runs/v6_2a_bare_port_union && sha256sum -c ARTIFACTS.sha256)
python -B runs/v6_2a_bare_port_union/code/verify.py
```

清单覆盖新目录的交付文件。模块源码位于 [bare_bank.py](../../sigmadesign6/bare_bank.py)，其哈希写入 BANK_AUDIT.json。临时文件及原始运行日志仅留在本地。
