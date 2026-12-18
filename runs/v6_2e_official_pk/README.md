# v6-2e｜CrossDocked 官方 49 例端到端评测

[中文裁决报告](REPORT_V6_2E_PK_ZH.md) · [完整统计](RESULTS_PK.json) · [分层指标](METRICS.csv) · [配对区间](PAIRED_CI.csv) · [八组案例](cases/index.csv)

冻结全部模型。三组共用 147 份初始刚体状态、v6-2b 主裸核库、M2_W1_TRIG 采样器和 Arm A。第四组复用 v6-1a 终态，隔离更换修饰头的影响。参考裸核诊断在采样结束后执行。

**C1b 选边、C0 选方向的混合臂**在全体通过 122/147，实际新增修饰且通过 94/147。在双方父体与骨架均未见的 12 例上通过 27/36，裸核二维拓扑正确 0/36。几何通过和化学还原必须分别解读。两个新头在含立体父体口径均为零重合，按去手性结构仍命中 13 例。

## 核查路径

- [输入锁](INPUT_LOCK.json)、[设备](DEVICE.json)、[单测](UNIT_TESTS.json)和[先验哈希](PRIORS.csv)记录运行前提。原缺库 21 条用封存的 v5 生成器还原，另 126 条直接加载历史张量。两类都核对 v6-1a 和 v6-2a 的张量摘要。
- [暴露明细](EXPOSURE_49.csv)按复合物列出训练池与实际抽样重合。[静态端口可达性](REACHABILITY.csv)只用于事后分析。
- [逐轨迹表](TRAJECTORIES.csv)按官方 ID、种子与模型对齐。[选边与方向](ATTRIBUTION.csv)保留首步和终态图。[逐例汇总](BY_CASE.json)及[真值裸核](TRUTH_ARMA.json)供进一步核查。
- [结果清单](ARTIFACTS.sha256)只覆盖当前版本的轻量文件。完整 UUID、总线、进程号和运行日志保留在原机。发布副本只保留设备匹配结论，并将缓存根目录改为环境变量。模型、训练库、官方输入和中间轨迹均不随此次提交分发。

## 离线复核

在本目录运行以下命令，仅需 Python 3.10 或更新版本和系统哈希工具，无需 GPU。脚本会核对清单、分层、暴露、先验、W1 采纳、复用终态、端口、配对胜负、案例索引及记录的坐标误差。

```bash
sha256sum -c --quiet ARTIFACTS.sha256
python3 -B code/verify_public.py
```

完整推理依赖原机只读的 v5 环境、v6 历史归档、权重和缓存。运行入口为 [run.sh](code/run.sh)，其中物理 GPU 4 的型号、UUID 和总线需由运行前的 nvidia-smi 查询写入本机设备记录。入口拒绝覆盖已完成评测。后续 CPU 步骤依次为 [exposure.py](code/exposure.py)、[analyze.py](code/analyze.py)、[report_pk.py](code/report_pk.py) 和 [seal_pk.py](code/seal_pk.py)。SDF 的 RDKit 回读及坐标比对在生成时完成。
