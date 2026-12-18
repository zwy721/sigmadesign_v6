# v6-2d-deco · CD 从零训练与混训后精调

**真实口袋条件下，Arm A 在 CD 严格未见组胜出。** 验证集共 512 个父体、5,600 对。选模采用其中 246 个严格未见父体（245 个 Murcko 骨架）的非氢 AP 和 macro-F1 均值。官方 100 测试集未参与本次实验。

[中文验收报告](REPORT_V6_2D_DECO_ZH.md) · [完整结果](RESULTS.json) · [逐类指标](classes.csv) · [验证记录](LIVE_PROGRESS.md) · [配置](CONFIG.json) · [开训检查](UNIT_TESTS.json)

|模型与权重|最佳步 / 训练步数|CD 全体 AP|CD 严格未见 AP|CD 严格未见 macro-F1|主分|GEOM 严格未见 AP|
|---|---:|---:|---:|---:|---:|---:|
|[A 纯 CD 从零](best_armA_cd_scratch.pt)|20,000 / 20,000|0.85012|0.78957|0.68208|0.73582|0.18410|
|[B 混训后精调](best_armB_geom_to_cd.pt)|12,000 / 15,000|0.78262|0.72463|0.62455|0.67459|0.32345|

两臂本轮都只训练 CD。前 15,000 步的样本 ID、丢口袋标记、抖动时间和坐标摘要逐步相同。B 继承 [v1.5 混训](../v6_2c_deco_v15/)第 34,000 步权重。两臂的初始化、学习率、步数和早停设置有差别，不能把性能差异全部归因于 GEOM。

- [四方对照](TEST_A.json)覆盖全体、已见、严格未见和局部几何分层。[无口袋验证和口袋消融](TEST_B.json)中，严格未见 CD 无口袋 AP 为 A 0.42533、B 0.54668。
- [3D 挂接](TEST_C.json)复用种子 62003 的 200 个未见父体，其中 96 个属于严格未见骨架。两臂门控后均为 200/200 合法、无碰撞、各回退 1 次。见 [A 明细](physical_200_A.csv)、[B 明细](physical_200_B.csv)和 [A 的 10 组预测及参考 SDF](cases/index.csv)。

## 离线校验

在本目录运行以下命令。校验器仅使用 Python 3 标准库，核对文件摘要、配对训练记录、最佳步、指标以及挂接和 SDF 记录。

```bash
python3 -B verify_public.py
```

[ARTIFACTS.sha256](ARTIFACTS.sha256) 覆盖本目录发布文件。[PUBLICATION.json](PUBLICATION.json) 记录原始清单摘要、脱敏前后哈希以及排除的本机运行日志。两份权重、逐步训练记录、验证结果、报告和 SDF 保持原始字节。权重内部的配置哈希及配置中的源码哈希指向原始运行版本。本机绝对路径、进程号、总线地址和设备 UUID 已移除或参数化。

[研究源码](code/)用于审阅。启动入口依赖研究环境的根目录 env.sh、CACHE_ROOT、EXPECTED_GPU_UUID、原始输入及配置、v1.5 代码和权重、[v6-2b 缓存](../v6_2b_geom_cache/REPLAY_ZH.md)、SigmaDock EMA 与历史验证预测。完整的 code/verify_ft.py 还依赖原始断点、设备记录与验证 logits。发布目录的离线校验无需 GPU 或这些外部资产。
