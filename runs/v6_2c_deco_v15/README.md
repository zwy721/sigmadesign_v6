# v6-2c-deco · 修饰头 v1.5

在 GEOM 与 CrossDocked 上混训 40,000 步，每 2,000 步完成一次双验证。**第 34,000 步入选**。CrossDocked 严格未见组的非氢 AP 为 0.67675，macro-F1 为 0.59876，均低于 v6-1a 全清基准。该组有 246 个父体、245 个不同骨架，参与选模。官方 100 测试集未参与本轮训练或验收。

[中文晨报](REPORT_V6_2C_DECO_ZH.md) · [最佳权重](best_decoration_v15.pt) · [完整结果](RESULTS.json) · [验证曲线](LIVE_PROGRESS.md) · [开训门控](UNIT_TESTS.json)

| 验收 | 主要结果 | 明细 |
|---|---|---|
| A | CD 全体 AP 0.75088，桥头 AP 0.86560 | [分层与基准](TEST_A.json) · [逐类指标](classes.csv) |
| A-GEOM | 无口袋 AP 0.54431，严格未见 788 个分子 AP 0.55217 | [验证结果](TEST_A.json) |
| B 与 CFG | 严格未见组去口袋 AP 0.50329，打乱口袋 AP 0.33914。受测引导强度中 s=1 最好 | [消融与引导](TEST_B.json) |
| C | 200 例均合法，门控回退 2 次后无蛋白或分子内碰撞 | [逐例配对](physical_200.csv) · [10 组预测与参考 SDF](cases/index.csv) |

## 校验公开文件

在本目录用 Python 3 标准库执行以下命令。脚本读取本目录归档和同仓库 v6-1 的配对记录，不加载模型、不访问原始数据。

```bash
python3 -B verify_public.py
```

本次提交的校验范围以本目录的 [ARTIFACTS.sha256](ARTIFACTS.sha256) 为准。[PUBLICATION.json](PUBLICATION.json) 记录脱敏前后摘要及未分发项。权重、训练记录、20 份验证结果、指标和 SDF 均保留原始字节。权重中的配置哈希对应原始配置。设备 UUID、总线地址、进程号和本机绝对路径已移除或参数化。

## 研究记录

- [模型](code/model_v15.py)将 GEOM 和丢口袋的 CD 样本送入相同的零蛋白节点路径。解码器只对单个 `null_pocket` 向量做交叉注意力。[配置](CONFIG.json)记录精确类别权重。[训练记录](train.jsonl)中每行前 6 个 ID 来自 GEOM，后 6 个来自 CD。
- 首次验收触发了额外的数值复算断言。[首次退出记录](logs/training/STATE.json)保留该次状态。复跑加载同一最佳权重，沿用选模时的参数标记，主分和所有已记录的验证指标均精确复现，未追加训练。[差值记录](REPLAY_CHECK.json) · [最终状态](STATE.json)
- [研究源码](code/)供审阅。完整复跑依赖本机环境、原始配置及输入摘要、冻结的 SigmaDock EMA、[v6-2b 缓存](../v6_2b_geom_cache/REPLAY_ZH.md)、上游项目和 CD 训练口袋。启动脚本中的 `CACHE_ROOT` 和 `EXPECTED_GPU_UUID` 由研究环境提供。封存流程中的 `verify_v15.py` 还依赖原始运行现场、中间断点和验证 logits。公开文件的复核入口为 [verify_public.py](verify_public.py)。
