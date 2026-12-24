# M2.5 · Official CrossDocked 100

[中文报告](REPORT_M25_OFFICIAL100_ZH.md) · [三面板图](PROGRESSION_M25.svg) · [逐槽结果](SLOTS.csv) · [逐槽配对差](SLOT_DELTAS.csv) · [配对区间](PAIRED_CI.csv)

本轮对锁定的双模态检查点做小分子盲测。B 固定 R1 袋，C 只使用蛋白图自主提袋。NN 全程关闭手写排斥力，A3 仅使用原定后缀。主结果均用 D2，D0 只用于修饰碰撞分析。没有训练、调参或重新选模。

## 复核路径

- `CONFIG.json` 和 `AUDIT.json` 固定口袋、取样与评分参数，逐项比对 U1 封存配置。编辑阈值为 M2.5 开发阶段锁定的 0.79。
- `VERIFY.json` 记录生成前的门控和分组审计。每张物理卡按 UUID 独立映射，卡号按最后指定的 0、1、2 执行。程序按进程限制显存，并保留共享卡余量。
- `GENERATION_LOCK.json` 逐槽记录 D0 和 D2 状态与世界坐标文件摘要。生成进程结束后方能开始 CPU 阶段。案例在评分前锁定，每个文件含四臂各自的裸核与完整生成分子。
- `GEOMETRY.json` 汇总 PoseBusters 基础几何、编辑、提袋与软碰撞诊断。`WORLD_CHECK.json` 记录从原始生成坐标独立复算的结果。`SCORING.json` 记录 Vina 版本与去重分母，ID 24 无受体，不填补能量。
- `SLOTS.csv` 中 8 条历史臂和 4 条 M2.5 臂各 1,000 行。槽号等于口袋编号乘以 10 再加种子下标。失败槽保留，缺失留空。重原子数来自既有逐槽记录或本次 RDKit 检查。LE 为单分子 Dock 除以重原子数。
- `PAIRED_CI.csv` 每行以 comparison 减 reference。endpoints 以全槽或全口袋为分母，own_pass 按各自通过集，common_pass 按共同通过且该指标可测的槽。率差乘 100 得百分点。每个分面板独立整口袋重采样 2,000 次。`FINAL_CHECKS.json` 包含从逐槽差值独立复算的误差。

## 执行与依赖

从仓库根目录运行 `bash runs/m25_official100_seal/code/gpu.sh`。CPU 路径使用同目录的 `score.sh` 和 `finish.sh`，独立 tmux 会话分别等待生成锁与 GPU 释放、评分完成与坐标复核。各阶段保留断点，已封存的生成不能重启。需要本机静态几何表、锁定检查点、纯蛋白缓存、既有生成归档、只读代码及 sigmadock 和 vina_work 环境。本目录的推理代码按 U1 归档协议适配 M2.5 权重，使用严格的全模型参数加载。未提交检查点、缓存、原始轨迹与日志。

在本目录运行 `sha256sum --quiet -c ARTIFACTS.sha256` 可复核轻量文件。
