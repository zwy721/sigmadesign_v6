# 后验诊断复核说明

本目录只记录用户指定的 R1_CD_Reg（T=0.85，top_p=0.90）与同面板 v6-4a 结果的比较。执行时没有重选温度、重新训练或重新提取 EqV2 特征。[原 v6-4b](../v6_4b_proposer_upgrade/) 仍为 BLOCKED。[v6-4a](../v6_4a_pocket_proposer/) 提供 4a-B（T=0.75）基线、30 个固定目标、参考父体、Donor、特征缓存及冻结后端。test_dev 第二次使用，只支持探索性判断。官方 CrossDocked 100 未访问。

## 可追溯的输入

- 上游基点为 [15ed6d5](https://github.com/zwy721/sigmadesign_v6/commit/15ed6d5ee5a0bc626952816212ab23426d6fe3c1)。[INPUT_LOCK.json](INPUT_LOCK.json) 记录本机两套原始归档的 SHA256、逐项读取清单以及各模型文件、数据库和后端实现的摘要。公开版历史归档曾对机器标识与路径脱敏，本机原始清单与公开清单的对应关系见各历史归档的发布记录。
- [CONFIG.json](CONFIG.json) 固定本次使用范围与统计口径。[EVAL_PROTOCOL.json](EVAL_PROTOCOL.json) 只对本次授权诊断生效。[RUN_CODE.sha256](RUN_CODE.sha256) 锁定提交给实际作业的脚本。代码从上游按限定路径导入，common_b.py 只为原版 witness_b.py 提供适配接口。独立测试索引位于原缓存的 test_dev 子目录，接受缓存描述所锁定的唯一索引，逐分片复算摘要，使用只读 mmap。
- 硬件仅允许物理 GPU 3。先加载根环境，再设置设备并检查空闲度、单卡可见性、UUID 和总线。模型推理采用确定性 FP32，禁用 TF32 和 AMP。CPU 复核保留原有统计精度，分子文件保留原有坐标写出和回读精度。Vina 使用原生 CPU 实现。
- 历史后端只导入代码、阈值和协议。其内部目录名含 official 的文件仅用到冻结协议、校准、几何和代码锁。组装入口使用本轮独立空观测清单。训练数据库中的蛋白记录按既定 30 个口袋标识只读查询。参考构象只在 GPU 任务完成之后的评价路径读取。
- 工作区根目录未提供可用的 Git 索引。发布在本轮 tmp 下独立准备，只允许新增本轮目录内的清单文件。发布版对硬件身份、进程号及本机绝对路径脱敏。原始记录仍留在运行机器上。所有模型权重都引用封存版本，不复制到本目录。外部特征分片、引擎临时轨迹、打分临时目录及任何凭据均不发布。

## 入口和依赖

在仓库根目录执行的固定主入口为

```bash
bash runs/v6_4b_r1_eval30/code/run.sh
```

此入口只可用于初次运行。已归档目录不能覆盖复跑。它依次检查固定输入、重核 30 个参考袋、运行 360 个生成任务、回读世界坐标 SDF、执行 Vina。仅生成环节使用 GPU。只有全部历史权重、原始缓存与原机 sigmadock 和 vina_work 环境齐备才能执行。外部缓存位置为 $CACHE_ROOT/v6_4b_r1_eval30/。

分析、报告和最终核验使用 code/env.sh 所定义的解释器与目录。依次调用 code/paired_eval.py、code/report_eval.py 和 code/audit_eval.py。其中 INTERPRETATION.json 是根据本轮结果撰写的中文判断，只有报告生成器读取，模型与采样路径不读取它。本机日志和各阶段退出码保存在 logs/。

## 表格解读

1. 每个任务的首次袋和最终袋见 TASKS.jsonl。PROPOSALS.jsonl 含每次尝试的随机种子、合法 witness、预算与耗时。参考袋只做一次静态检查。首次、最终和口袋级的分母严格分开。没有新加修饰的完整分子也可能通过主门控。
2. [DENOVO_30_RESULTS.json](DENOVO_30_RESULTS.json) 分开统计合法分子和通过门控的分子。[PAIRED_VS_4A.json](PAIRED_VS_4A.json) 的 panels.all 与 panels.proposer_double_unseen 对应全部和双未见口袋。两版各自的值及 95% 区间在 old 与 new，原始数量在 old_counts 与 new_counts。版本间差值在 vs_4a，组间差值在 within_R1。
3. difference_in_means 在各组有效读数上计算均值之差，common_pairs 在两侧同口袋同种子均有有效结果时计算差值。Pass@3 和口袋内多样性按口袋对应。总体多样性在每轮整组自举中重新计算两两距离。所有方法、所有种子共享同一轮口袋抽样。无定义的区间不填零。
4. Vina 的原始及优化后第一项总分分别用 before 与 after 表示。full、bare、change 和 vs_native 分别指完整、裸核、完整减裸核、完整减原生。high_affinity 是同阶段完整分子总分严格小于该目标原生配体的比例。优化后复核不改变原始成败。原始分子和局部优化物单独保存在 scoring/，其中 details.json 逐个记录重新检查的结果。完整评分配置和成功读数数目见 [SCORING.json](SCORING.json)。
5. [CASE_INDEX.json](CASE_INDEX.json) 列出首批不同口袋各自首个严格通过的 Real 案例。读回误差只衡量文件导出一致性。原子编号从零开始，未向 SDF 人工写入原子映射号。

## 文件核验

以下命令在本目录运行。主清单不包含自身。

```bash
sha256sum --quiet -c ARTIFACTS.sha256
sha256sum --quiet -c RUN_CODE.sha256
sha256sum --quiet -c EVAL_PROTOCOL.sha256
```
