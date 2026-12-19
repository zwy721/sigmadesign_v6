# v6-4a 存档与复核

本轮使用本机 v6 工作区及相邻 v5、SigmaDock 源码、已发布的片段库、只读 CrossDocked 与 GEOM 缓存。仓库根目录提供 env.sh。本机配置中的 V6、V5、SIGMADESIGN_LIBRARY、CROSSDOCKED_ROOT、SIGMADOCK_CHECKPOINT 和 CACHE_ROOT 须指向对应只读资产与本轮隔离缓存。版本和主资产摘要见 SOFTWARE.json、INPUT_LOCK.json，实际加载的冻结依赖见 BACKEND_LOCK.json。

## 独立复核

在本目录运行以下纯 CPU 校验，可以核对所持版本的正式文件、封存选择及评测入口。

```bash
sha256sum --quiet -c ARTIFACTS.sha256
sha256sum --quiet -c FINAL_SELECTION.sha256
sha256sum --quiet -c EVAL_CODE.sha256
sha256sum --quiet -c POST_CODE.sha256
sha256sum --quiet -c ARTIFACTS_STAGE0.sha256
```

最终选择引用最佳权重文件，未再复制。四个 CD 阶段各有带口袋标识的压缩 NLL 配对表，逐提议日志在 validation_draws/ 和 PROPOSALS.jsonl，逐槽结果在 TASKS.jsonl。用 FINAL_AUDIT.json 核对 71,000 次更新、360 个任务槽、冻结参数和分母。单次实验的口袋聚类区间不覆盖训练种子不确定性。原始测试口袋已解封，后续工作应如实记录本轮曝光。

## 本次实际运行路径

首次启动时，在空白隔离工作区用本机物理 GPU 3 的 nvidia-smi 记录建立 DEVICE.json。依据 CONFIG.json 的原始版本、INPUT_LOCK 和 START 记录完成 Stage 0。实际 CPU 审计入口为 code/base4.py、split4.py、vocab4.py、witness4.py、exposure4.py、lock4.py 以及 smoke4.py plan。纯蛋白门控入口为 code/protein_gate.sh。已在首轮完成开发缓存，续跑过程未重新提取。其版本、每个索引和分片的校验关系在 CACHE_development.json 与本机隔离大盘目录 development/ 下。

上次中止见 incident_smoke_atommap/ 与提交 92d82dc。INCIDENT_ORIGINAL.sha256 按该目录为根校验。该子目录内部 ARTIFACTS.sha256 和 SMOKE_CODE.sha256 是中止瞬间整个工作区的历史清单，需结合当时的源文件解读，不是当前子目录文件列表。原始身份和本机路径只保留在本机，发布差异见 GitHub 版 PUBLICATION.json。

以下为本机此次续跑的顺序，均从仓库根目录执行。仅用于理解执行过程或在另一个已按原始摘要恢复的独立工作区复核。完成态、已存在任务、新旧配置混用、缺少历史原件都会触发保护，禁止在封存目录复跑。代码未提供清除失败状态的通用入口。

```bash
bash runs/v6_4a_pocket_proposer/code/resume_to_train.sh
bash runs/v6_4a_pocket_proposer/code/eval_after_train.sh
bash runs/v6_4a_pocket_proposer/code/post_after_eval.sh
source runs/v6_4a_pocket_proposer/code/env.sh
"$PY" -B "$R/code/report4.py"
"$PY" -B "$R/code/audit4.py"
```

第一段只接受本次人工原子映射号导致的已知历史错误，校验旧清单和已生成分片，执行磷酸基回归、原五袋冒烟、单测与五个优化阶段。第二段先核验训练已结束，再从验证对照选臂、校准和封存。完成后唯一的特征提取对象为 test_dev，release4.py 单独投影出参考袋，generate4.py 不读取参考位姿。第三段在全部 360 槽终态写出且 GPU 进程退出后运行，quality4.py 单独恢复参考分子并验收，score4.py 在已有 vina_work 环境中调用 vina_worker4.py。Vina 中间文件仅保留在本机大盘。最后两个入口负责生成中文报告与完整性清单。

## 结构与记录

- 训练时按有效 batch 16 抽样，代码与配置摘要见 RESUME_CODE.sha256、EVAL_CODE.sha256，批次流及 SHA 见 batch_streams.npz 和 STREAMS.json。候选核 0–2182，BOS 2183、EOS 2184、PAD 2185，输出类 2183 对应 EOS。
- 参考唯一标识见 TEST_REFERENCES.json，四组槽位和 Donor 摘要见 TEST_TASKS.json。全流程依照任务口袋与种子派生独立流，求解器不向后端传递树。离线可复用同袋见证，正式 360 槽独立执行静态检查。
- 正式案例每组 4 份 SDF，均为世界坐标，映射号为零。原子对应关系用 case.json 内的从零开始的索引表达。报告的回读误差仅用于检查导出一致性。
- 文件中的 NA 或 null 指没有适用值或有效分母。未通过门控的样本及其失败标签均保留。评分只诊断已通过结构，优化后结果不改变原始终点。
