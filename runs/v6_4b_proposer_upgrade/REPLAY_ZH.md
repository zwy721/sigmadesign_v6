# v6-4b 复核说明

本轮在 Stage 3 温度门控处停止，状态为 BLOCKED。三臂均已完成训练，离线评测和温度扫描已完成。test_dev 和官方 CrossDocked 100 均未开封。没有最终模型锁和 3D 结果。

这份目录记录一次预先指定的三臂比较。保留每臂唯一双未见最优权重。原始模型、只读缓存和预训练权重由同仓库的 [v6-4a](../v6_4a_pocket_proposer/) 引用，历史提交为 [191b390](https://github.com/zwy721/sigmadesign_v6/commit/191b390c48ded78356472e78d51978e797bcb2eb)。分片、原始数据库、Vina 中间文件及逐槽中间轨迹不进入 Git。

## 归档核验

在所持仓库的 runs/v6_4b_proposer_upgrade/ 下运行下列命令。ARTIFACTS.sha256 以本目录为根，不包含自身。

```bash
sha256sum --quiet -c ARTIFACTS.sha256
sha256sum --quiet -c EVAL_CODE.sha256
```

主清单校验当前发布版本。公开版另可核验 TRAIN_CODE_PUBLIC.sha256。本机原始运行环境中的 TRAIN_CODE.sha256 与 CONFIG.json 的 training_lock 一一对应。公开版本将本机绝对路径和设备身份脱敏。发布时保留原始锁文件及其 SHA，源文件中物理 UUID 的明文比较改用等价的 SHA256 比较。发布版本的文件差异和摘要见 PUBLICATION.json。若需要恢复同一物理机器上的精确运行字节，应以本机留存的原配置、原始锁和原始现场为准。公开记录不能替代对本机驱动和 UUID 的运行时检查。

## 实际运行依赖

- 在本机 sigmadock 环境，通过 code/env.sh 设置物理 GPU 3、CUDA_DEVICE_ORDER、线程数、确定性设置、临时目录和只读历史模块路径。软件版本与启动核验见 SOFTWARE.json 和 DEVICE.json。
- code/common_b.py 使用 INPUT_LOCK.json 对应的历史归档根及外部缓存根。开发和测试的索引路径分别受限于固定白名单。缓存版本、索引、全部分片 SHA、成员、Donor、只读映射和有限性必须匹配。严禁重建历史特征或重跑 GEOM 预训练。
- 预检只核对测试文件的清单预期值。code/release_b.py 在验证集选模与温度摘要写出并再次核验后，才实际读取测试文件及原版参考袋、任务与对照结果。旧版和新版都不以测试结果选择本轮配方。官方 CrossDocked 100 不在该面板内。
- 历史代码由只读导入复用。生成端只接收裸核身份、目标口袋的蛋白图及元素、独立随机种子和冻结协议。Witness 只预筛。读取参考结构、计算完整分子指标的路径单独位于 GPU 生成结束之后。

## 阶段入口

下面记录单次执行顺序，用于追溯和审阅。命令依赖原机锁定的工作区、本次实际审批及对应阶段状态。在已封存的目录中不得覆盖重跑。第二次运行评测入口按预期返回非零退出码，随后仅生成停机报告并对已有记录进行离线复核。

```bash
source runs/v6_4b_proposer_upgrade/code/env.sh
"$PY" -B "$R/code/common_b.py"
"$PY" -B "$R/code/witness_b.py"
bash runs/v6_4b_proposer_upgrade/code/train.sh
"$PY" -B "$R/code/check_dispatch_b.py"
bash runs/v6_4b_proposer_upgrade/code/evaluate.sh
# 下列两个命令只用于归档停机结果，不执行模型推理。
"$PY" -B "$R/code/report_b.py"
"$PY" -B "$R/code/audit_stop_b.py"
```

首次 CPU 预检和槽分配回归中止均留存于 incident_index_path/ 和 incident_slot_binding/。续跑凭据在 RESUME.json、RESUME_SLOT.json。development_review/ 保留开发袋的首版实现和固定对照，最终实现对同批样例要求见证、节点数和判定一致。运行前锁清单限定实际代码。两个 shell 入口共享同一个作业锁，后者等待训练退出码为 0，逐阶段检查锁和异常记录。

首次离线评测时，我对提议器额外执行了 `requires_grad_(False)`，改变了零步幅 Null 张量在线性投影中的算子选择。旧基线逐口袋一致性检查在 Null 分支中止。现场与原锁见 [incident_null_dispatch](incident_null_dispatch/)，修复记录见 [RESUME_DISPATCH.json](RESUME_DISPATCH.json)。[最小用例](DISPATCH_REGRESSION.json) 在 CPU 上无梯度跟踪，验证展开输入从 mm 变为 bmm，连续输入仍均为 addmm。恢复 v6-4a 的 eval 和 no_grad 后完整重验离线阶段，要求旧模型三种条件全部逐口袋数值及各层汇总精确相等。同时验证各模型无梯度、参数摘要不变。训练和测试阶段代码、权重、阈值均保持原样。事故目录的 SHA256 以各事故目录为根。

训练入口先确定 CD 权重与共享批次，再执行物理卡校验、开训门控和 3×10,000 步训练。本次评测在 offline_b.py 的温度校准处按规则停止并释放 GPU 3。release_b.py、generate_b.py、post_b.py、paired_b.py 与完整闭环审计 audit_b.py 仅保留代码，均未执行或验收。实际归档脚本 audit_stop_b.py 独立重算 15 份逐提议文件，核对开发缓存记录、权重、训练步数、评测分母、文件摘要与历史目录。它保留 BLOCKED 状态，不会写入最终选择文件。

## 主要文件

| 目的 | 文件 |
| --- | --- |
| 开发集与历史缓存 | INPUT_LOCK.json、CACHE_AUDIT.json |
| 抽样与权重 | STREAMS.json、batch_streams.npz、CD_WEIGHT_AUDIT.json |
| 求解与模型门控 | WITNESS_UPGRADE_TESTS.json、UNIT_TESTS.json |
| 评估和选择 | TRAINING_RESULTS.json、TEACHER_RESULTS.json、RECIPE_SELECTION.json、TEST_B_POCKET_ABLATION.json、CALIBRATION.json |
| 聚合前的结果 | paired_*.json.gz、validation_draws/ |
| 科学门控停止与复核 | STATE.json、ERROR.json、STAGE3_STOP_AUDIT.json、ARTIFACTS.sha256 |
| 实验报告 | REPORT_V6_4B_ZH.md、NLL_CURVES.svg |

paired_*.json.gz 的 records 数组沿用 val_select_tokens.csv.gz 的记录次序。列为序列平均 NLL、总 NLL、目标数，再按 k=1、5、10 顺序排列全部 token 命中数、首核命中数。每个条件另附逐口袋宏 NLL。bootstrap 以口袋为单位，重算每轮微平均的分母和相关系数。离线评测共 4 个模型 × 3 种条件，另有 R1 Real 的 3 个额外温度。T=1.00 直接复用离线记录。
