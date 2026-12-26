# PoseBusters v2 · 428 个复合物零重训对接

**40 步单样本，统一模型有 27/428（6.31%）同时满足 RMSD < 2 Å 和 PB-Valid。** 原版 SigmaDock 为 141/428（32.94%），纯小分子对照为 33/428（7.71%），U1 为 43/428（10.05%）。

## 四模型主表 · Random-1

固定种子 0，每个复合物取一个预测。命中指对称性校正重原子 RMSD < 2 Å，联合成功要求同时通过全部 PB 检查。失败保留在 428 例中，RMSD 分布仅统计可计算的预测。

| 冻结主干 | 处理成功 | RMSD < 2 Å | RMSD < 2 Å 且 PB-Valid | PB-Valid | 中位 RMSD (Å) |
|:---|---:|---:|---:|---:|---:|
| SigmaDock_orig | 427 | 233/428 (54.44%) | 141/428 (32.94%) | 216/428 (50.47%) | 1.671 |
| M2.5_M2.6_Unified | 427 | 38/428 (8.88%) | 27/428 (6.31%) | 214/428 (50.00%) | 5.268 |
| M2_SMOnly_Ctrl | 427 | 63/428 (14.72%) | 33/428 (7.71%) | 200/428 (46.73%) | 4.641 |
| U1 | 427 | 70/428 (16.36%) | 43/428 (10.05%) | 213/428 (49.77%) | 4.247 |

统一模型相对原版的联合成功率差为 -26.64 个百分点（95% CI [-31.07, -22.20]）。两者 PB-Valid 相近，命中率从原版的 54.44% 降至 8.88%，主要差距在对接定位。

相对纯小分子对照，统一模型的命中率差为 -5.84 个百分点（95% CI [-8.41, -3.74]），联合成功率差为 -1.40 个百分点（95% CI [-3.27, +0.23]）。后者区间包含零。仅凭这组冻结权重的对比，无法把相对原版的全部降幅归因于加入多肽。

## 各档精度与五样本选择

Orig、Unified、Ctrl 分别指主表前三个模型。Top-1 按预测与受体的接触评分从五个样本中选一。Oracle-5 用真实 RMSD 选最小值，仅衡量采样覆盖，表中的 PB 与联合成功均在该姿态上计算。RMSD 的中位数、均值、P75 以 Å 计。

| 模型 | 口径 | 处理成功 | <1 Å % | <2 Å % | <2 Å 且 PB % | PB % | <5 Å % | 中位数 | 均值 | P75 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Orig | Random-1 | 427 | 28.04 | 54.44 | 32.94 | 50.47 | 80.84 | 1.671 | 2.793 | 3.939 |
| Unified | Random-1 | 427 | 3.74 | 8.88 | 6.31 | 50.00 | 45.33 | 5.268 | 5.608 | 7.230 |
| Ctrl | Random-1 | 427 | 4.44 | 14.72 | 7.71 | 46.73 | 54.44 | 4.641 | 4.975 | 6.819 |
| U1 | Random-1 | 427 | 6.31 | 16.36 | 10.05 | 49.77 | 60.51 | 4.247 | 4.701 | 6.501 |
| Orig | Top-1 | 427 | 34.58 | 62.15 | 45.56 | 61.68 | 83.18 | 1.359 | 2.499 | 3.077 |
| Unified | Top-1 | 427 | 4.67 | 12.38 | 8.18 | 59.11 | 49.77 | 5.000 | 5.259 | 6.910 |
| Orig | Oracle-5 | 427 | 50.47 | 74.53 | 53.50 | 62.15 | 90.89 | 0.962 | 1.696 | 2.042 |
| Unified | Oracle-5 | 427 | 6.78 | 19.16 | 12.38 | 53.97 | 67.06 | 4.024 | 4.223 | 5.586 |

五样本 Top-1 下，Unified 和 Orig 的联合成功率分别为 8.18% 和 45.56%。即使用真实 RMSD 选择，Unified 也只在 82 例中采到命中姿态，低于原版单样本的 233 例。单靠改进排序无法弥合差距。

## 成对差异

差值为前者减后者，单位为百分点。复合物级配对 Bootstrap 重采样 2,000 次，种子 642011。McNemar 双侧精确检验基于不一致对，未校正多重比较。

| 口径 | 前者 | 后者 | 指标 | 差值 | 95% CI | 仅前者成功 | 仅后者成功 | p |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random-1 | Unified | Orig | <2 Å | -45.56 | [-50.23, -40.65] | 2 | 197 | 4.95e-56 |
| Random-1 | Unified | Orig | <2 Å 且 PB | -26.64 | [-31.07, -22.20] | 5 | 119 | 2.21e-29 |
| Random-1 | Unified | Orig | PB | -0.47 | [-6.07, +5.37] | 76 | 78 | 0.936 |
| Random-1 | Unified | Ctrl | <2 Å | -5.84 | [-8.41, -3.74] | 1 | 26 | 4.17e-07 |
| Random-1 | Unified | Ctrl | <2 Å 且 PB | -1.40 | [-3.27, +0.23] | 4 | 10 | 0.18 |
| Random-1 | Unified | Ctrl | PB | +3.27 | [-0.93, +7.24] | 49 | 35 | 0.156 |
| Random-1 | Ctrl | Orig | <2 Å | -39.72 | [-44.39, -34.81] | 5 | 175 | 2e-45 |
| Random-1 | Ctrl | Orig | <2 Å 且 PB | -25.23 | [-29.67, -20.79] | 6 | 114 | 5.8e-27 |
| Random-1 | Ctrl | Orig | PB | -3.74 | [-9.11, +2.10] | 68 | 84 | 0.224 |
| Top-1 | Unified | Orig | <2 Å | -49.77 | [-54.91, -44.63] | 7 | 220 | 5.37e-56 |
| Top-1 | Unified | Orig | <2 Å 且 PB | -37.38 | [-42.52, -32.71] | 9 | 169 | 2.22e-39 |
| Top-1 | Unified | Orig | PB | -2.57 | [-8.41, +3.27] | 72 | 83 | 0.422 |
| Oracle-5 | Unified | Orig | <2 Å | -55.37 | [-60.51, -50.47] | 7 | 244 | 6.51e-63 |
| Oracle-5 | Unified | Orig | <2 Å 且 PB | -41.12 | [-46.26, -35.98] | 12 | 188 | 8.11e-42 |
| Oracle-5 | Unified | Orig | PB | -8.18 | [-14.02, -2.10] | 71 | 106 | 0.0104 |

## 定义与预检

本地 428 个目录共 1,712 个原始文件。按字典序等距取 10 例，采用 SigmaDock 的多姿态 SDF 随机选取逻辑，固定种子 0 确定同一参考姿态与口袋。口袋按 5 Å 整残基裁剪，距离噪声 0.5 Å，中心截断 6 Å，中心噪声 0.25 Å，蛋白坐标扰动 0.02 Å。配体只保留化学拓扑和立体标签，清空构象后用 ETKDGv3 与 MMFF 生成起始构象。采用 canonical 碎片化及原生随机平移与旋转先验。

预检中，生成构象与晶体坐标直接比较的最小 RMSD 为 25.57 Å（未做刚体对齐）。代码另断言清除构象后配体构象数为零，并核对入图坐标与 ETKDG 结果一致。参考配体仅用于提取拓扑、定义标准口袋和审计。

四份权重均通过 SHA256 校验，在同一 SigmaDockDenoiser 中严格加载 EquiformerV2 主干。Orig 取原版 EMA，Unified 取 M2.5。经逐字节核对，M2.5 与 M2.6 主干的 2,996 个状态条目均一致，其中包含 948 个参数张量（14,979,441 个参数）。相同复合物、种子在各模型间共享输入图和先验。使用 FP32 确定性推理，关闭 TF32，无微调或外力修正。

本机上游 scripts/sample.py 与 conf/sampling/base.yaml 默认单种子、25 个时间点，后处理配置为 GNINA/Vinardo 和 redock，未指定唯一的跨种子排序规则。本次沿用原生采样器的 EDM 网格，按评测要求设 41 个时间点、40 次 Euler 更新，ρ=3，终点 0.005，噪声尺度 0。预检另测 M2_OPEN_BASE 的 17 步三次幂网格，噪声从 0.1 二次衰减。

| 模型 | 更新步数 | 命中数/10 | <3 Å 数/10 | 中位 RMSD (Å) | 秒/例 |
|:---|---:|---:|---:|---:|---:|
| Orig | 40 | 8 | 8 | 1.046 | 7.003 |
| Orig | 17 | 8 | 8 | 1.064 | 2.898 |
| Unified | 40 | 2 | 4 | 3.374 | 6.784 |
| Unified | 17 | 2 | 3 | 3.471 | 2.930 |

两种网格下 Unified 的预检命中数相同，17 步的中位 RMSD 略高，故全量采用 40 步。按三卡各一进程的预检时间估算，三模型各五样本约需 249.8 分钟。先完成四模型单样本，再对原版和统一模型补齐种子 1 至 4。

Top-1 使用自定义无参考接触评分。取每个配体重原子到最近受体重原子的距离 d（Å），排除水。对 exp(−((d−3.7)/1.2)²) − 4 max(0,2.7−d)² 取平均，选分数最高者，平分时选较小种子。评分函数只读取预测与受体，不读取参考配体、RMSD 或 PB 结果。

PoseBusters 0.6.5 的 redock 配置实际给出 27 项加载、身份、化学和几何检查及 1 项 RMSD 判定。PB-Valid 要求前 27 项均通过，缺失计作未通过。采用 full_report 的对称性校正重原子 RMSD，保留受体坐标系。主表严格小于 2 Å，官方布尔列采用 ≤2 Å。

独立 CPU 复核覆盖 2,135 份输入图、5,124 个评分和 5,144 个完整 redock 结果（含 20 个额外的 17 步预检预测）。重放的 RMSD 和全部布尔判定均与缓存一致。

## 逐项失败数

Unified 单样本最常见的失败为距蛋白过近（114 例）和距有机辅因子过近（71 例）。蛋白体积重叠、内部能量、四面体手性分别失败 28、24、30 例。同一预测可能同时失败多项，末行 RMSD 单列，不计入 PB-Valid。

Random-1 各格为明确失败数 / 缺失数，未处理样本另计。

| 检查 | Orig | Unified | Ctrl | U1 |
|:---|---:|---:|---:|---:|
| mol_pred_loaded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| mol_true_loaded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| mol_cond_loaded | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| sanitization | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| inchi_convertible | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| all_atoms_connected | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| no_radicals | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| molecular_formula | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| molecular_bonds | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| double_bond_stereochemistry | 1 / 0 | 1 / 0 | 0 / 0 | 1 / 0 |
| tetrahedral_chirality | 33 / 0 | 30 / 0 | 33 / 0 | 35 / 0 |
| bond_lengths | 56 / 0 | 44 / 0 | 66 / 0 | 65 / 0 |
| bond_angles | 44 / 0 | 35 / 0 | 34 / 0 | 39 / 0 |
| internal_steric_clash | 45 / 0 | 46 / 0 | 57 / 0 | 57 / 0 |
| aromatic_ring_flatness | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| non-aromatic_ring_non-flatness | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| double_bond_flatness | 1 / 0 | 1 / 0 | 1 / 0 | 1 / 0 |
| internal_energy | 23 / 0 | 24 / 0 | 31 / 0 | 27 / 0 |
| protein-ligand_maximum_distance | 0 / 0 | 1 / 0 | 1 / 0 | 0 / 0 |
| minimum_distance_to_protein | 116 / 0 | 114 / 0 | 90 / 0 | 77 / 0 |
| minimum_distance_to_organic_cofactors | 39 / 0 | 71 / 0 | 72 / 0 | 62 / 0 |
| minimum_distance_to_inorganic_cofactors | 12 / 0 | 14 / 0 | 13 / 0 | 8 / 0 |
| minimum_distance_to_waters | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| volume_overlap_with_protein | 10 / 0 | 28 / 0 | 18 / 0 | 11 / 0 |
| volume_overlap_with_organic_cofactors | 8 / 0 | 38 / 0 | 38 / 0 | 35 / 0 |
| volume_overlap_with_inorganic_cofactors | 1 / 0 | 5 / 0 | 1 / 0 | 2 / 0 |
| volume_overlap_with_waters | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| rmsd_≤_2å | 194 / 0 | 389 / 0 | 364 / 0 | 357 / 0 |

Top-1 各格为明确失败数 / 缺失数，未处理样本另计。

| 检查 | Orig | Unified |
|:---|---:|---:|
| mol_pred_loaded | 0 / 0 | 0 / 0 |
| mol_true_loaded | 0 / 0 | 0 / 0 |
| mol_cond_loaded | 0 / 0 | 0 / 0 |
| sanitization | 0 / 0 | 0 / 0 |
| inchi_convertible | 0 / 0 | 0 / 0 |
| all_atoms_connected | 0 / 0 | 0 / 0 |
| no_radicals | 0 / 0 | 0 / 0 |
| molecular_formula | 0 / 0 | 0 / 0 |
| molecular_bonds | 0 / 0 | 0 / 0 |
| double_bond_stereochemistry | 2 / 0 | 1 / 0 |
| tetrahedral_chirality | 24 / 0 | 29 / 0 |
| bond_lengths | 47 / 0 | 48 / 0 |
| bond_angles | 46 / 0 | 26 / 0 |
| internal_steric_clash | 62 / 0 | 48 / 0 |
| aromatic_ring_flatness | 0 / 0 | 0 / 0 |
| non-aromatic_ring_non-flatness | 1 / 0 | 1 / 0 |
| double_bond_flatness | 2 / 0 | 1 / 0 |
| internal_energy | 30 / 0 | 25 / 0 |
| protein-ligand_maximum_distance | 0 / 0 | 0 / 0 |
| minimum_distance_to_protein | 53 / 0 | 63 / 0 |
| minimum_distance_to_organic_cofactors | 23 / 0 | 58 / 0 |
| minimum_distance_to_inorganic_cofactors | 4 / 0 | 8 / 0 |
| minimum_distance_to_waters | 0 / 0 | 0 / 0 |
| volume_overlap_with_protein | 1 / 0 | 15 / 0 |
| volume_overlap_with_organic_cofactors | 4 / 0 | 29 / 0 |
| volume_overlap_with_inorganic_cofactors | 1 / 0 | 3 / 0 |
| volume_overlap_with_waters | 0 / 0 | 0 / 0 |
| rmsd_≤_2å | 161 / 0 | 374 / 0 |

Oracle-5 各格为明确失败数 / 缺失数，未处理样本另计。

| 检查 | Orig | Unified |
|:---|---:|---:|
| mol_pred_loaded | 0 / 0 | 0 / 0 |
| mol_true_loaded | 0 / 0 | 0 / 0 |
| mol_cond_loaded | 0 / 0 | 0 / 0 |
| sanitization | 0 / 0 | 0 / 0 |
| inchi_convertible | 0 / 0 | 0 / 0 |
| all_atoms_connected | 0 / 0 | 0 / 0 |
| no_radicals | 0 / 0 | 0 / 0 |
| molecular_formula | 0 / 0 | 0 / 0 |
| molecular_bonds | 0 / 0 | 0 / 0 |
| double_bond_stereochemistry | 1 / 0 | 0 / 0 |
| tetrahedral_chirality | 18 / 0 | 30 / 0 |
| bond_lengths | 43 / 0 | 43 / 0 |
| bond_angles | 35 / 0 | 22 / 0 |
| internal_steric_clash | 31 / 0 | 34 / 0 |
| aromatic_ring_flatness | 0 / 0 | 0 / 0 |
| non-aromatic_ring_non-flatness | 1 / 0 | 1 / 0 |
| double_bond_flatness | 2 / 0 | 0 / 0 |
| internal_energy | 12 / 0 | 12 / 0 |
| protein-ligand_maximum_distance | 0 / 0 | 0 / 0 |
| minimum_distance_to_protein | 84 / 0 | 95 / 0 |
| minimum_distance_to_organic_cofactors | 30 / 0 | 73 / 0 |
| minimum_distance_to_inorganic_cofactors | 9 / 0 | 15 / 0 |
| minimum_distance_to_waters | 0 / 0 | 0 / 0 |
| volume_overlap_with_protein | 5 / 0 | 21 / 0 |
| volume_overlap_with_organic_cofactors | 8 / 0 | 38 / 0 |
| volume_overlap_with_inorganic_cofactors | 1 / 0 | 5 / 0 |
| volume_overlap_with_waters | 0 / 0 | 0 / 0 |
| rmsd_≤_2å | 108 / 0 | 345 / 0 |

## 柔性分层

Unified 单样本在 1–3、4–6、7+ 片段组分别命中 16/155、21/196、1/76，7+ 片段组联合成功 0/76。多片段组绝对表现最低，但与 Orig 相比，4–6 片段组少命中 98 例，贡献了最大的命中数差距。

各层比例以该层例数为分母。四模型单样本共用种子 0 的分组。有 42 个复合物在不同种子下片段数变化，五样本按选中姿态的片段数分组，组成员可能不同。NA 为建图失败，无法分层。

| 模型 | 口径 | 分层 | 区间 | 例数 | <2 Å % | PB % | 联合 % | 中位 RMSD |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Orig | Random-1 | 片段 | 1-3 | 155 | 52.90 | 63.23 | 38.06 | 1.670 |
| Orig | Random-1 | 片段 | 4-6 | 196 | 60.71 | 48.47 | 35.20 | 1.512 |
| Orig | Random-1 | 片段 | 7+ | 76 | 42.11 | 30.26 | 17.11 | 2.631 |
| Orig | Random-1 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Orig | Random-1 | 可旋转键 | 0-3 | 145 | 51.03 | 66.21 | 39.31 | 1.890 |
| Orig | Random-1 | 可旋转键 | 4-6 | 148 | 58.78 | 50.00 | 34.46 | 1.541 |
| Orig | Random-1 | 可旋转键 | 7+ | 134 | 53.73 | 34.33 | 24.63 | 1.860 |
| Orig | Random-1 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Orig | Top-1 | 片段 | 1-3 | 156 | 66.67 | 72.44 | 55.13 | 1.121 |
| Orig | Top-1 | 片段 | 4-6 | 195 | 66.15 | 63.08 | 47.18 | 1.322 |
| Orig | Top-1 | 片段 | 7+ | 76 | 43.42 | 36.84 | 22.37 | 2.412 |
| Orig | Top-1 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Orig | Top-1 | 可旋转键 | 0-3 | 145 | 64.14 | 73.10 | 55.17 | 1.201 |
| Orig | Top-1 | 可旋转键 | 4-6 | 148 | 62.16 | 66.22 | 47.30 | 1.285 |
| Orig | Top-1 | 可旋转键 | 7+ | 134 | 60.45 | 44.78 | 33.58 | 1.584 |
| Orig | Top-1 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Orig | Oracle-5 | 片段 | 1-3 | 155 | 73.55 | 70.97 | 58.71 | 0.806 |
| Orig | Oracle-5 | 片段 | 4-6 | 196 | 80.61 | 63.78 | 57.65 | 0.905 |
| Orig | Oracle-5 | 片段 | 7+ | 76 | 61.84 | 40.79 | 32.89 | 1.355 |
| Orig | Oracle-5 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Orig | Oracle-5 | 可旋转键 | 0-3 | 145 | 73.10 | 72.41 | 59.31 | 0.856 |
| Orig | Oracle-5 | 可旋转键 | 4-6 | 148 | 78.38 | 64.19 | 58.78 | 0.854 |
| Orig | Oracle-5 | 可旋转键 | 7+ | 134 | 72.39 | 49.25 | 41.79 | 1.143 |
| Orig | Oracle-5 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Unified | Random-1 | 片段 | 1-3 | 155 | 10.32 | 56.13 | 7.10 | 4.186 |
| Unified | Random-1 | 片段 | 4-6 | 196 | 10.71 | 50.51 | 8.16 | 5.671 |
| Unified | Random-1 | 片段 | 7+ | 76 | 1.32 | 36.84 | 0.00 | 7.954 |
| Unified | Random-1 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Unified | Random-1 | 可旋转键 | 0-3 | 145 | 8.97 | 56.55 | 6.90 | 4.428 |
| Unified | Random-1 | 可旋转键 | 4-6 | 148 | 11.49 | 54.05 | 7.43 | 5.415 |
| Unified | Random-1 | 可旋转键 | 7+ | 134 | 5.97 | 38.81 | 4.48 | 6.698 |
| Unified | Random-1 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Unified | Top-1 | 片段 | 1-3 | 156 | 16.03 | 64.74 | 10.90 | 4.110 |
| Unified | Top-1 | 片段 | 4-6 | 195 | 13.85 | 61.54 | 9.23 | 5.150 |
| Unified | Top-1 | 片段 | 7+ | 76 | 1.32 | 42.11 | 0.00 | 7.673 |
| Unified | Top-1 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Unified | Top-1 | 可旋转键 | 0-3 | 145 | 13.10 | 65.52 | 10.34 | 4.233 |
| Unified | Top-1 | 可旋转键 | 4-6 | 148 | 16.22 | 66.22 | 10.14 | 4.993 |
| Unified | Top-1 | 可旋转键 | 7+ | 134 | 7.46 | 44.78 | 3.73 | 6.114 |
| Unified | Top-1 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Unified | Oracle-5 | 片段 | 1-3 | 155 | 25.16 | 62.58 | 18.06 | 3.169 |
| Unified | Oracle-5 | 片段 | 4-6 | 196 | 20.41 | 53.06 | 12.76 | 4.115 |
| Unified | Oracle-5 | 片段 | 7+ | 76 | 3.95 | 39.47 | 0.00 | 5.856 |
| Unified | Oracle-5 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Unified | Oracle-5 | 可旋转键 | 0-3 | 145 | 20.69 | 61.38 | 16.55 | 3.345 |
| Unified | Oracle-5 | 可旋转键 | 4-6 | 148 | 23.65 | 60.14 | 15.54 | 3.939 |
| Unified | Oracle-5 | 可旋转键 | 7+ | 134 | 12.69 | 39.55 | 4.48 | 4.940 |
| Unified | Oracle-5 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Ctrl | Random-1 | 片段 | 1-3 | 155 | 14.84 | 56.13 | 8.39 | 3.824 |
| Ctrl | Random-1 | 片段 | 4-6 | 196 | 17.86 | 46.94 | 9.69 | 4.956 |
| Ctrl | Random-1 | 片段 | 7+ | 76 | 6.58 | 27.63 | 1.32 | 6.511 |
| Ctrl | Random-1 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| Ctrl | Random-1 | 可旋转键 | 0-3 | 145 | 13.79 | 56.55 | 8.28 | 4.004 |
| Ctrl | Random-1 | 可旋转键 | 4-6 | 148 | 18.24 | 50.68 | 9.46 | 4.818 |
| Ctrl | Random-1 | 可旋转键 | 7+ | 134 | 11.94 | 32.09 | 5.22 | 5.476 |
| Ctrl | Random-1 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| U1 | Random-1 | 片段 | 1-3 | 155 | 17.42 | 61.29 | 13.55 | 3.471 |
| U1 | Random-1 | 片段 | 4-6 | 196 | 19.39 | 49.49 | 10.20 | 4.495 |
| U1 | Random-1 | 片段 | 7+ | 76 | 6.58 | 27.63 | 2.63 | 6.112 |
| U1 | Random-1 | 片段 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |
| U1 | Random-1 | 可旋转键 | 0-3 | 145 | 16.55 | 60.69 | 13.79 | 3.711 |
| U1 | Random-1 | 可旋转键 | 4-6 | 148 | 18.92 | 52.70 | 10.14 | 4.453 |
| U1 | Random-1 | 可旋转键 | 7+ | 134 | 13.43 | 35.07 | 5.97 | 5.060 |
| U1 | Random-1 | 可旋转键 | NA | 1 | 0.00 | 0.00 | 0.00 | NA |

## 失败样本

| 复合物 | 环节 | 原因 | 样本数 |
|:---|---:|---:|---:|
| 7XPO_UPG | input | Missing CA of TYR A 226 in upstream pocket | 12 |

7XPO_UPG 的蛋白 A 链 TYR 226 缺 Cα，上游构造蛋白图时无法索引该残基。5 个种子均失败，涉及 4 个种子 0 预测和两个模型各 4 个追加预测。未修补原结构，所有口径均计入这 1 个失败复合物。

逐样本结果和选中标记见 [PB428_PER_COMPLEX.csv](PB428_PER_COMPLEX.csv)。[原始预检记录](PREFLIGHT_PB428.json) 保留数据路径、权重摘要、网格及逐例耗时。[汇总](SUMMARY_PB428.json) 中的预算按预检原版 40 步平均耗时 × 428 × 5 × 3 ÷ 3 张卡换算为分钟。[最终自检](FINAL_CHECKS.json) 记录复核覆盖。
