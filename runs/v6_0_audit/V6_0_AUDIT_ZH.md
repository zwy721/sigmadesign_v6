# v6-0 化学切分审计

**Gate 0 通过。** 437 个多变体环核的 2,279 个 body 全部测试，2,278 个在剥离后按标签回接、sanitize 和异构规范 SMILES 比较中通过（99.956%）。实际剥离非空的子集为 1,770/1,771（99.944%）。唯一不一致为 core 105 的羟基桥环立体异构体，已列入锁文件排除项。单类测试另排除 graph 1830、3372。训练缓存逐父体再次严格比较。全部 12,236 条模板的 22,407 个端口（12,247 个环端口锚点）与 4,255 次人工占用测试均无冲突，屏蔽了 193 次潜在重复占用。详见 GATE0.json、exceptions.csv、candidate_exceptions.csv。

## 来源与切分

发布清单的文件摘要全部核对。v4 release_templates.py 从 templates.sqlite 读取 bindings、coordinates、observations 证据和原子、端口排序，用 repairs 替换失败记录。11,974 条 measured、152 条 legacy 和 110 条 calculated 记录按 core_id 与封氢后的异构 SMILES 去重为 3,577 个 body。v5 修复别名再贡献一个非环磷体，和干净缓存的 3,578 键完全一致。合计 1,722 个身份，包含 3,332 个环 body。方向与原子下标采用干净模板副本，不重写旧缓存。

- release_graphs.py 读取 molecules.jsonl.gz 的 slots。core_atoms 是发布裸核，coordinate_atoms 包含刚性修饰，modifications 的 site、atom 为局部序号，source_atoms、source_bond 对应母图。result.core_id、condition_id、layout_id 与 state_id、shape_id 标识身份及联合条件。ports 和 links 记录跨片段边。SDF 重排通过源姿势或立体等构核验。
- release_chemistry.py 按 source_atom_indices 构造带编号端口的 stub，检查原子边界、键型和双键立体参考。未使用的端口按键级回填 H。模板行 bare_atom_indices、modifications 和从母图到模板的映射见 release_rows.csv，字段全集见 release_fields.json。
- 统计以每个 body 的首个发布记录为代表，仅计发布标注的环外刚性修饰。封端后偶然成为末端原子的骨架部分不计入。cores.csv、bodies.csv 提供完整分母。

## 修饰和边界

6,155 个环外修饰原子分布在 5,881 个环位点。甲基 1,826、羟基 1,566、双键氧 1,565、氨基 524、氯 351、氟 228。Br 和 I 均为 0。五个入选非氢类型按原子计共 4,495 个（73.03%，未扣除端口和锚点限制）。modifications.csv 是原子频次，top30.csv 按同位组合、锚点元素、杂化、手性和芳香性分层。gem-Me2 有 148 处，gem-F2 有 14 处。

- 双键氧中 1,439 个连至环碳。374/1,439（25.99%）在剥离并补两个 H 时芳香性变化或无法合法化，940 处邻接环 N，1,251 处可枚举到羟基互变体，三类并集 1,384/1,439（96.18%）。RDKit 每体枚举上限 256 并受转换次数限制，互变计数为下界。邻接环 N 是内酰胺风险筛查。carbonyl.csv 给出逐位点证据。所有 =O 均保留，包括吡啶酮、鸟嘌呤类与内酰胺的羰基。
- sp3 占 2,172/5,881 个修饰位点，其中已标手性 1,785/2,172（82.18%），单键双取代 195/2,172（8.98%）。两类可以重叠。sp3 碳有两个可替换 H 时按两个有序邻居的叉积正负方向分开编码，二维回接按重排奇偶修正局部手性。

## 锁定和静态覆盖

VOCAB_LOCK.json 固定 0 H、1 F、2 Cl、3 CH3、4 OH、5 NH2。仅开放中性环 C/N 的空闲氢位。保留多重键、带电、稀有和占用位点上的基团。类别检验排除官方测试 96 个规范父体（训练库命中 32 个），只在其余 8,733 个父体上计算。OH 为 4,916/4,920，其他四类均为 100%，见 candidate_rates.csv。

锁定后独立回放 23 个官方缺库复合物。13 个仍缺 core_id，10 个已有全部 core_id 但缺孤立变体。其中 7 个在保留特殊基团和端口限制后仍能精确匹配剥离后的环核（ID 0、3、7、8、41、72、88）。其余 6、33、45 仍有保留结构差异。该结果只反映二维静态覆盖，不保证三维拼接或预测成功。逐例见 official_23.csv。
