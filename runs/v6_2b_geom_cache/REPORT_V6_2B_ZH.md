# v6-2b｜GEOM 单键端口补全与双任务缓存

**建议 v6-2c 使用方向支持度 ≥3、联合模式 ≥2 的主库。** GEOM 可训连接分子从 68,533 增至 137,260，净增 68,727。独立验证从 1,235 增至 2,409。CrossDocked（CD）训练仅增 55 对，官方两组共新增 2 棵可达参考树。本轮全程 CPU，`CUDA_VISIBLE_DEVICES=""`，训练步数为 0。静态可达只衡量参考连接能否表达。

## 端口与官方静态检查

|模板|锚点|方向|模式|单核最多方向|单核最多模式|树①|树②|最大选项数|49 例总计 / 最慢（秒）|
|---|---|---|---|---|---|---|---|---|---|
|v6-2a|4,451|17,293|19,814|924|3,760|2/6|36/42|74,429|0.646 / 0.081|
|方向 ≥2|4,805|32,886|69,054|1,813|10,668|2/6|38/42|254,307|0.972 / 0.135|
|**方向 ≥3**|4,724|29,692|66,079|1,582|10,668|2/6|38/42|203,385|0.822 / 0.068|

- 只用清洗后的 GEOM train，137,354 个全命中、全单键、各片段拟合 ≤0.35 Å 的多片段分子提供观测。2,852,678 种对齐中，M2 拒绝 91,657，另有 45,331 个替代映射超过 0.35 Å，接受 2,715,690。2,348 个片段实例没有可用映射。
- 聚类半径 0.20 Å，同一训练行内同一片段的对称副本不重复投票。主库新增 12,399 个方向、44,452 个有观测支持的模式及 1,813 个单方向投影。苯环模式 3,760 → 10,668，方向 394 → 548。2,184 个裸核条目、旧几何、原子序和旧模式全部保留，方向重编号见本地映射表。新增低于 1.60 Å 的 1–3 接触为 **0**。920 继承的 4 处仅留档，加载时隔离，启用 2,183 项。
- ① 缺库组单片段 ID 8 仅计耗时。其余 6 例中 ID 3、88 可达，0、72 仍缺边，7、41 有边但不能组成合法参考树。② 42 例中 ID 32、70 新增可达，无回退。最大选项数增至原来的 2.73 倍，总布局耗时增加 27.2%。本次逐例构图未出现耗时失控，未测完整采样或训练负载。[逐例记录](official_49_static.csv) · [逐核增长](bank_growth.csv)

## 清洗、可达与训练规模

GEOM 首构象经 RemoveHs、元素/连通性/重原子及可逆切分检查。train 243,480 行留 227,071 行（224,033 个 InChIKey-14），val 30,434 行用种子 620230 选出 4,000 个独立分子。命中 CD 官方 100 或验证 512 父体而排除的行分别为 train 14,092、val 1,773。两份留存集对两组保留集的去手性 SMILES、InChIKey-14、去手性 Murcko **12 项交集均为 0**。GEOM 测试文件未打开，仅沿用探针哈希。

GEOM 内部 train/val 的 SMILES、InChIKey-14 交集均为 0。共享 2,862 个骨架，覆盖 3,211 个验证分子，严格未见 789 个。明细存于 `geom_split_overlap.csv`。按任务过滤后修饰、连接各有 788、379 个严格未见验证分子。

|来源|静态树可达 / 全部分子行或父体|可用记录|方向 ≥2 对照|N=2–3|4–6|7+|
|---|---|---|---|---|---|---|
|GEOM train|74,425/227,071（32.78%） → 148,082/227,071（65.21%）|68,533 → 137,260|138,184|8,653 → 14,020|47,299 → 93,534|12,581 → 29,706|
|GEOM val|1,358/4,000（33.95%） → 2,612/4,000（65.30%）|1,235 → 2,409|2,426|159 → 250|847 → 1,644|229 → 515|
|CD train|7,174/7,600（94.39%） → 7,186/7,600（94.55%）|77,224 → 77,279|77,279|20,372 → 20,379|42,192 → 42,220|14,660 → 14,680|
|CD val|488/512（95.31%） → 490/512（95.70%）|5,189 → 5,197|5,197|1,470 → 1,470|2,794 → 2,794|925 → 933|

箭头表示 v6-2a → 主库。静态树统计全片段命中且多片段单键树可分配的分子，分母含单片段。可训连接还要求 2 ≤ N ≤ 12，**同一原子映射**同时满足参考树和最大拟合 RMSD ≤0.50 Å。两条件分别成立却无共同映射的 GEOM 训练/验证 58/1 行、CD 训练/验证 13/0 对已剔除。方向 ≥2 档仅多保留 GEOM 训练 924 条、验证 17 条，代价为多 3,194 个方向和 2,975 个模式。[分层统计](coverage_by_N.csv)

|缓存与划分|记录|分子行或父体|唯一骨架|N=1 / 2–3 / 4–6 / 7+|F / Cl / CH₃ / OH / NH₂|
|---|---|---|---|---|---|
|geom_deco train|226,752|226,752|81,011|1,548 / 31,555 / 149,830 / 43,819|24,413 / 39,012 / 133,584 / 15,701 / 10,325|
|geom_deco val|3,992|3,992|3,638|24 / 538 / 2,668 / 762|443 / 735 / 2,300 / 240 / 169|
|geom_linker train|137,260|137,260|46,058|0 / 14,020 / 93,534 / 29,706|16,134 / 26,889 / 80,115 / 8,506 / 5,152|
|geom_linker val|2,409|2,409|2,179|0 / 250 / 1,644 / 515|294 / 501 / 1,397 / 126 / 81|
|cd_deco_clean train|84,662|7,600|4,563|4,836 / 20,679 / 43,197 / 15,950|13,413 / 14,101 / 34,861 / 56,541 / 21,474|
|cd_deco_clean val|5,600|512|423|175 / 1,547 / 2,873 / 1,005|928 / 768 / 2,328 / 3,655 / 1,116|
|cd_linker_bare train|77,279|6,959|4,212|0 / 20,379 / 42,220 / 14,680|12,631 / 12,898 / 30,966 / 50,962 / 19,543|
|cd_linker_bare val|5,197|475|392|0 / 1,470 / 2,794 / 933|884 / 655 / 1,961 / 3,529 / 1,068|

- 修饰数按有效方向计。连接行列出对应原分子的修饰频次，连接输入图仅含片段内部键。GEOM 验证中 8 条没有开放位点，故修饰验证为 3,992 条。train 权重为 `min(1, K / 同骨架记录数)`，修饰 K=15，连接 K=5，验证等权。
- CD 复用原 7,600 / 512 父体。修饰验证按 [掩码](cd_val_masks.csv) 分为已见 266 父体（2,960 对）与严格未见 246 父体（2,640 对）。父体 1124 的 17 对仅保留观测配体用于修饰验证，已标记隔离。3 个训练父体的 5 对六配位硫无法用二价硫封端，另有 3 条 GEOM 未知核封端异常。均通过整分子可逆检查，仅入修饰库。其他排除数见 [扫描审计](SCAN_AUDIT.json)。

## 验收与下一步

已[逐条回读](DATA_UNIT_TESTS.json)  543,151 条记录，手性第 10 维非零、非有限值、占用位点标签违规、连接库含 920 均为 0。全清 ChiralTag 后建图，修饰统一用 directions_v2。连接位姿回算最大 RMSD 为 GEOM 0.499977 Å、CD 0.499564 Å。89,707 个 CD 口袋引用均可解析。另抽检 500 + 500 + 200 + 200 条，GEOM 和 CD 的布局与参考树 assign 各通过 50/50。

**v6-2c 建议** 用主库开展无口袋预训练，连接头按片段数和候选规模分批，对称等价端点共同计分。分别报告未见骨架与全验证集。CD 修饰沿用 v6-1a 全清严格未见 AP 0.7604 作为历史参照，后续单独检验迁移收益。官方 49 例继续只作静态诊断。

## 本地文件

四个 SQLite 合计 1,908,375,552 字节。主库为 `bodies_bare_geom_union.pt`。[读取与重建](REPLAY_ZH.md) · [机器可读清单](LOCAL_CACHE_MANIFEST.json) · [索引汇总](CACHE_INDEX_SUMMARY.json)

<details>
<summary>全部本地文件的绝对路径、大小与 SHA256</summary>

`aborted` 为首次遇到六配位硫时隔离的未完成数据库，仅留现场。加载器仅读取四个 `dataset` 文件。中间切分保留原始化学信息，训练使用已清除手性标签的图。

|用途|本地绝对路径|字节|SHA256|
|---|---|---|---|
|aborted|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/aborted/cd_deco_clean.incomplete_1797516000699914852`|65,183,744|`24fdbc2bc31d1b5de207db4aae23b32644c5081b9417a39ad30fa55486b8b858`|
|aborted|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/aborted/cd_linker_bare.incomplete_1797516000701056570`|96,833,536|`e05a381d82ce7bbf4e944b82d782c33f97751c9a0c7c4bf214acc0b1263e449d`|
|ablation|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/bodies_bare_geom_support2.pt`|14,380,179|`591bd860759e32d6b0c255e4a25fa27d6e2ce5ca6000043334be22aba189f4bc`|
|bank|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/bodies_bare_geom_union.pt`|13,833,937|`86a75d0b604c85e72787d279bf96d62d602cdf92655a019c27e58d6577b70b05`|
|index|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/cd_coverage.csv`|9,376,552|`02651624591d31cfb7d5e60d41be2745e2b14e08d92ec4a63b0d9b3cde66818e`|
|dataset|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/cd_deco_clean.sqlite`|237,137,920|`7b17a755da7f7e8715333a021eb96079891b03476454c31b808ceab1eead223a`|
|dataset|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/cd_linker_bare.sqlite`|344,981,504|`39e14d50dde38dc4e5f0b88389ea5892556ddff095e54489d8de9af7cc0d77df`|
|index|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/condition_ids.pkl`|925|`7e6da71aad9e4cc964f02046178899d613f6d49377c7c2abed7eb4b544dffd66`|
|index|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/geom_coverage.csv`|25,878,286|`e17f0584eb9a40e790d2527fac8a1d11602b84458f7fe5af15f3d85724e08793`|
|dataset|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/geom_deco.sqlite`|595,550,208|`58c59ba8cff3c0f2b3d9f957e24ef8cfcfbc31adb5912478a2136fd54c63203a`|
|dataset|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/geom_linker.sqlite`|730,705,920|`1997d7878ae25e67be603fcdfeec5e01d32df39937d7a9902c6fee2e29948adb`|
|index|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/geom_split_overlap.csv`|110,903|`c0ed042bc4c4726d1c230aebabd7c446ae5568217a1c37bc9719ea914dc81dd4`|
|intermediate|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/geom_train.partitions`|528,679,871|`d80fc556711e1d6b8f8ba73ecea3688e5212ac90a78179aa54c6286d67e749e1`|
|intermediate|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/geom_val.partitions`|7,503,621|`fa6caacbce098f2981e5a377c4ebf3f75957b6fdd1901ac1adb1bc68bf772f14`|
|index|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/support2_directions.pkl`|105,723|`ea029b2efeed19808db865e3b4046458f5c5a8b0ef236a1cd9602d3d5bb17e95`|
|index|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/support3_directions.pkl`|105,601|`21f42031d81d9ee2c1b735520d2862e10283cad89393f88983fde307a00cb222`|
|diagnostics|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/train_exceptions.pkl`|16,117|`f0b53ce920e393c366a1a2cb2e6e77b2428b8523582a5eca60913c6ba6003b72`|
|diagnostics|`/data2/zhouwanyao/cache/sigmadesign_v6/v6_2b_geom_cache/val_exceptions.pkl`|859|`a949d4ec05aecdee26f54a192f1b499532818743a47f20f84376d73ee9ca4abf`|

</details>
