# v5 → v6 交接

封存于 2026-12-17 00:23:05 +0800。复核目录 `sigmadesign_v5/experiments/2026-12/16/v5_final_milestone_review/run_232038`，开发修复目录 `sigmadesign_v5/experiments/2026-12/16/template_mirror_bugfix/run_205327`。两份 DELIVERABLES.sha256 均全量复验通过。原模板使用零模糊补丁输出到 v6 临时目录，结果与 templates_fixed.py 和封存 patch 副本逐字节一致。v6 的 PYTHONPATH 优先加载该副本。旧 bodies.pt 只读。干净库有 3,578 个 body、19,227 个方向。

## 终版 M2_OPEN_W1_TRIG

已知片段组装，固定三个种子。physical 与 success 按轨迹统计，Pass@3 按复合物统计。运行时间按面板计，模型加载除外。

|面板|physical|success|Pass@3|耗时|
|---|---|---|---|---|
|开发|306/384 (79.69%)|282/384 (73.44%)|113/128 (88.28%)|估算 562.93 s|
|留出|579/768 (75.39%)|502/768 (65.36%)|216/256 (84.38%)|实测 1211.54 s|
|官方多片段|170/219 (77.63%)|161/219 (73.52%)|62/73 (84.93%)|实测 286.20 s|
|官方单片段|不适用|12/12 (100.00%)|4/4 (100.00%)|实测 11.11 s|
|官方双未见|30/51 (58.82%)|26/51 (50.98%)|11/17 (64.71%)|未单独计时|

官方 100 例有 73 个多片段、4 个单片段和 23 个缺库（13 缺核心、10 缺变体）。按缺库记失败的覆盖口径，Pass@3 为 66/100，success 为 173/300，支持部分实测合计 297.31 s。双未见是多片段子集，相对 C0 训练父体与去手性 Murcko 骨架定义。相对历史 OPEN_TRIG，双未见 success 同为 26/51，Pass@3 从 12/17 到 11/17。留出 256 个父体曾参与 C0 训练。未审计 SigmaDock 预训练重合。

组会可使用 presentation/SigmaDesign_v5_ZH.pptx，注明组装自检的适用范围，避免解读成活性或真实构象恢复。详见 presentation/LAB_MEETING_SUMMARY_ZH.md、SUMMARY.csv、checks/dev_summary.csv 和 PERFORMANCE.csv。

## 输入与 SHA-256

两个源码目录为按相对路径排序的 Python 文件摘要映射经 json.dumps(sort_keys=True) 后取哈希，明细见 logs/*_source.json。v4 含 sigmadesign 与 upstream/SigmaDock/src，v5 含 sigmadesign5。数据辨识使用 index.pkl 与官方 split 文件，发布库使用包含各文件摘要的 manifest。未将索引值当作整库逐字节摘要。

- `sigmadesign_v4`  
  `45c8db64b54c6e8747b5ad5a2cfaa272e4851642e514d8c19181d81956e5376b`

- `sigmadesign_v5`  
  `8b1a96827b5c88e319f79fb2a4715578ac0f9796b4ba7d694cb547d94fbaf27c`

- `sigmadesign_fragment_library/releases/r7.2-port-repaired/manifest.json`  
  `40eb3b283d92c3046a2acd885c1639eecf6a32acca5cac0dfaf2cc92351e77e3`

- `crossdocked_pocket10/index.pkl`  
  `fb8928e511a338d36e61d544bd61dd5d06ace353864b94fa65a80d2e32912b31`

- `$CROSSDOCKED_SPLIT`  
  `7ba210bc9b8a89034b8e189f26dd055141b0cbcc7aab66898d68e84140ad6e3b`

- `$SIGMADOCK_CHECKPOINT`  
  `db15427ca349e6f1e5f894bff841112c7360384886aa472667d8011307cad382`

- `sigmadesign_v5/experiments/2026-12/16/template_mirror_bugfix/run_205327/templates_fix.patch`  
  `2ac6c96f90628aea86246a26cd974a815c9e49b6e136dbc796a456ffb75f2969`

- `sigmadesign_v5/experiments/2026-12/16/template_mirror_bugfix/run_205327/code/templates_fixed.py`  
  `60fb71bd9821688f63173bc15761d02652085849431be358eaeacef2c48e2bff`

- `sigmadesign_v5/experiments/2026-12/16/v5_final_milestone_review/run_232038/bodies_clean.pt`  
  `da22528e02402e8c52acd9f60002c2aba7296ba7dc00cd898859c6c2ce500ba2`

- `sigmadesign_v5/experiments/2026-12/12/library_label_fix/runs/bodies.pt`  
  `3b4f6ec2351063f57f205adf5b98184ded4f50c1e860bc792618bb60fd8b9ab5`

- `sigmadesign_v5/experiments/2026-12/16/v5_final_milestone_review/run_232038/DELIVERABLES.sha256`  
  `53b221c88b3377367d33028b5c2b31108335dad18c7d1eacde757aa08208aa79`

- `sigmadesign_v5/experiments/2026-12/16/template_mirror_bugfix/run_205327/DELIVERABLES.sha256`  
  `d6b3cf167aab0fb2c8346a4de1d275891e251079aa54f4f65978a22e0b928cab`
