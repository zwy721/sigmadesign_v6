"""Assemble the Chinese diagnostic report from verified endpoints."""
from safety import *
from statistics import fmean,median
from collections import Counter
def pc(v):
    return f'{100*v:.1f}%'
def label(k):
    return {'combined':'合计','pepbench':'PepBench','linear':'线肽'}.get(k,k)
def num(x):
    if x is None:return '—'
    if x==0:return '0'
    if abs(x)<.001:return f'{x:.2e}'
    return f'{x:.3f}'
def triple(d):return ' / '.join(f'{d[k]:g}' for k in ['min','median','max'])
def gap(r):
    if not r['closure_n']:return '—'
    return num(r['closure_gap'])+' / '+num(r['closure_err'])
def table(cols,rr):
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']+
                     ['| '+' | '.join(str(c) for c in row)+' |' for row in rr])
def full(label,v):
    return [[{'pepbench':'PepBench'}.get(label,label),k.replace('_',' · '),a['n'],f"{a['rmsd_med']:.2f} / {a['rmsd_mean']:.2f}",
        f"{a['soft_n']}/{a['n']} ({pc(a['soft_rate'])})",num(a['E85']),num(a['min_protein_A']),
        num(a['CN_MAE']),num(a['omega_plane_deg']),f"{a['flips']}/{a['centers']} ({pc(a['flip_rate'])})",gap(a)]
        for k,a in v.items()]
cols=['范围','切分 · 模型','n','RMSD 中位 / 均值','软碰撞','E85','最近蛋白','ΔCN','ω 偏面 °','Cα 翻转','断口长 / 误差']
def comparison(p,k):
    x,y=p['before'][k],p['after'][k]
    if k=='soft75':return f'{x} → {y}'
    return num(x)+' → '+num(y) if x is not None else '—'
def of_table(o):
    rows=[]
    for p in o['paired']:
        b,a=p['before'],p['after']
        v=lambda k:comparison(p,k)
        rows.append([p['id'],a['aa'],v('rmsd_A'),v('soft75'),v('E85'),v('CN_MAE_A'),v('omega_plane_deg'),
                 pc(b['flip_rate'])+' → '+pc(a['flip_rate']),v('closure_mean_A'),v('closure_max_err_A'),v('ring_cuts_max_err_A')])
    return table(['样本','aa','RMSD','碰撞','E85','ΔCN','ω 偏面 °','Cα 翻转','断口距离','断口误差','全环最大误差'],rows)
def report(c,d,g,z,o,portable):
    x=read('INTEGRITY.json')
    summary=d['summary']
    dev=read('DEVICE.json')
    stress=read('STRESS.json')
    p=z['cubic17']; panel=p['combined']
    s,u=panel['B_SigmaDock'],panel['B_U1']
    ref=o['summary']['all']; b,a=ref['before'],ref['after']
    cp=o['summary']['CPSea'];ca=cp['after']
    v=g['vocabulary']['sources']
    seq=[r['id'] for r in d['rows']]
    t=g['aggregate']['combined']
    lo,hi=o['monitor'][0],o['monitor'][-1]
    nc=[r for r in d['rows'] if r['ncaa_label']]
    noncyc=[r for r in g['rows'] if not r['B']['ring_cuts']]
    lines=[]
    add=lines.append
    add('# P0｜多肽、非天然氨基酸与环肽接入诊断')
    add(f"""**工程上可接入。物理上，避墙已有迁移信号，可靠折叠和成环仍待验证。** 30 个已知复合物在策略 B 下全部通过可逆切分和原生特征检查。17 步零样本对接中，SigmaDock → U1 的软碰撞由 **{s['soft_n']}/30 降到 {u['soft_n']}/30**，未对齐重原子 RMSD 中位数由 **{s['rmsd_med']:.2f} 降到 {u['rmsd_med']:.2f} Å**，两者均无一例低于 2 Å。8 例过拟合后，中位 RMSD 从 **{b['rmsd_med']:.2f} 到 {a['rmsd_med']:.2f} Å**，其中 {ref['delta']['rmsd_A']['lower']}/8 下降。两个训练环肽中，有 {ca['closure_ok']}/2 个指定闭环边达标，{ca['ring_ok']}/2 个全部环切口同时达标。单种子和训练内回放均不足以证明泛化。""")
    add('## 1　样本与输入质量')
    inv=d['inventory']
    add(f"""只读盘点以本机目录为准。下载清单为 {inv['version']}，记录了旧的归档路径。ProtFrag 只统计文件与索引。CPSea 包中的 {inv['CPSea']['n']} 个文件均为嵌套压缩的 PDB，均有 L 肽链和 R 蛋白链。取归档顺序前 10 个，均有 10 Å 内蛋白接触。文件名含 AF 和 relaxed，按带蛋白环境的结构样本处理，不据此认定为实验结合构象。""")
    add(table(['来源','文件数','清单或顺序','最终入组'],[
        ['PepBench',inv['pepbench']['pdbs'],'all 6,105 · train 4,157 · valid 114','valid 12 条，三个长度层各 4 条'],
        ['LNR',inv['LNR']['pdbs'],'test 93，目录额外 3 条','清单内 5 条和清单外 3 条修饰肽'],
        ['ProtFrag',inv['ProtFrag']['pdbs'],'all 70,498','0'],
        ['CPSea',inv['CPSea']['n'],'.pdb.gz，未见 SDF 或 MOL2','前 10 条，共 4 条头尾、6 条侧链内酰胺']]))
    add(f"""种子 {c['seed']}。PepBench 的 4–6、7–10、11–15 aa 三层优先覆盖不同长度与完整重原子。LNR 清单内的肽链无明确 NCAA 残基名。补查未列入清单的 3 个结构时，发现下表中的修饰，于 LNR 对接及训练前替换了三条候选。全部入组均按来源和化学信息确定。仅有 {len(read('RESUME.json')['reused_pepbench']) if (R/'RESUME.json').exists() else 0} 条已完成的 PepBench 轨迹经张量、几何、种子和模型一致性检查后复用。最终只有 30 条进入对接。LNR 的 6seo 有 16 aa，作为封端特例保留，过拟合的长度为 4–15 aa。""")
    add(table(['LNR','受体 / 肽链','aa','保留的特殊残基','依据'],[[r['id'],' / '.join(r['chains']),r['aa'],
        ', '.join(f'{k} × {n}' for k,n in Counter(r['sequence']).items() if k in ('M3L','SEP','HYP')),
        {'3ask':'MODRES 与 LINK，侧链三甲基赖氨酸','3v7d':'MODRES 与 LINK，磷酸丝氨酸','5gr9':'HETATM 与 LINK，羟脯氨酸'}[r['id']]] for r in nc]))
    add(f"""- RDKit {c['rdkit']}。首模型、空白或 A 交替构象，仅使用观测重原子。肽与口袋原始读入各 30/30 通过 SanitizeMol，重原子坐标误差 0 Å。用 CONECT 和残基模板核查成键，补全羰基键级，M3L 季铵取 +1，SEP 磷酸基取 −2。从 3D 补充未指定的手性标签，保留已有 ChiralTag。仅在词表匹配副本上封氢。
- {summary['aa']} 个残基中，NCAA 为 {summary['ncaa_label']} 个（{pc(summary['ncaa_label']/summary['aa'])}）。M3L 是侧链修饰，NME 是末端封端，尚无明确的主链 N-甲基化残基验证。共 {summary['amides']} 条酰胺 C–N，其中 {summary['backbone_CN']} 条连接两个主链残基。二硫键 2 条，头尾酰胺 4 条，侧链内酰胺 6 条。输入环共价闭合 12/12，CPSea 的 10 个成环键均经 CONECT 核对。
- 按 N、羰基 C、Cβ 相对于 Cα 的有向体积，{summary['L']} 个 L 样、{summary['D']} 个 D 样，其余为甘氨酸。3brh 的 TYR394、THR395、ALA396 为 D 样几何，原文件有角度异常记录，TYR394 缺 OH，不能据此确认化学 D 残基。未补侧链或 OXT。5gr9 的 OE2 与 OXT 带原始 O1+ 标记，保留并单列，可能影响电荷和词表结果。
- 受体取任一重原子距肽 ≤10 Å 的完整标准蛋白残基，排除溶剂与游离离子。图中实体 5 的真实蛋白 Cα 计一次，Cα 连边截断 15 Å。严格球内原子数另见 DATA_AUDIT.json。原子维度 {d['dims']['atom_feature_dims']}，键维度 {d['dims']['edge_feature_dims']}。逐原子、逐键及两类完整图均无越界，特征合法不代表电荷与质子化状态已校准。""")
    add('## 2　切分、可逆性与词表')
    add("""A 直接调用 SigmaDataset.fragment_and_annotate 的 canonical 分支，保留上游的大扭转数随机最小切分逻辑，逐例固定种子。B 仅更换切键选择，沿用原生端口、虚节点和张量构图。主链限可旋转的 φ、ψ，侧链按原生扭转候选切分，保留共轭酰胺和小环。仅放行最小所在环 ≥8 的柔性非共轭单键。用片段图生成树之外的边记录独立闭环断口，优先选原缝或邻接边。""")
    add(table(['来源','配体重原子','口袋重原子','A 片段','B 片段','B 静态有向边'],[[label(src),triple(h['N_lig']),triple(h['N_prot']),
         triple(h['A']['n_frag']),triple(h['B']['n_frag']),triple(h['B']['graph_edges'])] for src,h in g['aggregate'].items()]))
    add(f"""各栏为最小 / 中位 / 最大。A 在 CPSea 的 10/10 例中把大环骨架留在一个刚体内，整条配体只有一个片段的为 0/10，仍能切侧链。A 切断 {t['A']['backbone_CN_cut']}/{summary['backbone_CN']} 条主链酰胺键，在 {len(noncyc)} 条无大环肽中有 {sum(r['A']['backbone_CN_cut']>0 for r in noncyc)} 条发生这种切断。B 切断 0/{summary['amides']} 条酰胺键，12/12 个大环可打开。Cα 的方向端口完整 {x['all_ca']}/293，酰胺平面两端的 Cα 或方向尖端完整 {x['all_planes']}/288。真实相邻 Cα 仍可分属不同刚体，终点 ω 需另验。""")
    rr=[r['B']['roundtrip'] for r in g['rows']]
    add(f"""**重建往返。** 按局部模板与刚体 (T, R) 重建，最大重原子误差 {max(r['max_A'] for r in rr):.2e} Å。另用 SigmaDock 原生变换对每个片段施加独立 SE(3) 变换后求逆，FP32 世界坐标最大误差 {x['native_max_A']:.2e} Å，全环切口键长最大误差 {x['native_max_ring_err_A']:.2e} Å，Cα 翻转 0/293。ω 最大数值漂移为 {x['native_max_omega_deg']:.2e}°，同一代数的 FP64 复核为 {max(r['fp64_omega_deg'] for r in x['rows']):.2e}°。详见 INTEGRITY.json。""")
    add('### 2.1　2,183 片段库覆盖')
    def coverage(r):
        return f"{r['hits']}/{r['n']} ({pc(r['coverage'])})"
    add(table(['来源','范围','去立体','含立体','含立体唯一命中','缺失类型'],[
        [label(src),{'all':'全部','side':'纯侧链'}[sel],coverage(st['nonisomeric']),coverage(st['isomeric']),
         f"{st['isomeric']['unique_hits']}/{st['isomeric']['unique']}",st['isomeric']['missing_types']]
        for src,grp in v.items() for sel,st in grp.items()]))
    add("""从 2,184 个几何库条目中按现有词表规则排除 920/C1CCCCCCCCC1，核对 2,183 行和重原子数分布。按封氢后规范 SMILES 统计，纯侧链不含主链原子和端帽。下表列出所有含立体缺失项，少于 20 项。去立体时羟脯氨酸对应 O=CN1CCC(O)C1。""")
    add(table(['缺失 SMILES','全片段次数','纯侧链次数'],[[chr(96)+sm+chr(96),n,dict(v['combined']['side']['isomeric']['top20']).get(sm,0)] for sm,n in v['combined']['all']['isomeric']['top20']]))
    add(f"""若只看本次封氢 SMILES，补 {v['combined']['all']['isomeric']['missing_types']} 种即可覆盖所有观测类型。其中 O=C[OH2+] 来自 5gr9 的异常源电荷，应先核实。封氢产生的含磷形式也需按真实端口复核。已命中片段均可找到连接数相同的端口模式。单碳 C 占 {x['fragment_counts']['C']}/1,170，独立封氢会消去部分立体区别。上述匹配只检验化学图与连接数，未证明立体端口方向及成树组合都可用。""")
    add('### 2.2　单卡压力测试')
    add(f"""物理 GPU {dev['physical']}，{dev['name']}，独占锁与运行时 UUID 已核对。单进程 FP32，关闭 TF32 和 AMP，使用确定性算法。U1 主干参与梯度的全部 948 个参数张量均有限，无 OOM。每例热身 1 次，再同步测 3 次。峰值为 PyTorch 已分配显存，耗时为中位数，包含原生分数与碰撞损失，未计优化器更新。""")
    add(table(['15 aa 样本','B 片段','配体 / 口袋','前向峰值 GiB','前反向峰值 GiB','前向 ms','反向 ms','合计 ms'],[[r['id'],g['rows'][seq.index(r['id'])]['B']['n_frag'],f"{r['N_lig']} / {r['N_prot']}",
        f"{max(v['forward_GiB'] for v in r['measurements']):.2f}",f"{r['peak_GiB']:.2f}",
        *[f"{median(m[f] for m in r['measurements']):.1f}" for f in ['forward_ms','backward_ms','step_ms']]] for r in stress]))
    add('## 3　零样本 Mode 1')
    add("""每例只用一颗固定种子。原版为 SigmaDock EMA，对照为 U1 的原生力输出。两者均在纯蛋白参考系内从随机先验开始，使用同一构图和扩散代码，不加 A3，不训练。已知口袋和参考片段内部几何由输入复合物给定。因此这是一项局部重对接诊断。A、B 刚体数量不同，配对使用同一整数种子，各刚体初态不会逐项相同。

距离单位均为 Å。RMSD 按世界坐标同序重原子直接计算，不做刚体拟合。任意蛋白–肽重原子距离小于 0.75 倍 Bondi 半径和即记该例碰撞。E85 为 0.85 倍半径和下正重叠量平方总和，单位 Å²。最近蛋白为各例最小重原子距离的均值。ΔCN 是相对来源结构的主链 C–N 键长绝对偏差，ω 为实际四个主链重原子二面角距最近 0° 或 180° 的角度。除 RMSD、计数和按可判中心合并的翻转率外，按复合物平均。断口仅计算实际切环样本，误差相对相同边的输入键长。""")
    add('### 3.1　17 步三次幂时间网格')
    add(table(cols,full('全部',panel)))
    add(table(cols,sum([full(src,p[src]) for src in ('pepbench','LNR','CPSea')],[])))
    pairs=z['paired_U1_minus_SigmaDock']['B']
    c0,c1=p['CPSea']['B_SigmaDock'],p['CPSea']['B_U1']
    add(f"""策略 B 下 U1 在 {pairs['rmsd_A']['lower']}/30 个配对上降低 RMSD，{pairs['E85']['lower']}/30 个配对上降低 E85。软碰撞少也可能因为肽偏离口袋，需与 RMSD 和最近距离一起解释。仅比较两个既有检查点无法把变化单独归因于 Bondi 项。B 的 C–N 误差很小，同时仍可见 ω 偏面和 Cα 翻转。断键两侧的真实原子独立运动，局部方向尖端不保证相邻刚体在扩散后准确对接。

CPSea 的指定断口误差 <0.2 Å，SigmaDock 为 {c0['closure_ok']}/10，U1 为 {c1['closure_ok']}/10。若要求环上每条被切边都 <0.2 Å，则分别为 {c0['ring_ok']}/10 和 {c1['ring_ok']}/10。原始成环酰胺键留在刚体内，不能用它单独判定大环已闭合。""")
    add('### 3.2　相同 6 例的网格对照')
    add('固定 '+ '、'.join(c['grid6'])+'。17 步沿用 M2_OPEN_BASE，40 步时间线性等分，两者端点一致，随机噪声幅度按步序从 0.10 二次衰减到 0。步数和时间网格同时改变，不能分离二者效应。')
    add(table(cols,full('17 步',z['grid6']['cubic17'])+full('40 步',z['grid6']['linear40'])))
    add('这 6 例的 4 个组合在 40 步下中位 RMSD 均更大。样本量和种子数不足以建立通用步数结论。')
    add('## 4　8 例过拟合与同种子回放')
    add(f"""从只读 U1 新建内存副本，解冻 EquiformerV2 主干与原生力块，离散头不参与。策略 B，AdamW，学习率 5×10⁻⁵，权重衰减 0.01，梯度裁剪 1.0，微批 2，600 步，每例出现 150 次。原生平移和旋转分数损失权重为 2 与 0.5。t ≤0.25 时加入 0.90 倍 Bondi 的蛋白–肽和肽内拓扑间隔 ≥3 的重叠平方项，沿用 U1 权重 {c['bondi_weight']:.6f}。未加入额外闭环损失或几何修复。CPSea 均带蛋白，未触发无受体 300 步分支。训练峰值 {o['peak_GiB']:.2f} GiB。

Step 0 复用逐例 U1-B 17 步结果。Step 600 用 EMA 0.99 覆盖内存副本后，按完全相同的种子和网格重放。固定噪声目标从 {lo['objective']:.3f} 到 {hi['objective']:.3f}，其中原生项从 {lo['native']:.3f} 到 {hi['native']:.3f}。前后各 50 步的训练损失均值为 {o['first50_mean_loss']:.3f} 和 {o['last50_mean_loss']:.3f}。训练曲线中间点来自在线权重，终点使用 EMA。所有数据均来自这 8 例，未做选模。""")
    add('![P0 训练损失、固定噪声目标与同种子 RMSD](CURVES_OVERFIT.svg)')
    add('下表逐项为第 0 步 → 第 600 步。碰撞一栏用 0 或 1 记录单条轨迹，横线表示没有该类断口。')
    add(of_table(o))
    add(table(cols,full('8 例',{'Step 0':b,'EMA 600':a})))
    add(table(['组别','n','RMSD 中位数','RMSD 下降','碰撞槽数','E85','Cα 翻转'],
        [[label(k),q['before']['n'],f"{q['before']['rmsd_med']:.2f} → {q['after']['rmsd_med']:.2f}",
          q['delta']['rmsd_A']['lower'],f"{q['before']['soft_n']} → {q['after']['soft_n']}",
          f"{q['before']['E85']:.3f} → {q['after']['E85']:.3f}",pc(q['before']['flip_rate'])+' → '+pc(q['after']['flip_rate'])]
        for k,q in o['summary'].items() if k!='all']))
    add('4 aa 的 1uoq 是唯一低于 2 Å 的回放样本。15 aa 的 6wmq 仍为 9.04 Å。含羟脯氨酸的 5gr9 是唯一 RMSD 上升的样本，原始氧电荷异常与预测误差之间没有因果证明。3v7d 新增一个 Cα 翻转。')
    add('两个环肽的指定闭环边在第 0 步就都已达标。检查全部环切口时，CP01 的最大键长误差从 0.205 降到 0.181 Å，但 ω 偏面增大。CP02 的最差切口从 0.620 增至 0.829 Å，并出现蛋白软碰撞。因此单边达标和 RMSD 下降不足以证明学会闭环。')
    add('## 5　复核与世界坐标案例')
    add('预先按类型固定 3 个案例，每个 SDF 包含第 0 和第 600 步两个记录。保留来源拓扑和标签元数据，未对终点进行立体修正。3D 读入软件可能依据预测坐标重判手性。')
    add(table(['样本','世界坐标 SDF','回读最大误差 Å'],[[r['id'],f"[{r['path']}]({r['path']})",f"{r['max_error_A']:.2e}"] for r in portable]))
    add(f"""U1 SHA256 为 {c['u1_sha256']}。原版 EMA SHA256 为 {c['ema_sha256']}。复算依赖同一仓库本机环境、原始结构、只读缓存和检查点。输入、种子和两套网格见 CONFIG.json，化学与切分逐例信息见 DATA_AUDIT.json、CLEAVAGE_AUDIT.json 和 INTEGRITY.json，显存和耗时见 STRESS.json，全部轨迹指标及配对差见 ZEROSHOT_DOCK.json 和 OVERFIT_PROBE.json。RESUME.json 记录这次补查名单前后的校验。""")
    add('复算顺序为 code/cpu.sh、code/gpu.sh、code/report.sh，均通过 bash 运行。使用独立的同结构本机副本，运行目录初始只含 code 和 .gitignore。例行复算直接使用最终名单，历史中断记录不参与计算。')
    add('## 6　工程判断')
    add(f"""- **切分与反传绿灯。** 本样本的主链、侧链和大环可以无损编码再重建，两个 15 aa 样本均能单卡前反向。真实预测终点还会出现断口、偏面和翻转。
- **词表有条件绿灯。** 按观察到的含立体 SMILES，PepBench 缺 {v['pepbench']['all']['isomeric']['missing_types']} 种、LNR 缺 {v['LNR']['all']['isomeric']['missing_types']} 种、CPSea 缺 {v['CPSea']['all']['isomeric']['missing_types']} 种，合并缺 {v['combined']['all']['isomeric']['missing_types']} 种。先复核电荷与端口再决定扩库，这个数字仅覆盖当前 30 例。
- **学习信号与可靠折叠分开判断。** 固定噪声目标降低 {(1-hi['objective']/lo['objective'])*100:.1f}%，8 例回放中低于 2 Å 的为 {a['below2']}/8。尚未证明底座能可靠地折叠 4–15 aa 肽、保持手性并闭合大环。完整闭环验收保持红灯。
- **下一步。** 保留片段接口，给跨刚体的真实邻接原子增加方向和键长一致性约束，再用独立受体、多个种子及全环切口指标验证。CPSea 已有蛋白环境，可另补带实验依据的蛋白–环肽复合物作外部检验。""")
    (R/'REPORT_P0_PEPTIDE_PROBE_ZH.md').write_text('\n\n'.join(lines)+'\n')
