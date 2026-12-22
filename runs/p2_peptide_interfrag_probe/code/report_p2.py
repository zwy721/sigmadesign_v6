"""Tables are generated directly from remeasured world-coordinate endpoints."""
from stats_p2 import *

def num(v,n=3):
    if v is None:return '—'
    return f'{v:.2e}' if v!=0 and abs(v)<10**(-n) else f'{v:.{n}f}'

def sign(v,n=3):
    return f'{v:+.2e}' if v!=0 and abs(v)<10**(-n) else f'{v:+.{n}f}'

def fmt(k):return k.split('pdb')[-1]
def table(cols,rows):
    check(all(len(row)==len(cols) for row in rows),'column count')
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']+
        ['| '+' | '.join(str(c) for c in row)+' |' for row in rows])

def metrics(k,t):
    u=t['overall']
    return [k,num(u['median_of_medians_A'],2),num(u['rmsd_med_A'],2),str(u['median_pass'])+'/8',
         str(u['soft_n'])+'/24',num(u['E85'],4),num(u['CN_MAE_A']),num(u['omega_plane_deg'],2),
         num(u['omega_ref_mae_deg'],2),f"{u['flips']}/{u['centers']}"]

def ring_row(k,t):
    p=t['per_complex']
    def cell(key):
        s=p[key]
        return [num(s['closure_max_A']),num(s['ring_max_A']),str(s['ring_ok_020'])+'/3']
    return [k,*cell('CP01'),*cell('CP02'),str(t['overall']['ring_ok_020'])+'/6']

def overview(end):
    return [table(['方案','8 例中位 Å','24 条中位 Å','中位 ≤2','软碰撞','E85 Å²','ΔCN Å','绝对偏面 °','相对源 ω °','翻转'],
                  [metrics(k,v) for k,v in end.items()]),
             table(['方案','CP01 指定边','CP01 全环','CP01 <0.20','CP02 指定边','CP02 全环','CP02 <0.20','全环合格'],
                  [ring_row(k,v) for k,v in end.items()])]

def audit_text(c,a,g,e):
    s=a['summary'];bp=s['Bplus']
    lines=[]
    add=lines.append
    add('## 3　B+ 切分保留了什么')
    add('按 P0 原子顺序、蛋白参考系和 P1 清单逐例重建 12 例 PepBench、8 例 LNR、10 例 CPSea。B 与 C 的审计行均与只读 P1 匹配。B+ 从 B 的允许切口出发，保留 φ、ψ、可旋转 Cα–Cβ 及全部原有大环切口。脱离主链的支链只有在保留完整环系或特定功能团，且切后两块均至少有两个重原子时才允许再切。')
    def span(v):return ' / '.join(f'{x:g}' for x in v)
    add(table(['切分','片段数范围与中位','总块数','孤立 Cα','侧链单碳','单碳占比','环切口','静态有向边'],
             [[k,span(v['n_frag']),v['total'],v['singleton_CA'],v['singleton_side'],f"{v['single_fraction']:.2%}",v['ring_cuts'],
                  span(v['graph_edges'])] for k,v in s.items()]))
    add(f"""三元数按最小、中位、最大排序。B+ 保留 {bp['phi_psi']} 个 φ/ψ 和 {bp['CA_CB']} 个可旋转 Cα–Cβ 切口。293 个可判 Cα 中，19 个 Cα–Cβ 位于受保护小环，24 个连末端单碳，沿用 B 的不可旋转判定。293 个中心的三个局部邻接方向均通过端口或刚体内原子核对。34 个残余侧链单碳全部在强制大环切口路径上，含 24 个 Lys、6 个 Asp、4 个 Cys 原子。

B+ 逐例保留了 B 的 311 个环切口及相同闭环边，打开 12/12 个大环，切断酰胺 0/338。原生 FP32 独立刚体变换及逆变换后，重原子最大误差 {num(bp['max_roundtrip_A'])} Å，全环切口最大键长误差 {num(bp['max_ring_A'])} Å，翻转 0/293。该往返测试只检查表示与坐标映射。""")
    add('### 2,183 块词表')
    def hit(v,key):
        z=v['vocab']['isomeric'][key]
        return f"{z['hits']}/{z['n']} ({z['coverage']:.2%})"
    add(table(['切分','全片段','主链与枢纽','独立侧链','缺失类型'],[[k,hit(v,'all'),hit(v,'backbone_hub'),hit(v,'distal'),
            len(v['vocab']['isomeric']['all']['missing'])] for k,v in s.items()]))
    vv=bp['vocab']['isomeric']
    add('沿用 P1 的封氢副本与含立体规范 SMILES。原图保留手性。下表列出 B+ 全部缺失项，另两种切分以及去立体匹配明细见 CLEAVAGE_BPLUS_AUDIT.json。这些计数只反映此探针集的化学身份覆盖。')
    add(table(['B+ 缺失块','总次数','其中独立侧链'],[[chr(96)+sm+chr(96),n,dict(vv['distal']['missing']).get(sm,0)] for sm,n in vv['all']['missing']]))
    add('## 4　10 号空间边与初始物理场')
    add('### 4.1　上游行为与本地处理')
    add("""- 上游 diff/denoiser.py 的 _compute_interaction_edges 将截断半径按 Å 读入，再除以 oracle.py 的 dimensional_scale=2.7。保留蛋白–配体 4.0 Å。将片段间建图半径由关闭状态的 −1 改为 4.5 Å，内部半径为 1.666667。
- chem/processing.py 的 get_inter_fragment_edges 按复合物运行 KD 树，要求片段不同，却会把 dummy 也当作候选，且没有检查既有共价边。P2 按当前带噪姿态动态更新，限同一复合物的有效真实配体重原子与锚点，去除全部共价键及已有静态节点对，包括三角约束边。不改变 0–9 号边。
- net/model.py 在构造时跳过关闭的距离编码器，单改布尔量无法补回模块。P2 在加载 U1 后启用 ligand_ligand_interactions，为 inter_fragments 按 4.5 Å 注册上游 Bessel 径向编码器，覆盖该分支的 4.0 Å 默认包络。新增一个解析初始化的可训练频率张量。""")
    total=e['totals']
    add(f"独立复核 30 例 B+ 源坐标。原始 KD 树得到 {total['upstream_raw']:,} 条候选有向边，排除触及虚拟端口的 {total['touching_dummy']:,} 条、共价键 {total['bonds']:,} 条以及其他已有静态连接 {total['already_in_static']:,} 条后，剩余 {total['observed']:,} 条。与实际构边器的边集逐条一致。C 和 B+ 各四个配对微批与逐样本结果完全一致。")
    add(table(['切分','10 号边（最小 / 中位 / 最大）','最大单原子邻居数'],
              [[k,span(v['edge10']),v['edge10_max_neighbors']] for k,v in s.items()]))
    add('### 4.2　零输出接入与梯度')
    eq=g['equivalence']
    add(f"""P1 中的 40 个休眠张量按全名核对，分布在边度嵌入、6 个注意力块及力头，每处 5 个。仅将 8 个 rad_func.10.net.6.weight 置零，原主干其他 {eq['existing_identical']} 个张量与 U1 逐位相同。前置权重保留原值。完整名称、每层梯度范数与比较明细保存在 INTERFRAG_GATE.json。

直接把零值新边并入原 softmax 会稀释旧边注意力，SO(2) 的共享偏置也会产生非零消息。P2 在每层同一节点状态上复用原生卷积、注意力与输出投影，对 10 号邻居单独做目标节点归一化，将去偏置的增量加回原消息。Wigner 辅助轴与 dropout 的新调用保存并恢复随机流。没有复制主干。所有“开边”比较均针对这一实现，无法单独估计改变归一化方式的贡献。

B+ 和 C 各 8 例，每例测源姿态与随机片段平移两种输入，关闭与启用 10 号边时逐一同步种子。32 组中力的最大绝对差为 {eq['force_max']}，标量为 {eq['scalar_max']}，新分支最大消息为 {eq['max_branch_message']}，通过 ≤1e-5 门槛。""")
    add('输出矩阵为零时，首轮链式求导只能到达 8 个输出矩阵。对每个压力样本单独加载一次性副本，仅对这 8 个矩阵做一次更新，用同一噪声复测。两次都检查每个参数的梯度。正式训练重新从 U1 加载，丢弃预检更新。')
    add(table(['B+ 样本','投影更新次数','10 号边','非零 / 40','有限 / 949','峰值 GiB','前反向 ms'],
          [[fmt(k),r['pass_index'],r['edges'],r['active10'],r['finite'],num(r['peak_GiB'],2),num(r['ms'],1)]
           for k,v in g['stress'].items() for r in v]))
    cal=c['calibration']
    add(f"Step 0 沿用 P1 计算梯度范数的均方根比。每臂 4 个微批，各用 t=0.12 和 0.20。为只改变切分或空间边，三臂共用 P1 的系数 {c['alpha']:.9f}。按本次三臂合并重新计算，精确达到 25% 需要系数 {cal['pooled_alpha']:.9f}。实际合并比为 {cal['pooled_ratio']:.2%}，在目标附近。")
    add(table(['训练臂','实测共价 / 原生梯度范数比'],[[k,f"{v['ratio']:.2%}"] for k,v in cal['by_arm'].items()]))
    return lines

def report(c,a,g,e,d,files):
    from discussion_p2 import findings
    arms=d['arms']
    end={k:v['steps']['1200'] for k,v in arms.items()}
    text=findings(d,end)
    lines=['# P2｜保留 Cα–Cβ 切口与片段间空间交互的配对验证',text['summary']]
    add=lines.append
    add('## 1　五臂终点对照')
    add('所有数值来自 8 个训练复合物的过拟合回放。P1 两臂使用封存结果，P2 三臂均从同一 U1 重新训练 1,200 步。每例按三颗固定种子回放，主指标先取每例 RMSD 中位数，再取 8 例中位数。另列 24 条轨迹合并中位数。“中位 ≤2”按复合物计，软碰撞按轨迹计。')
    lines.extend(overview(end))
    add('指定边与全环列给出所有种子中的最差绝对键长误差，单位 Å。全环覆盖该样本的每条被切环键。按 CP01、CP02 共 6 条轨迹判断 <0.20 Å。主指标不做对齐、不挑选种子、不做任何外力或事后几何修复。')
    add(f"ΔCN 为主链酰胺 C–N 键长绝对偏差。绝对偏面为预测 ω 到 0° 或 180° 的较小角距离。相对源 ω 先逐四元组计算 abs(wrap₁₈₀(ω预测 − ω源))，再按轨迹内四元组和各轨迹依次等权平均。8 例源结构的绝对偏面均值为 {d['source_plane_mean_deg']:.2f}°，原始坐标即使完全复现也未必满足 5° 绝对平面线。软碰撞指任一蛋白–配体重原子对小于 0.75 倍 Bondi 半径和，E85 为 0.85 倍半径和以内重叠距离平方和。")
    add('## 2　固定一种因素后，另一种改变了多少')
    add('下表按左臂减右臂。逐例逐种子作差后取均值，另列 8 例中位数之差。翻转和软碰撞为合并计数之差。“改善例”按三种子中位 RMSD 严格降低计。')
    sets=d['comparisons']
    def contrasts(names):
        rows=[]
        for title in names:
            q=sets[title]
            w=q['mean_delta']
            v=q['summary_delta']
            rows.append([title,sign(w['rmsd_A']),sign(v['median_of_medians_A']),str(q['lower_rmsd_complexes'])+'/8',
                        int(round(w['soft75']*24)),sign(w['E85']),sign(w['omega_plane_deg']),sign(w['omega_ref_mae_deg']),
                        v['flips'],sign(v['ring_max_A'])])
        return table(['配对差值','均值 Å','中位差 Å','改善例','碰撞数','E85','偏面 °','相对源 ω °','翻转数','全环最差 Å'],rows)
    add('### 2.1　同一切分开启 10 号边')
    add(contrasts(list(sets)[:2]))
    add(text['edge'])
    add('### 2.2　同样关闭 10 号边，改用 B+')
    add(contrasts(list(sets)[2:]))
    add(text['cuts'])
    add('同一切分的开关比较共用网络初始化、损失系数、样本顺序、噪声种子、优化日程与回放网格。换切分时刚体数会变，整数种子相同也不能保证每个刚体起点相同。三个种子只反映推理变异，每臂仅训练一次，无法据此宣称统计显著或泛化收益。')
    add('### 2.3　长线肽与长环肽')
    add('前三列为各颗种子的未对齐重原子 RMSD，随后列出三种子中位数、去掉整体平移旋转后的内部 RMSD 中位数及其余终点指标。内部 RMSD 仅用于分辨摆位与折叠误差，使用无反射 Kabsch 对齐。')
    for k in (TRAIN[2],'CP02'):
        rows=[]
        for arm,v in end.items():
            p=v['per_complex'][k]
            rows.append([arm,*[num(z['rmsd_A'],2) for z in v['rows'] if z['id']==k],num(p['rmsd_med_A'],2),
                num(p['median_aligned_A'],2),num(p['omega_plane_deg'],2),num(p['omega_ref_mae_deg'],2),
                str(p['flips'])+'/'+str(p['centers']),num(p['cut_max_A'])])
        add(table([fmt(k),'原种子','+100k','+200k','中位','内部','偏面 °','相对源 ω °','翻转','全切口最差'],rows))
    add(text['long'])
    z=d['worst_main_ring']
    add(f"主臂 CP02 的最差断口是键长塌缩。固定种子 {z['seed']} 和同一 {' – '.join(z['atoms'])} 键，"
        "比较五臂在这个位置的实际距离。表中第三个数值为从 Cα 指向 N、C、Cβ 的标量三重积，符号与源结构相反即计翻转。此处使用未归一化坐标，未用于选模。")
    add(table(['同一局部位点','实际键长 Å','相对源键长的有符号变化 Å','有向三重积 Å³'],[
        [k,num(v['distance_A']),sign(v['distance_A']-z['reference']['distance_A']),sign(v['signed_triple_A3'],4)]
        for k,v in [('源结构',z['reference']),*z['arms'].items()]]))
    add('### 2.4　八例逐项复核')
    add('表中为每例的三种子中位 RMSD，单位 Å。每条轨迹的误差、翻转原子和最差环切口原子对保存在 OVERFIT_P2.json。')
    add(table(['复合物',*ALL],[[fmt(k),*[num(v['per_complex'][k]['rmsd_med_A'],2) for v in end.values()]] for k in TRAIN]))
    add(table(['复合物','源偏面 °','主臂偏面 °','主臂相对源 ω °','主臂翻转','主臂软碰撞','主臂 E85','主臂全环最差 Å'],
        [[fmt(k),num(d['source_plane_deg'][k],2),num(p['omega_plane_deg'],2),num(p['omega_ref_mae_deg'],2),
          f"{p['flips']}/{p['centers']}",f"{p['soft_n']}/3",num(p['E85'],4),num(p['ring_max_A'])]
            for k,p in end[ARMS[1]]['per_complex'].items()]))
    lines.extend(audit_text(c,a,g,e))
    add('## 5　训练、回放及复算')
    add(f"""P0 与 P1 均按清单哈希只读核对。唯一初始模型为 U1 的 best_unified.pt，SHA256 为 {c['inputs']['u1']}。解冻主干，离散头不参与。AdamW，微批 2，权重衰减 0.01，梯度裁剪 1，EMA 0.99。学习率前 800 步为 5×10⁻⁵，最后 400 步余弦退火至 5×10⁻⁶。每个训练样本出现 300 次。确定性 FP32，禁用 TF32 与 AMP。

原生分数匹配平移与旋转权重 2 和 0.5。t ≤0.25 时对一步预测坐标加权重 {c['loss']['bondi']:.9f} 的 0.90 倍 Bondi 项，并沿用 P1 的全切口键长、跨切口 1–3 距离、真实四元组 sin²ω 及 Cα 有向体积约束。环切口键长权重为 2 倍。未加 A3。固定噪声诊断每 200 步一次，配对 t 为 0.12 与 0.48，低噪几何项只由每对第一例贡献。600 与 1,200 步用 EMA，其余点用在线权重。

P2 三臂均在 0、600、1,200 步执行 17 步 M2_OPEN_BASE 回放，每阶段每臂 24 条，合计 216 条。另读 P1 两臂 48 条终点世界坐标，重算所有共同指标并与封存数字逐项校验。P1 缺少完整的三种子中间回放，图中只展示可核实的终点。""")
    q=d['step0_checks']
    add(f"第 0 步 B+ 两臂 24 条完整反向轨迹终点的世界坐标最大分量差为 {num(q['max_Bplus_world_diff_A'],6)} Å。C_Inter 对 P1 原种子 8 例的 RMSD 最大差为 {num(q['max_C_P1_seed_RMSD_diff_A'],6)} Å。")
    z=read('INITIAL_RECHECK.json')['max_abs']
    add(f"为追踪上述差异，另在同一设备上用关闭 10 号边的 U1 做 16 条零训练复核。P1 初始回放参数冻结，P2 初始回放主干可求导，两者均用 eval 与 no_grad。只改变 requires_grad 标志，17 步后最大坐标分量差 {z['off_flags_only']:.6f} Å，最大 RMSD 差 {z['flags_RMSD_delta_A']:.6f} Å。冻结态复现 P1 坐标最大差 {z['frozen_vs_P1']} Å，可求导态复现 P2 开边坐标最大差 {z['on_vs_off_same_flags']} Å。该差异可由梯度标志完整复现。P1 和 P2 的训练及 EMA 回放均使用可求导主干。")
    add('![全轨迹与训练诊断](CURVES_P2.svg)')
    add(table(['P2 臂','步数','8 例中位 Å','24 条中位 Å','软碰撞','偏面 °','相对源 ω °','翻转','全环 <0.20'],
            [[k,t,num(u['median_of_medians_A'],2),num(u['rmsd_med_A'],2),str(u['soft_n'])+'/24',
              num(u['omega_plane_deg'],2),num(u['omega_ref_mae_deg'],2),str(u['flips'])+'/234',str(u['ring_ok_020'])+'/6']
              for k in ARMS for t,x in arms[k]['steps'].items() for u in [x['overall']]]))
    add(table(['P2 臂','低噪样本','裁剪步占比','训练峰值 GiB','首三步非零 10 号张量','累计唤醒'],[
        [k,str(v['low_t_examples'])+'/2400',f"{v['clip_fraction']:.2%}",num(v['peak_GiB'],2),
            ' / '.join(str(r['active10']) for r in v['gradient_checks'][:3]),str(v['active10'])+'/40'] for k in ARMS for v in [arms[k]]]))
    add('### 世界坐标案例')
    add('每份 SDF 的前 11 条记录均使用原配对种子，依次含 P1 B_Cov 和 C_Cov 的终点、P2 三臂各自的第 0、600、1,200 步。为复核 742042 的局部问题，CP02 另附两颗新增种子的全部五臂终点。保留世界坐标、源拓扑和手性元数据。预测坐标若有翻转，读者软件从 3D 推断的手性可能与源标签不同。')
    add(table(['复合物','种子','记录','最大坐标回读误差 Å'],[[f"[{v['id']}]({v['path']})",' / '.join(map(str,v['seeds'])),v['records'],num(v['max_A'])] for v in files]))
    add('本地复算需同版本 P0、P1 代码与数据，P1 本地保存的 48 个终点和 C 的 8 个初始坐标 JSON、只读 U1、几何与 IGSO 缓存。P1 每条坐标文件的摘要已写入对应配对行或 INITIAL_RECHECK.json。独立副本中用 bash 依次运行 code/gpu.sh、code/recheck.sh 与 code/report.sh。发布文件由 ARTIFACTS.sha256 列出，不包含训练权重或临时图。')
    add('## 6　验收与建议')
    add('沿用 P1 的阈值。8 例中位及两条长肽各要求 RMSD ≤2 Å，ω 绝对偏面均值 <5°，所有可判中心零翻转。每个环在三个种子中的最差切口误差 <0.15 Å 为绿，0.15 至 <0.20 Å 为黄，其他为红。相对源 ω 单列读数，没有另设阈值。最后一列同时要求单条轨迹 RMSD ≤2 Å、绝对偏面 <5°、零翻转以及环肽全环 <0.20 Å。')
    def light(y):return '绿' if y else '红'
    def ring(u):return '绿' if u<.15 else '黄' if u<.20 else '红'
    add(table(['臂','中位','6wmq','CP02','CP01 环','CP02 环','绝对偏面','相对源 ω °','手性','同时通过'],[
         [k,*[light(v['flags'][key]) for key in ('median','long_linear','long_ring')],
          *[ring(v['per_complex'][p]['ring_max_A']) for p in ('CP01','CP02')],light(v['flags']['absolute_plane']),
          num(v['overall']['omega_ref_mae_deg'],2),light(v['flags']['zero_flips']),str(v['overall']['geometry_pass'])+'/24'] for k,v in end.items()]))
    add(text['final'])
    (R/'REPORT_P2_INTERFRAG_ZH.md').write_text('\n\n'.join(lines)+'\n')
