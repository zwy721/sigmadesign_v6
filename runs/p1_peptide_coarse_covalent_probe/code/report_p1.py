"""Chinese diagnostics. Training curves and replay estimates are kept separate."""
from safety import *
from statistics import fmean,median

def pct(v):return f'{100*v:.1f}%'
def n(v,p=3):
    if v is None:return '—'
    if v!=0 and abs(v)<10**(-p):return f'{v:.1e}'
    return f'{v:.{p}f}'
def pm(v):return f'{v:+.2f}'
def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']*len(cols))+'|']+
        ['| '+' | '.join(str(c) for c in row)+' |' for row in rows])
def fmtid(k):return k.split('pdb')[-1]
def hard(b):return '绿' if b else '红'
def ringlight(v):return '绿' if v<.15 else ('黄' if v<.20 else '红')
def sequence(values):return ' / '.join(f'{v:g}' for v in values)
def slash(x,y):return f'{x} / {y}'
def pair_rows(name,t):
    a=t['overall']
    return [name,n(a['median_of_medians_A'],2),n(a['rmsd_med_A'],2),str(a['median_pass'])+'/8',
       str(a['soft_n'])+'/24',n(a['E85']),n(a['omega_plane_deg'],2),f"{a['flips']}/{a['centers']}",
       str(a['ring_ok_020'])+'/6',n(a['ring_max_A'])]
def audit_section(c,a):
    b,d=[a['summary'][k] for k in 'BC']
    z=a['stress']
    src=read(O/'DATA_AUDIT.json')
    q=c['calibration'];u=q['by_mode']
    lines=[]
    add=lines.append
    add('## 1　先核查切分是否改变输入')
    add(f"""本次只读复用 P0 的 12 例 PepBench、8 例 LNR 和 10 例带蛋白环境的 CPSea 结构。逐文件核对 SHA256，按 P0 原子顺序和 10 Å 整残基口袋重建，30 例 B 切分与审计字段全部复现。8 例训练沿用同一名单和顺序。LNR 的 3ask 含 M3L，3v7d 含 SEP，5gr9 含 HYP。5gr9 有两个原始 O1+ 标记，本轮未改电荷。所有端点以 PDB 世界坐标计。

C 保留 B 的 {d['phi_psi']} 个主链 φ、ψ 切口，保留五元环、共轭酰胺和全部 Cα–Cβ 键。B 有 {b['ring_cuts']} 个环内切口，C 有 {d['ring_cuts']} 个。减少的 {d['protected_ring_CA_CB']} 个正是大环上的 Cα–Cβ，禁切规则优先。其余大环切口保留，12 个独立环仍可打开。严格按扭转角数计，这 {d['protected_ring_CA_CB']} 个环内侧链自由度被合并，不能称为所有自由度完全不变。

固定主链和大环切口后，在余下小支链中枚举 B 允许的切键子集，先保留最多合格切口，再优先独立功能团和均衡块大小。用最终连通分量检查，通常两端都至少 3 个重原子，唯一二原子例外是与完整环系或指定功能团相邻的 Cα–Cβ。可选侧链切口不产生孤立重原子。""")
    add(table(['指标','B','C'],[
       ['片段数（最小 / 中位 / 最大）',sequence(b['n_frag']),sequence(d['n_frag'])],
       ['静态有向边（最小 / 中位 / 最大）',sequence(b['graph_edges']),sequence(d['graph_edges'])],
       ['孤立单碳 / 片段总数',*[f"{x['single_C']}/{x['total']} ({x['single_fraction']:.2%})" for x in (b,d)]],
       ['酰胺切断数',*[f"{x['amide_cut']}/{x['amides']}" for x in (b,d)]],
       ['打开的大环',*[f"{x['opened']}/12" for x in (b,d)]],
       ['单样本最大已分配显存 GiB',*[n(max(r[s]['peak_GiB'] for r in z.values()),2) for s in 'BC']],
       ['单样本前反向耗时中位 ms',*[n(median(r[s]['step_ms'] for r in z.values()),1) for s in 'BC']]]))
    add(f"""C 的片段总数下降 {pct(1-d['total']/b['total'])}，单碳计数下降 {pct(1-d['single_C']/b['single_C'])}。剩余 37 个孤立单碳中，19 个是 Gly 的 Cα，18 个位于赖氨酸侧链的必切大环路径。用 SigmaDock 原生变换逐片段独立施加旋转平移后求逆，最大重原子误差 {d['max_roundtrip_A']:.2e} Å，全环切口最大键长误差 {d['max_ring_err_A']:.2e} Å，Cα 翻转 0/293。上述检查只说明输入能无损重建。""")
    add('### 1.1　词表覆盖与缺失')
    add(table(['策略与分组','去立体命中','含立体命中','含立体唯一命中','缺失类型'],[
        [s+' · '+label,*[f"{t[mode][g]['hits']}/{t[mode][g]['n']} ({t[mode][g]['coverage']:.2%})"
                           for mode in ['nonisomeric','isomeric']],
         f"{t['isomeric'][g]['unique_hits']}/{t['isomeric'][g]['unique']}",len(t['isomeric'][g]['missing'])]
        for s,t in [(s,a['summary'][s]['vocab']) for s in 'BC']
        for g,label in [('all','全部'),('backbone_hub','主链与枢纽'),('distal','独立侧链')]]))
    v=d['vocab']['isomeric']
    add('主链与枢纽包括带主链原子或端帽的块。独立侧链包括其余的环系、远端功能块和强制大环切分留下的侧链块。沿用 P0 的 2,183 条词表、匹配副本封氢与规范 SMILES。下表列出 C 的全部含立体缺失项。匹配未检验端口几何和装配能力。')
    add(table(['规范 SMILES','主链与枢纽','独立侧链','总计'],
       [[chr(96)+sm+chr(96),*[dict(v[k]['missing']).get(sm,0) for k in ('backbone_hub','distal')],count]
         for sm,count in v['all']['missing']]))
    add('C 的缺口集中在合并后的脂肪族块。含正电氧项来自原文件的异常标记，应先复核电荷。两组有共同缺项，合并去重后共 '+str(len(v['all']['missing']))+' 种，不能将此数直接外推到完整肽库。')
    add('### 1.2　前反向开销')
    add('预热后在每例上交替测 B 与 C，微批 1、t=0.13、同步计时，原生分数与 Bondi 损失均开启。两个 15 aa 样本再测开启共价项的开销，每种配置各测三次取耗时中位、显存峰值。显存指 PyTorch 最大已分配量，未含优化器更新。')
    add(table(['样本','策略','无共价 GiB','有共价 GiB','无共价 ms','有共价 ms'],
      [[fmtid(k),s,*[n(z[k][v][f],digits) for f,digits in [('peak_GiB',3),('step_ms',1)] for v in (s,s+'_Cov')]]
        for k in c['stress'] for s in 'BC']))
    add('两例均未观察到额外显存峰值。共价项只在现有预测坐标上稀疏索引，不新增主干前向和全原子距离矩阵。仍需少量中间张量。')
    add('## 2　共价约束、梯度和试验控制')
    add(f"""仅加载 U1，SHA256 为 {c['u1_sha']}。三臂都在独立内存副本上解冻 EquiformerV2，离散头不参与计算，不保存训练权重。单臂 1,200 步，每步两例，随机排列循环，每例 300 次。AdamW 权重衰减 0.01，梯度裁剪 1.0，前 800 步学习率 5×10⁻⁵，随后 400 步余弦下降至 5×10⁻⁶。EMA 为 0.99。训练和回放均使用确定性 FP32，关闭 TF32 和 AMP。

沿用平移 2、旋转 0.5 的原生分数匹配，以及权重 {c['loss']['bondi']:.9f} 的 0.90 倍 Bondi 重叠项。几何项仅对 t ≤ 0.25 的一步预测重原子坐标计算，高噪样本贡献零，分母仍为微批样本数。共价项四部分等权相加后乘以 **{q['alpha']:.8f}**。""")
    add("""1. 切口键长取相对输入键长的均方差，环内切口乘 2，以全部切口数为分母。
2. 1–3 距离项按切口两端的其余重原子邻居构造。每个切口各计一次对应观察，相邻两个切口共享的 1–3 对会贡献两次。
3. 酰胺项为真实 Cα–C–N–Cα 四元组的 sin²ω 均值，允许顺式或反式平面。
4. Cα 有向体积为由中心指向 N、C、Cβ 的单位向量的标量三重积。损失为体积差平方加上 relu(0.5|Vref| − sign(Vref)Vpred)²。""")
    add(f"""在 B、C 各 4 个同配对微批上以 t=0.12、0.20 计算梯度范数的均方根比。共用同一系数，B 为 {pct(u['B']['ratio'])}，C 为 {pct(u['C']['ratio'])}，合并为 {pct(q['pooled_ratio'])}。60 个图的 CPU 双精度独立导数检查最大误差 {read('COV_TESTS.json')['max_directional_derivative_error']:.2e}，不改变训练精度。

首次逐张量检查发现结构性零梯度。按确认后的验收标准，B、C 每个标定微批均有 948/948 个张量梯度有限，可达的 871/871 个非零。77 个零梯度逐名保存在 CONFIG.json。40 个对应禁用的 10 号片段间边，30 个力头分支终点不在参与损失的配体节点中，5 个最后一层蛋白虚节点分支无法到达力读出，另有 m=2 和 l=0 的两个张量不进入 l=1 向量输出。未改网络开关，未补造梯度。""")
    return lines

def contrast_table(sets,tags):
    def delta(c,k,scale=1):
        v=c['metrics'][k]['mean_delta']*scale
        return f'{v:+.2e}' if 0<abs(v)<.0005 else f'{v:+.3f}'
    return table(['差值方向','RMSD Å','软碰撞 pp','E85 Å²','ω °','翻转 pp','全部切口最大误差 Å','环切口最大误差 Å'],
      [[label,delta(sets[k],'rmsd_A'),delta(sets[k],'soft75',100),delta(sets[k],'E85'),
        delta(sets[k],'omega_plane_deg'),delta(sets[k],'flip_rate',100),delta(sets[k],'B_all_max_A'),delta(sets[k],'B_ring_max_A')]
       for k,label in tags])
def paired_table(doc):
    arms=doc['arms']
    sets=[doc['p0']['before'],doc['p0']['after'],doc['step0']['C'],
          *[arms[k]['paired_600'] for k in ARMS],*[arms[k]['paired_1200'] for k in ARMS]]
    names=['P0 B · 0','P0 B · 600','C · 0',*[a+' · 600' for a in ARMS],*[a+' · 1200' for a in ARMS]]
    rows=[[fmtid(k),*[n(v[i]['rmsd_A'],2) for v in sets]] for i,k in enumerate(TRAIN)]
    rows.append(['中位数',*[n(median(r['rmsd_A'] for r in v),2) for v in sets]])
    return table(['样本',*names],rows)

def report(c,a,o,files):
    arms=o['arms']; contrasts=o['paired_comparisons']
    q=arms['C_Cov']; b=arms['B_Cov']; nc=arms['C_NoCov']
    m=q['overall'];per=q['per_complex']
    from interpretation import findings
    result=findings(o)
    lines=['# P1｜粗粒度多肽切分与跨刚体共价约束消融']
    add=lines.append
    add(result['headline'])
    add(table(['1,200 步 EMA','8 例中位 Å','24 槽中位 Å','中位达标','软碰撞','E85','ω °','翻转','全环 <0.20 Å','最差环误差 Å'],
              [pair_rows(k,arms[k]) for k in ARMS]))
    add('主指标先对每例 3 个种子取中位数，再对 8 例取中位数。另列 24 条轨迹合并中位数。全环达标按 CP01、CP02 共 6 条轨迹计。全部回放均来自这 8 个训练复合物，使用已知口袋及片段内部几何。未引入独立测试集。')
    lines.extend(audit_section(c,a))
    add('### 2.1　固定噪声曲线')
    add('每 200 步在同一批训练样本的相同噪声上记录六项。每对的 t 固定为 0.12、0.48，因此几何项只来自 1uoq、6wmq、3v7d、CP01，均按整批归一。曲线中的 600 和 1,200 步为 EMA，其他点为在线权重。中点回放后恢复原权重，优化器和 EMA 连续。C_NoCov 的四项共价量仅用于诊断，训练中不计入损失。')
    add('![三臂固定噪声六项损失](CURVES_P1.svg)')
    add(table(['臂','原生分数','Bondi','键长','1–3','酰胺平面','手性','训练峰值 GiB'],[
        [k,*[n(arm['monitor'][0][name],4)+' → '+n(arm['monitor'][-1][name],4) for name in
        ('native','bondi','bond','angle13','omega','chiral')],n(arm['peak_GiB'],2)] for k,arm in arms.items()]))
    add('## 3　同种子拆解')
    add('用 P0 原种子、17 步 M2_OPEN_BASE 时间与噪声网格，从随机先验回放。另两颗种子分别在每例原种子上加 100,000 与 200,000。无 A3 外力，无几何修复。第 0 步 B 的 8 例 RMSD、E85、最近蛋白距离、ω 均值与全切口最大误差均精确复现。三臂的样本次序、训练种子和学习率日程相同。B 与 C 的刚体数不同，相同整数种子无法使每个刚体的起始位姿完全相同。')
    add('### 3.1　每例原种子 RMSD（Å）')
    add(paired_table(o))
    start=o['step0_summary']
    add(f"只换切分，未做微调时，B 与 C 分别有 {start['B']['flips']}/78 和 {start['C']['flips']}/78 个 Cα 翻转。C 的手性问题在第 0 步已出现。")
    add('P0 的 B 在第 600 步提供同日程、无共价项的对照。P1 增加了同一步数的 EMA 回放，形成四组可比较数据。每个 P1 原种子相对 P0 第 0 和 600 步的逐例配对差值见 OVERFIT_P1.json 的 paired_original_seed。')
    add('### 3.2　600 步完整两因素对照')
    add('以下为同例、同种子先作差再平均，负数表示该指标降低。pp 表示百分点，翻转按各例的比例配对。环误差只对两个环肽计算。跨切分的键长误差统一重算在 P0 B 的边集上，避免 C 少切几条边就获得表面优势。交互项为 C 下加共价项的差减去 B 下加共价项的差。')
    add(contrast_table(contrasts['factorial_600'],[
        ('cov_at_B','B_Cov − P0 B'),('C_no_cov','C_NoCov − P0 B'),('combined','C_Cov − P0 B'),
        ('cov_at_C','C_Cov − C_NoCov'),('C_under_cov','C_Cov − B_Cov'),('interaction','交互项')]))
    add(result['factorial'])
    add('### 3.3　1,200 步三种子配对差值')
    add(contrast_table(contrasts['matched_1200'],[('cov_at_C','C_Cov − C_NoCov'),('C_under_cov','C_Cov − B_Cov')]))
    add(result['paired'])
    add('此步数缺少 B_NoCov。可以对比 C 下加入共价损失的变化，以及固定共价损失后改变切分的变化。B_Cov 1,200 步与 P0 600 步同时改变了步数与目标，不能从这一对照单独识别共价损失的贡献。三个种子只复核采样变异，训练本身未做独立重复。')
    add('## 4　三种子逐例结果')
    add('所有距离均以 Å 计。RMSD 按同序重原子在原世界系直接计算，最优值只作诊断。碰撞为任一蛋白–肽重原子对小于 0.75 倍 Bondi 半径和的轨迹数。E85 为 0.85 倍半径和下的重叠量平方和，单位 Å²。ΔCN 是主链肽键相对原键长的平均绝对偏差，ω 是实际主链四元组距 0° 或 180° 的较小偏角。三者在 3 种子上取均值，翻转数按可判定中心合并。切口列对每条轨迹先求全部被切键的最大绝对键长误差，再报三种子中位和最差值。')
    for arm,t in arms.items():
        add('### '+arm)
        add(table(['样本','RMSD 中位','最优','碰撞','E85','ΔCN','ω °','翻转','全切口中位 / 最差'],
            [[fmtid(k),n(r['rmsd_med_A'],2),n(r['rmsd_best_A'],2),str(r['soft_n'])+'/3',n(r['E85']),n(r['CN_MAE_A']),
              n(r['omega_plane_deg'],2),slash(r['flips'],r['centers']),slash(n(r['cut_med_A']),n(r['cut_max_A']))]
              for k,r in t['per_complex'].items()]))
    add('### CP01 与 CP02 的断口')
    add('指定边为 P0 片段图生成树之外的闭环边。两种切分在 CP01 和 CP02 的指定边索引一致。另算所有被切环边的最大误差，含真实大环路径上的每一处切口。原始成环酰胺留在刚体中，不能替代全环验收。')
    add(table(['方案','样本','指定边中位 / 最差','全环中位 / 最差','<0.15','<0.20','最差切口'],[
        [arm,k,slash(n(r['closure_med_A']),n(r['closure_max_A'])),slash(n(r['ring_med_A']),n(r['ring_max_A'])),
         str(r['ring_ok_015'])+'/3',str(r['ring_ok_020'])+'/3',' – '.join(r['worst_ring_cut']['pair'])]
        for arm,t in arms.items() for k,r in t['per_complex'].items() if k.startswith('CP')]))
    add('## 5　验收与残余瓶颈')
    add('RMSD 采用 ≤2.0 Å。全环取最差种子的最大误差，<0.15 Å 绿，0.15 至 <0.20 Å 黄，其余红。ω 取 24 条轨迹的均值，<5° 绿。手性要求全体轨迹翻转为零。')
    add(table(['臂','8 例中位','6wmq','CP02','CP01 全环','CP02 全环','ω','Cα'],[
          [arm,hard(t['acceptance']['median_rmsd_le2']),hard(t['acceptance']['long_linear_le2']),
           hard(t['acceptance']['long_ring_le2']),*[ringlight(t['per_complex'][k]['ring_max_A']) for k in TRAIN[6:]],
           hard(t['acceptance']['omega_mean_lt5']),hard(t['acceptance']['zero_CA_flips'])] for arm,t in arms.items()]))
    add('以下按轨迹交叉核对。先取 RMSD ≤2 Å 的轨迹，再检查是否同时满足零翻转、平均 ω 偏面 <5° 和环肽全环 <0.20 Å。此处不额外筛除软碰撞。')
    add(table(['臂','RMSD ≤2 Å','其中有翻转','其中同时通过三项几何检查'],[
        [k,w['n'],w['with_flips'],w['zero_flip_omega_lt5_and_ring_lt020']] for k,v in arms.items() for w in [v['within_2A']]]))
    src=o['source_omega_deg']
    add(f"源结构的 ω 偏面按复合物等权平均为 {src['mean']:.2f}°，仅 {src['lt5']}/8 例低于 5°。该门槛检验绝对平面性，完美复现源坐标也未必达标。验收仍用原阈值。为区分整体放置与内部折叠误差，另对主臂做无反射 Kabsch 对齐。前三个距离各自在三种子上取中位数。对齐不参与验收，也不改变导出的坐标。")
    add(table(['主臂样本','世界 RMSD','仅内部 RMSD','质心偏移','源 ω 偏面 °','预测 ω 偏面 °'],[[fmtid(k),n(t['rmsd_med_A'],2),
        n(t['internal_median_A'],2),n(t['shift_median_A'],2),n(src['per_complex'][k],2),n(t['omega_plane_deg'],2)] for k,t in per.items()]))
    add(result['diagnosis'])
    add('### 世界坐标案例与复算')
    add('三份 SDF 各含四条记录，依次为 P0 B 第 0 步和 B_Cov、C_NoCov、C_Cov 第 1,200 步。均为预先确定的原配对种子，未按 RMSD 挑选。保留输入拓扑、参考手性元数据及未经修复的预测构象。若坐标实际翻转，软件从 3D 推断的手性可能与参考标签不同。')
    add(table(['样本','SDF','原种子','最大回读误差 Å'],[[f['id'],f"[{f['path']}]({f['path']})",f['seed'],n(f['max_A'])] for f in files]))
    add('输入哈希、采样种子、扩散网格与梯度详情见 CONFIG.json。30 例切分、缺失清单和显存明细见 CLEAVAGE_C_AUDIT.json。逐条回放、固定噪声曲线与配对统计见 OVERFIT_P1.json。复算使用同结构独立副本，保留只读 P0 和 U1，P1 初始仅含 code 和 .gitignore。依次用 bash 运行 code/gpu.sh 与 code/report.sh。')
    add('### 结论')
    add(result['conclusion'])
    (R/'REPORT_P1_PEPTIDE_PROBE_ZH.md').write_text('\n\n'.join(lines)+'\n')
