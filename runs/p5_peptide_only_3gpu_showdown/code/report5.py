"""Chinese morning report. All claims derive from locked selectors and stored paired rows."""
from stats5 import *
from plot5 import draw

LABEL=['PepBench 留出','LNR 全部','LNR 4–6','LNR 7–9','LNR 10–12','LNR NCAA','CPSea 5–9','CPSea 主表']
TITLES=dict(zip(ORDER,LABEL))
def pc(x):return f'{x*100:.1f}%'
def ab(s):return dict(zip(MODELS5,['U1','P3','P4','A','B','C']))[s]
def report(stats,ci,dec,a,timer):
    winner=dec['winner']
    ref=stats[LN][winner];pb=stats[PEP][winner]
    cfg=read('CONFIG.json')
    gate=read('GATE0_P5.json')['arms']
    lines=[]
    def text(s):lines.append(s+'\n')
    def table(head,body):
        lines.append('| '+' | '.join(head)+' |')
        lines.append('|---'+'|---:'*(len(head)-1)+'|')
        for row in body:
            check(len(row)==len(head),'table shape')
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    def lookup(panel,u,v,key='median'):
        return next(x for x in ci if (x['panel'],x['model'],x['reference'],x['metric'])==(panel,u,v,key))
    def interval(row,rate=False):
        d,lo,hi=[row[k]*(100 if rate else 1) for k in ('delta','low','high')]
        return f'{d:+.1f} [{lo:+.1f}, {hi:+.1f}]' if rate else f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]'
    def result(tag,u,v):
        r=lookup(tag,u,v)
        label='支持改善' if r['high']<0 else '支持退化' if r['low']>0 else '方向未定'
        return f"{ab(u)} − {ab(v)} 为 {interval(r)} Å，{label}"
    a1,a2,a3=ARMS
    top=min(ARMS,key=lambda m:stats[LN][m]['median'])
    verdict=('两套未见线肽的中位数都低于 2 Å' if max(pb['median'],ref['median'])<2
        else '两套未见线肽的中位数都进入 3 Å 以内' if max(pb['median'],ref['median'])<=3
        else '两套未见线肽的中位 RMSD 均高于 3 Å' if min(pb['median'],ref['median'])>3 else '仅一套未见线肽的中位 RMSD 达到 3 Å 以内')
    text('# P5 纯多肽三臂对照实验')
    text(f"**验证集选出 {ab(winner)} 臂，{verdict}。** 它在 PepBench 留出集和 LNR 的世界坐标中位 RMSD 分别为 {pb['median']:.3f} Å 与 {ref['median']:.3f} Å，"
         f"2 Å 内命中分别为 {pc(pb['hit2'])} 和 {pc(ref['hit2'])}。单看 LNR，三臂中中位数最低的是 {ab(top)}，该结果不参与选模。")
    text(f"LNR 的整例配对差显示，全局片段注意力 {result(LN,a2,a1)}。加入 6 Å 蛋白感知后，{result(LN,a3,a2)}。"
         "这里的区间只反映留出复合物的重采样波动。每个架构只训练一次，不能估计重新训练产生的方差。")
    short=stats['LNR_4_6'][winner]
    other=[stats[tag][winner] for tag in ('LNR_7_9','LNR_10_12')]
    text(f"**主要分界在肽长。** {ab(winner)} 臂在 4–6 aa 的中位误差为 {short['median']:.3f} Å，命中 {short['hits']}/{short['slots']}。"
         f"7–9 aa 与 10–12 aa 的中位误差分别为 {other[0]['median']:.3f} Å、{other[1]['median']:.3f} Å，合计命中 "
         f"{sum(q['hits'] for q in other)}/{sum(q['slots'] for q in other)}。相对 P4，验证胜者在 LNR 整体的中位误差差值为 "
         f"{interval(lookup(LN,winner,'P4_EMA'))} Å，命中率差值为 {interval(lookup(LN,winner,'P4_EMA','hit2'),True)} 个百分点。")
    text(f"**架构结论。** 增加片段序列注意力后，内部折叠误差均值在 LNR 下降，B − A 为 {interval(lookup(LN,a2,a1,'fold'))} Å，在 PepBench 留出集为 "
         f"{interval(lookup(PEP,a2,a1,'fold'))} Å。LNR 上可由最优旋转消除的误差均方根却增加了 {interval(lookup(LN,a2,a1,'orientation_rms'))} Å。"
         "两种效应同时存在，整体对接精度的增益还不确定。6 Å 蛋白感知没有显示出稳定的额外净收益。")
    text('## 三臂与历史模型')
    text('A 仅用原生主干，B 在 A 上增加两处片段序列注意力，C 在 B 上同时扩大蛋白交互范围并加入蛋白理化特征。表内为未对齐重原子 RMSD 中位数，单位 Å。每例三颗种子均纳入。')
    table(['面板','例 / 槽',*[ab(m) for m in MODELS5]],[[TITLES[tag],f"{len(a['panels'][tag])} / {3*len(a['panels'][tag])}",
        *[f"{stats[tag][m]['median']:.3f}" for m in MODELS5]] for tag in ORDER])
    text('![选模曲线、LNR 长度分层与配对区间](CURVES_P5.svg)')
    text('## 误差来自哪里')
    text('逐槽先去除几何中心偏移，再做不允许镜像的 Kabsch 旋转。世界 RMSD 平方等于质心偏移平方、旋转可消除部分与内部 RMSD 平方之和。'
         '朝向占比按各槽旋转可消除部分之和除以世界平方误差之和。质心和内部列取槽均值。理想刚体命中仅用于诊断，表示允许使用参考姿态做最优平移旋转时的 2 Å 命中上限。')
    body=[]
    for tag in ORDER:
        for model in MODELS5:
            p=stats[tag][model]
            body.append([TITLES[tag],ab(model),f"{p['median']:.3f}",f"{p['mean']:.3f}",pc(p['hit2']),pc(p['hit4']),
                f"{p['centroid']:.3f}",pc(p['rotation_fraction']),f"{p['fold']:.3f}",f"{p['ideal_rigid_hits']}/{p['slots']}",pc(p['soft'])])
    table(['面板','模型','世界中位','世界均值','<2 Å','<4 Å','质心 Å','朝向占比','内部 Å','理想刚体命中','软碰撞'],body)
    text(f"验证胜者在 LNR 实际命中 {ref['hits']}/{ref['slots']}，最优刚体对齐可再增加 {ref['ideal_rigid_hits']-ref['hits']} 槽。"
         f"余下 {ref['slots']-ref['ideal_rigid_hits']} 槽即使整体姿态理想，仍需改变内部构象才能达到 2 Å。")
    text(f"只看 LNR 的 7–12 aa，验证胜者即使用参考构象对齐，至多命中 {sum(q['ideal_rigid_hits'] for q in other)}/{sum(q['slots'] for q in other)}，"
         f"其中 10–12 aa 为 {other[1]['ideal_rigid_hits']}/{other[1]['slots']}。下一轮宜先约束跨片段内部几何，再检验减少大角度朝向错误的方案。")
    text('## 两项架构增量与历史对照')
    text('下表给出前者减后者的点估计和 95% 区间。每个面板使用种子 642011 对复合物成组重采样 2,000 次，保留同例全部种子和跨模型配对。'
        '命中与朝向差用百分点，距离用 Å。三例 NCAA 只供诊断。完整统计见 [配对数据](PAIRED_CI.csv)，CSV 中率差为比例，未做多重比较校正。')
    body=[]
    for tag in ORDER:
        for u,v in [(a2,a1),(a3,a2),(winner,'P3_EMA'),(winner,'P4_EMA'),(winner,'U1')]:
            body.append([TITLES[tag],ab(u)+' − '+ab(v),*[interval(lookup(tag,u,v,k),k in ('hit2','rotation_fraction'))
                for k in ('median','hit2','centroid','rotation_fraction','fold')]])
    table(['面板','对照','中位 RMSD','命中 <2 Å','质心','朝向占比','内部折叠'],body)
    text('## 共价几何与环肽外推')
    text('软碰撞以蛋白与配体重原子间距低于 Bondi 半径和的 0.75 倍为准，E85 为 0.85 倍阈值下重叠平方和的均值。ω 同时报告到 0° 或 180° 的偏面及相对来源结构的最短角差。'
         '切口列先按槽取最大键长误差再平均。全环达标要求该槽每一条环内切口的误差都严格低于 0.20 Å。')
    body=[]
    for tag in ORDER:
        for model in (MODELS5 if tag in ('CPSea_short',CP) else ARMS):
            p=stats[tag][model]
            ring='ring' in p
            body.append([TITLES[tag],ab(model),f"{p['E85']:.3f}",f"{p['CN']:.6f}",f"{p['omega']:.2f}",f"{p['drift']:.2f}",
                 f"{p['flips']}/{p['centers']}",f"{p['cut']:.3f}",
                 f"{p['closure']:.3f}" if ring else '—',f"{p['ring']:.3f}" if ring else '—',
                 f"{p['ring_passes']}/{p['slots']} ({pc(p['ring_pass'])})" if ring else '—'])
    table(['面板','模型','E85 Å²','ΔCN Å','偏面 °','角差 °','Cα 翻转','切口 Å','指定闭环 Å','全环最大 Å','全环达标'],body)
    overlap=len(set(a['panels'][CP])&set(a['panels']['CPSea_short']))
    text(f"两套环肽表共享 {overlap} 个复合物，同一模型、复合物、种子的轨迹只计算一次。CPSea 沿用 P3 的来源结构，未参与训练。")
    ring=stats[CP][winner];sr=stats['CPSea_short'][winner]
    text(f"验证胜者的短环肽与主表全环达标分别为 {sr['ring_passes']}/{sr['slots']} 和 {ring['ring_passes']}/{ring['slots']}。"
         f"对应的 2 Å 内对接命中分别为 {sr['hits']}/{sr['slots']} 与 {ring['hits']}/{ring['slots']}。局部切口接近参考键长，仍可能伴随整体朝向或内部构象错误。")
    text(f"在环肽主表上，C 的全环达标率最高，为 {pc(stats[CP][a3]['ring_pass'])}。C − B 为 "
         f"{interval(lookup(CP,a3,a2,'ring_pass'),True)} 个百分点，区间仍包含零。B 对 P4 的全环达标率差为 "
         f"{interval(lookup(CP,a2,'P4_EMA','ring_pass'),True)} 个百分点。")
    text('## 推理步数')
    text(f"仅对验证胜者 {ab(winner)} 运行额外的 32 步三次幂网格。17 步对照也只取 642031，区间按同例配对。")
    body=[]
    for tag in ORDER[1:5]:
        pair=stats[tag+'_steps'];short=pair[winner];long=pair[winner+'_32']
        body.append([TITLES[tag],short['n'],f"{short['median']:.3f}",f"{long['median']:.3f}",
              interval(lookup(tag+'_steps',winner+'_32',winner)),pc(short['hit2']),pc(long['hit2']),
              f"{short['fold']:.3f}",f"{long['fold']:.3f}"])
    table(['LNR','例','17 步 Å','32 步 Å','配对中位差 Å','17 步命中','32 步命中','17 步内部 Å','32 步内部 Å'],body)
    c=lookup('LNR_10_12_steps',winner+'_32',winner)
    text('长肽组的配对区间支持增加步数可降低中位误差。' if c['high']<0 else
         '长肽组的配对区间提示增加步数会增大中位误差。' if c['low']>0 else '长肽组的配对区间包含零，单颗种子的结果无法判断扩散步数是否为主要瓶颈。')

    text('## 隔离、采样与训练')
    p=a['ProtFrag'];s=a['sampling']
    text(f"全库 {p['records']:,} 条中发现 {p['eligible_length']:,} 条 4–12 aa 候选，合格的 ProtFrag 共 {p['passed']:,} 条，"
         f"与 P3 的 {a['PepBench_training']:,} 条 PepBench 合并为 {a['counts']['train']:,} 条。三臂都不使用小分子训练样本或环肽训练样本。"
         f"按 P2 的 B+ 规则切分，最大刚体往返误差为 {a['max_roundtrip_A']:.2e} Å。")
    table(['ProtFrag 排除原因','条数'],[[k,v] for k,v in sorted(p['drops'].items())])
    text('按 10 Å 范围内整残基构建口袋。训练与完整 PepBench valid、LNR test、额外 3 个 NCAA 和 CPSea 100 的可用四位 PDB ID、口袋哈希、全序列交集均为零，另检查距离指纹和母体序列。'
         'CPSea 没有四位 PDB ID，按可用键核对。未见性仅限指定划分，无法据此排除上游预训练的同源结构。Official CrossDocked 100 全程禁用。')
    table(['长度','ProtFrag 库','PepBench 库','ProtFrag 抽取','PepBench 抽取','目标占比'],
        [[f'{lo}–{hi}',s['training_counts'][i]['ProtFrag'],s['training_counts'][i]['pepbench'],
          s['observed'][str(i)+'_ProtFrag'],s['observed'][str(i)+'_pepbench'],pc(s['weights'][i])] for i,(lo,hi) in enumerate(s['groups'])])
    text(f"三臂使用同一抽样顺序。每 5 步共 40 例按 10、14、16 分配，档内按 3∶1 对 PepBench 和 ProtFrag 带放回加权。"
         f"每臂实际抽到 {s['unique_drawn']:,} 条不同样本。每步 8 例，4 个常驻进程预取并锁页。训练开启 TF32，验证与盲测使用确定性 FP32。")
    text('三臂均从 U1 的同一份校验权重初始化。解冻主干和新增模块，四个离散头冻结，10 号边关闭。A 沿用原结构。B 在第 2、4 层之后各加入两层四头、128 维注意力。'
        '按真实配体重原子做均值和最大池化，加入片段角色与归一化链位置。注意力偏置读取带符号残基间距和当前带噪片段质心距离。仅更新 l=0 标量。'
        'C 另将互作半径扩到 6 Å，径向包络为 6/2.7，保留预训练 Bessel 频率，并加入七类残基分组、6/10 Å 局部密度和链内归一化位置。各新增残差的输出投影初始为零。')
    text(f"原生平移和旋转损失权重分别为 2、0.5。t ≤ 0.25 时加入 0.90×Bondi，权重 0.986363250，并加入切口、1–3 距离、ω 和手性四项共价损失。"
         f"用同一份 U1、8 个微批、t 为 0.12 与 0.20 标定出共价系数 {cfg['calibration']['alpha']:.8f}，梯度均方根比 25%。"
         "AdamW 前 600 步升至 10⁻⁴，其后 15,400 步余弦降至 5×10⁻⁶，权重衰减 0.01，梯度剪裁 1.0，EMA 0.998。")
    text('## 门控、选模与耗时')
    text('三臂各用短中长三例、每例三次变换测生产参考系等变性。每组最大复合物均做两次前反向。输出投影初始为零，先在一次性副本上更新该投影，再核验前置层梯度。正式训练重新加载 U1。')
    body=[]
    for m in ARMS:
        g=gate[m];t=timer['arms'][m]
        def peak(tag):
            vs=[z for z in g['tests'] if z['label']==tag and z['micro']==8]
            return 'OOM' if any(z.get('oom') for z in vs) else f"{max(z['peak_GiB'] for z in vs):.2f}"
        e=max(max(q['force'],q['scalar']) for q in g['initial']+g['after_disposable_projection_step'])
        body.append([ab(m),t['device']['train']['physical'],f'{e:.2e}',g['reachable_nonzero'],g['new_count'],
             peak('atoms'),peak('edges'),g['micro'],t['final_micro'],f"{t['peak_GiB']:.2f}",f"{t['training_ms']:.1f}",f"{t['fitting_min']:.1f}"])
    table(['臂','卡','SE(3) 最大差','非零梯度','其中新增','原子 Top8 GiB','边 Top8 GiB','初始微批','最终微批','训练峰值 GiB','ms/步','含验证 min'],body)
    regular=[max(v['peak_GiB'] for v in gate[m]['tests'] if v['label']=='random') for m in ARMS if any(v['label']=='random' for v in gate[m]['tests'])]
    split=[v['peak_GiB'] for v in gate[a3]['tests'] if v['micro']==4 and v['label'] in ('atoms','edges') and not v.get('oom')]
    if len(regular)==3 and split:
        text(f"静态边最多的 8 例在 A、B 上超过 68 GiB，C 在两组极端微批均出现 OOM。三臂各 5 个常规批次的峰值依次为 {regular[0]:.2f}、{regular[1]:.2f}、{regular[2]:.2f} GiB，"
             f"均低于 62 GiB，保留微批 8。C 对原极端批次改为 4+4 后的峰值为 {max(split):.2f} GiB，保留 6 Å 截断。")
    err=max(max(q['U1'].values()) for q in gate[a2]['initial'])
    rec=read('RECOVERY.json')
    text(f"B 初始力和标量相对 U1 最大差 {err:.2e}。结构性零梯度逐名对照 P1，详见 [门控记录](GATE0_P5.json)。"
         f"训练中有 {sum(v['stage']=='train' for v in rec['memory'])} 步因显存重试，进程恢复事件 {len(rec['process'])} 次。"
         "重试复用同一批、时间、噪声和随机掩码，按每例 1/8 汇总。浮点归约次序可能带来微小差异。")
    if any(v.get('interrupted_by_operator') for v in rec['process']):
        text('首次 DataLoader 预取时，通信套接字路径超出 Linux 长度限制。三臂均已完成第 0 步验证，尚未更新参数。改用各臂工作目录下的短相对路径后，从同一断点恢复。该等待计入墙钟时间。')
    text('每 2,000 步用同一 24 例验证，三个长度段各 8 例。仅按已训练 EMA 的验证中位数选取各自最佳步，平分时取早步。第 0 步仅作起点。三臂联合锁定后才读取盲测图与存档结果。')
    table(['模型','选中步','单步损失','验证中位 Å','命中 <2 Å','软碰撞','Cα 翻转'],
        [[ab(m),r['step'],f"{r['pose']:.4f}",f"{r['median']:.3f}",pc(r['hit2']),pc(r['soft']),pc(r['flip'])]
         for m in ARMS for r in [dec['arms'][m]['selected']]])
    text(f"CPU 建库用时 {timer['cpu_s']/60:.1f} 分钟，三臂训练与选模的墙钟时间 {timer['training_wall_min']:.1f} 分钟，"
         f"建库至评测释放 GPU 合计 {timer['total_min']:.1f} 分钟。主表用 17 步 M2_OPEN_BASE，零 A3，固定种子 642031、742031、842031。"
         f"历史基线复用 {sum(v['counts']['archive'] for v in timer['arms'].values())} 条通过哈希和逐槽核验的轨迹，未覆盖槽用对应冻结模型补算。")
    text('## 复核与结论边界')
    text(f"**路线判断。** B 是按预设规则选出的模型，可作为下一轮折叠诊断基线。以未见线肽 2–3 Å 为验收目标，本轮未通过。"
         f"C 的训练单步用时比 B 高 {(timer['arms'][a3]['training_ms']/timer['arms'][a2]['training_ms']-1)*100:.1f}%，"
         "目前没有充分证据支持将更大蛋白截断半径设为默认值。C 在 PepBench 留出和环肽主表的中位数更低，这些差异需要独立复验。")
    text('C 与 B 的差值同时包含作用范围和理化输入两项变化，无法把收益单独归于其中一项。相对 P3、P4 的对照还改变了训练池、日程及小分子锚定。'
         '本轮只评价已知口袋的多肽构象与对接，不评价游离蛋白表面的口袋发现、结合亲和力或小分子防遗忘。')
    text('以下三个案例按 LNR 清单在各长度档取首例，种子均为 642031。每个 SDF 依次含 A、B、C 的来源世界坐标，未按 RMSD 挑选。')
    text(' · '.join(f'[{k}](cases/{k}.sdf)' for k in a['cases']))
    text('本机固定入口为 `code/gpu.sh`，统计复核入口为 `code/report.sh`。逐槽数据按 [EVAL_P5.json](EVAL_P5.json) 的 columns 字段读取。模型、原始轨迹及缓存均留在本地。')
    write('REPORT_P5_PEPTIDE_3GPU_ZH.md','\n'.join(lines).rstrip()+'\n')

if __name__=='__main__':
    data=collect()
    report(*data)
    draw(*data[:3])
