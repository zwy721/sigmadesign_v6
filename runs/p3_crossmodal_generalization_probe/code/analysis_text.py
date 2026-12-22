"""Generate the Chinese report from locked paired rows, including negative results."""
from p3core import *
import statistics

def t(x,d=3):return '—' if x is None else f'{x:.{d}f}'
def pct(x):return '—' if x is None else f'{100*x:.1f}%'
def table(lines,keys,rows):
    lines.append('| '+' | '.join(keys)+' |')
    lines.append('|'+'|'.join('---' if i==0 else '---:' for i in range(len(keys)))+'|')
    for r in rows:
        check(len(r)==len(keys),'column mismatch')
        lines.append('| '+' | '.join(map(str,r))+' |')
    lines.append('')
def render(doc,curves,ci,lock,audit,meta):
    stats=doc['summary']
    decision=doc['assessment']
    color=decision['lights']
    signals={'green':'绿灯','red':'红灯','yellow':'黄灯'}
    name={PEP:'PepBench 留出',LN:'LNR 独立集',NC:'LNR 修饰肽',CP:'CPSea 主表',HIST:'CPSea 历史副表',SM:'小分子 test_dev'}
    preset=read('CONFIG.json')
    selected=lock['selected']
    batch=selected['step']
    f=[]
    def line(s):f.extend([s,''])
    def light(p):return signals[color[p]]
    def effect(g,k,ref='U1'):
        r,=[a for a in ci if a['panel']==g and a['metric']==k and a['reference']==ref]
        pp=r['unit']=='fraction'
        values=[r[z]*(100 if pp else 1) for z in ('estimate','low','high')]
        return ('{:+.1f} [{:+.1f}, {:+.1f}]' if pp else '{:+.3f} [{:+.3f}, {:+.3f}]').format(*values)
    def brief(g):
        u,p=stats[g]['U1'],stats[g]['P3_EMA']
        title=name[g]+' ' if g==SM else name[g]
        return (f"{title}的中位 RMSD 从 {t(u['median'])} 变为 {t(p['median'])} Å，"
                f"2 Å 命中率从 {pct(u['hit2'])} 变为 {pct(p['hit2'])}")
    def ringbrief(g):
        u,p=stats[g]['U1'],stats[g]['P3_EMA']
        return (f"{name[g]}全环合格从 {u['ring_passes']}/{u['slots']} 变为 {p['ring_passes']}/{p['slots']}，"
                f"中位 RMSD 从 {t(u['median'])} 变为 {t(p['median'])} Å")
    header=('没有训练后的 EMA 同时满足两条防遗忘门槛。依预登记规则，本次只作诊断。' if lock['diagnostic_only'] else
            f"有 {len(lock['eligible'])} 个 EMA 同时通过小分子双门槛。")
    line('# P3 跨模态对接泛化与小分子防遗忘验证')
    line(f"**U2 决策为{light('U2')}。** {header}锁定第 {batch:,} 步。{brief(PEP)}。{brief(LN)}。{ringbrief(CP)}。{brief(SM)}。")
    line('以上变化均从 U1 到锁定的 P3_EMA。每个面板另列原版 SigmaDock EMA。')
    line(f"**能确认的是局部几何改善。** 与 U1 相比，三组肽的酰胺偏面和切口误差均有收窄。"
         f"LNR 的 2 Å 命中率差为 {effect(LN,'hit2')} 个百分点。PepBench 和 CPSea 的 2 Å 命中数仍为零，"
         f"CPSea 软碰撞率差为 {effect(CP,'soft')} 个百分点。小分子仅在预设点估计标准下通过，统计区间仍允许更大的退化。")
    line('## 四张主考卷')
    line('按三颗种子展开的配对槽统计。世界 RMSD 按来源重原子顺序计算，不做坐标对齐。命中阈值取严格小于。软碰撞率指存在至少一对蛋白与配体重原子距离低于 0.75 倍 Bondi 半径之和的槽比例。E85 是 0.85 倍阈值下重叠平方和的槽均值。')
    def summary(groups):
        rows=[]
        for g in groups:
            if g not in stats:continue
            for model in ['SigmaDock','U1','P3_EMA']:
                a=stats[g][model]
                rows.append([name[g],model,f"{a['n']} / {a['slots']}",t(a['median']),t(a['mean']),
                    pct(a['hit2']),pct(a['hit4']),t(a.get('fold')),pct(a['soft']),t(a['E85'])])
        table(f,['考卷','模型','例 / 槽','中位 Å','均值 Å','<2 Å','<4 Å','内部均值 Å','软碰撞','E85 Å²'],rows)
    summary([PEP,LN,CP,SM])
    line('内部 RMSD 对重原子做 Kabsch 刚体对齐，禁止镜像。对接分数只衡量几何误差，不能推断亲和力、活性或成药性。')
    line('## 配对差值与不确定性')
    line('各单元为 P3_EMA 减对照及 95% 百分位区间。整例重采样，每次保留同一复合物的三颗种子及三模型对应结果。小分子按口袋聚类。2,000 次 Bootstrap 使用种子 642011。命中率与软碰撞率差用百分点，RMSD 和 E85 差分别用 Å 和 Å²。')
    table(f,['考卷','对照','中位 RMSD','<2 Å 命中','软碰撞','E85'],
          [[name[g],ref,*[effect(g,k,ref) for k in ('median','hit2','soft','E85')]]
           for g in [PEP,LN,NC,CP,HIST,SM] for ref in ['U1','SigmaDock']])
    line('核心结论以 U1 为配对对照。其他指标与长度分层见 [PAIRED_CI.csv](PAIRED_CI.csv)，CSV 中率差以比例表示。小样本与重复为零的事件可能产生退化区间。未作多重比较调整。')
    line('## 线肽的长度分层与共价几何')
    bins=[]
    for g in [PEP,LN]:
        for low,high in [(4,6),(7,9),(10,12)]:
            k=f'{g}_{low}_{high}'
            name[k]=name[g]+f' {low}–{high}'
            bins.append(k)
    name['LNR_linear_only']='LNR 仅线肽'
    line('LNR 独立集保留全部合法样本，其中 '+ '、'.join(doc['LNR_linear_exclusions']) +' 有大环切口。额外列出剔除该例后的纯线肽诊断，不改变主表或验收规则。')
    summary([*bins,'LNR_linear_only'])
    line(f"仅线肽的 LNR 子集相对 U1，中位 RMSD 差为 {effect('LNR_linear_only','median')} Å，2 Å 命中率差为 {effect('LNR_linear_only','hit2')} 个百分点。")
    line('ΔCN 为主链 C–N 键长相对源结构的平均绝对偏差。ω 偏面取距 0° 或 180° 较近者。ω 漂移按周期最短弧计算相对源结构绝对差。翻转按全部有效 Cα 中心合并计数。切口误差先逐槽取所有切口中最大键长误差，再报均值和最坏槽。')
    geo=[]
    for g in [PEP,LN,*bins,'LNR_linear_only',NC,CP,HIST]:
        if g not in stats:continue
        for arm in ['SigmaDock','U1','P3_EMA']:
            a=stats[g][arm]
            geo.append([name[g],arm,t(a['fold_median']),t(a['CN'],6),t(a['omega'],2),t(a['drift'],2),
                f"{a['flips']}/{a['centers']} ({pct(a['flip'])})",t(a['cut']),t(a['cut_worst'])])
    table(f,['分组','模型','内部中位 Å','ΔCN Å','ω 偏面 °','ω 漂移 °','Cα 翻转','切口均值 Å','切口最坏 Å'],geo)
    line('### 误差变化来自哪里')
    line('下表是 P3_EMA 相对 U1 的均值差与 95% 配对区间。世界 RMSD 同时包含空间定位误差和折叠误差。内部 RMSD 剔除了整体平移与旋转。')
    table(f,['面板','世界 RMSD Å','内部 RMSD Å','ω 偏面 °','每槽最差切口 Å'],
          [[name[g],*[effect(g,k) for k in ('mean','fold','omega','cut')]] for g in [PEP,LN,CP]])
    line('PepBench 和 LNR 的平均世界 RMSD 有所降低，但两个中位数差的区间都跨过零。PepBench 的内部折叠改善更明确，仍未带来 2 Å 命中。LNR 在 2 Å 与 4 Å 阈值下分别增加 6 和 10 个命中槽。由于缺少单独去掉共价损失的对照，不能把这些变化仅归因于某一项损失。')
    line('## LNR 非天然残基专项')
    line('3ask、3v7d、5gr9 为 LNR 目录额外三例，未并入 test.txt 主表。下表每行汇总三颗种子，样本量仅支持个例诊断。')
    summary([NC])
    table(f,['编号','模型','中位 Å','平均 Å','<2 Å','<4 Å','内部 Å','软碰撞','E85 Å²','ΔCN Å','ω 偏面 °','ω 漂移 °','翻转','最大切口均值 Å'],
          [[k,arm,t(v['median']),t(v['mean']),pct(v['hit2']),pct(v['hit4']),t(v['fold']),pct(v['soft']),t(v['E85']),
            t(v['CN'],6),t(v['omega'],2),t(v['drift'],2),pct(v['flip']),t(v['cut'])]
           for k in audit['groups'][NC] for arm,v in doc['per_complex'][k].items()])
    line('## 环肽零样本迁移')
    cp=doc['CPSea_primary'];hist=doc['CPSea_diagnostic']
    line(f"CPSea 使用压缩包中的 AF 来源模型，参考坐标不作为实验晶体真值。主表固定 5–14 aa，按归档顺序选取 20 例。历史副表保留 CP01–CP10，以 15 aa 的 CP07 替代 {next(k for k in cp if k not in hist)}。两表共享 19 例，只计算一次共享轨迹。环肽从未进入训练。")
    summary([CP,HIST])
    table(f,['考卷','模型','指定边均值 Å','指定边最坏 Å','全环最大值均值 Å','全环最坏 Å','全环达标槽','达标率'],
         [[name[g],a,t(q['closure']),t(q['closure_worst']),t(q['ring']),t(q['ring_worst']),
           f"{q['ring_passes']}/{q['slots']}",pct(q['ring_pass'])]
          for g in [CP,HIST] for a,q in stats[g].items()])
    line('全环达标要求所有环内切口的键长绝对误差都小于 0.20 Å。指定闭环边由 B+ 分片图选取，可能与实际成环键不同。以下每格依次给出三个种子中指定边最坏误差、全环最坏误差（Å）及合格槽数。逐槽误差保存在 EVAL_P3.json。')
    def cell(q):return f"{t(q['closure_worst'])} / {t(q['ring_worst'])} / {round(q['ring_pass']*3)}/3"
    table(f,['编号','aa','所在表','SigmaDock','U1','P3_EMA'],
        [[k,meta[k]['aa'],'两表' if k in cp and k in hist else '主表' if k in cp else '副表',
          *[cell(doc['per_complex'][k][a]) for a in ['SigmaDock','U1','P3_EMA']]] for k in sorted(set(cp+hist))])
    for g in (CP,HIST):
        line(f"{name[g]}相对 U1 的全环达标率差为 {effect(g,'ring_pass')} 个百分点，相对 SigmaDock 为 {effect(g,'ring_pass','SigmaDock')} 个百分点。")
    worst=sorted(q['rmsd'] for q in doc['rows'] if q['arm']=='P3_EMA' and q['id']=='CP08')
    line(f"主表中每槽全环最差切口误差的均值差为 {effect(CP,'ring')} Å，局部闭合有改善。"
         f"全环达标率差的区间下限为零，且两模型均无 4 Å 内命中。P3 在 CP08 的三条轨迹误差达 {min(worst):.1f}–{max(worst):.1f} Å，"
         f"这些大误差全部计入均值。相比 U1，主表中位数下降，均值反而升高，软碰撞从 14/60 升至 27/60。"
         f"历史副表的闭合结果单独报告，主表判定保持不变。")
    line('## 隔离、训练与锁定')
    line('先核查原始清单中全部 4,467 条记录，构建隔离键和合法图。未锁定模型时只允许对留出样本做身份审计和预处理。训练进程禁止读取盲测图和原始肽数据。验证集在选模阶段启用，冻结决策后才解封盲测评测。Official CrossDocked 100 全程由审计钩子禁止访问。')
    filter_names={'length':'长度','missing_heavy':'重原子缺失','RDKit':'化学解析','leakage':'交集',
       'cyclic_train':'训练环肽','atom_range':'特征越界','incomplete_backbone':'主链不全'}
    table(f,['输入池','原始','保留候选','互斥丢弃原因'],
       [[g,v['raw'],v['admitted'],'、'.join(filter_names.get(k,k)+' '+str(n) for k,n in v['drops'].items()) or '无'] for g,v in audit['pep'].items()])
    line(f"训练池与四个未过滤的肽验证和测试来源在 PDB ID、10 Å 整残基口袋哈希及完整序列上均无交集。额外检查口袋原子距离指纹与修饰残基还原后的母体序列。CPSea 无四位 PDB ID，依据可用的序列、口袋键核查。CPSea 候选数含副表例外 CP07。B+ 刚体往返最大误差 {audit['max_roundtrip_A']:.3g} Å。选模 24 例按 4–6、7–9、10–12 aa 各取 8 例，剩余 {stats[PEP]['U1']['n']} 例全部回放。短肽留出层仅 {stats.get(PEP+'_4_6',{}).get('U1',{}).get('n',0)} 例，区间不能反映跨复合物变化。")
    line('小分子复用 U1 的 52,925 / 3,821 / 30 清单。口袋、父体、分子身份、InChIKey14、去手性 Murcko 骨架五键均零交集。未见性限于本轮指定划分，未验证基础模型预训练是否覆盖同源蛋白。')
    line(f"在单张 A100 上运行确定性 FP32，禁用 TF32 和 AMP。从 U1 初始化，关闭 10 号片段间边，仅更新主干和原生力块的 948 个参数张量。四个离散头的 {lock['head_state_equal']} 个状态张量与 U1 逐位一致。每步两组肽和两组小分子，每组 2 例，分别反传后统一裁剪至 1.0。AdamW 权重衰减 0.01，前 500 步升至 2×10⁻⁵，后 5,500 步余弦降至 2×10⁻⁶。EMA 衰减 0.995。")
    line(f"两类样本共用原生 2 倍平移和 0.5 倍旋转损失。t ≤ 0.25 时加入 0.90×Bondi，系数为 {BONDI:.9f}。多肽另加切口键长、1–3 距离、酰胺平面和有向体积四项损失。训练池 8 个微批在 t=0.12、0.20 的梯度标定得到系数 {preset['calibration']['alpha']:.8f}，相对均方根比 {pct(preset['calibration']['rms_ratio'])}。")
    if (R/'TRAIN_DEVICE.json').is_file():
        train_gpu,blind_gpu=read('TRAIN_DEVICE.json')['physical'],read('DEVICE.json')['physical']
        line(f"优先卡占用时使用空闲物理 GPU {train_gpu} 训练，盲测恢复时使用物理 GPU {blind_gpu}，全程一次仅锁一张卡。"
             "初次标定前补齐了随机数模块导入。选模锁定后未再更新模型。")
    line('小分子验证保留 U1 的 128 例单步损失和前 32 例线性时间网格平均 RMSD。肽选模与所有盲测采用 17 步 M2_OPEN_BASE，无 A3。两项小分子比值同时 ≤1.05 的训练后 EMA 中，选择肽验证中位 RMSD 最低者。Step 0 仅作分母。')
    table(f,['步数','SM 单步','比值','SM 轨迹 Å','比值','肽单步','肽中位 Å','软碰撞','ω 偏面 °','翻转','资格'],
       [[r['step'],t(r['sm']['pose'],5),t(r['sm_ratios']['pose'],5),t(r['sm']['trajectory'],5),t(r['sm_ratios']['trajectory'],5),
        t(r['pep']['pose']),t(r['pep']['median']),pct(r['pep']['soft']),t(r['pep']['omega'],2),pct(r['pep']['flip']),
        '基准' if not r['step'] else ('是' if r['eligible'] else '否')+(' · 锁定' if r['step']==batch else '')] for r in curves])
    p=doc['parity']['U1']
    line(f"小分子 Mode 1 复用 U1 benchmark_a。U1 复现 {p['hit2']}/90 命中，中位 {t(p['median'])} Å，软碰撞 {p['soft']}/90。逐槽 RMSD 与封存最大差 {p['max_rmsd_delta']:.3g} Å，世界坐标文件哈希一致 {p['world_sha_matches']}/90。肽种子为 642031、742031、842031，小分子为 14317、28109、46703。")
    sigma=doc['parity']['SigmaDock']
    line(f"原版 SigmaDock 对照复现 {sigma['hit2']}/90 命中，中位 {t(sigma['median'])} Å，软碰撞 {sigma['soft']}/90，世界坐标文件哈希一致 {sigma['world_sha_matches']}/90。")
    graph=read('SM_GRAPH_AUDIT.json')
    sg=graph['fresh']['slots']
    if 'first_rmsd_diff_A' in sg[0]:
        line(f"首次回放沿用了训练进程中的分片缓存。288、292、296 三槽属于同一口袋，U1 汇总命中数、中位数和碰撞槽数一致，但逐槽 RMSD 最大差达 {max(r['first_rmsd_diff_A'] for r in sg):.3f} Å。已将这批结果整体隔离，未用于统计。")
    line("上游对扭转键索引集合调用 `any`。若唯一索引是 0，结果为假。缓存按规范 SMILES 复用时，OCCO 的不同键编号会使同一配体切成 6 或 7 片。CPU 复核见 [构图审计](SM_GRAPH_AUDIT.json)。最终三模型各自从空缓存按 U1 顺序重建图，逐槽校验 7 项输入哈希。原始数据、上游分片代码和选模锁均未改变。")
    line('### 复核与复现')
    line('在仓库根目录执行 `bash runs/p3_crossmodal_generalization_probe/code/gpu.sh` 可启动带门控的流程或从本地断点继续，完整回放后用 `bash runs/p3_crossmodal_generalization_probe/code/report.sh` 在 CPU 上核验和制表。依赖原始数据、已审计的历史代码与本地权重。本轮权重保存在 `.work/best_p3_crossmodal.pt`，未纳入提交。')
    line('![选模曲线与配对区间](CURVES_P3.svg)')
    line('按原清单顺序预先指定每组首例，固定第一颗种子。各 SDF 依次包含 U1 和锁定 EMA 的未对齐世界坐标。模型的预测坐标未经过力场修正，文件另附来源立体化学与翻转计数。')
    line(' · '.join(f"[{Path(r['path']).stem}]({r['path']})" for r in doc['cases']))
    line('## 四项验收')
    line('线肽以两项相对 U1 的配对区间同时支持中位 RMSD 下降和 2 Å 命中率上升为绿灯。环肽改用全环达标率和中位 RMSD。任一项区间支持退化即红灯，证据不足即黄灯。小分子按预设的点估计阈值判断，另列相对变化区间。U2 需要前三项同时绿灯。')
    line(f"1. **未见线肽 · {light('linear')}**。PepBench 中位 RMSD 差 {effect(PEP,'median')} Å，LNR 为 {effect(LN,'median')} Å。"+
         ('两个面板的中位误差和 2 Å 命中率区间均支持改善。' if color['linear']=='green' else '两张考卷尚未同时给出中位误差下降及 2 Å 命中率上升的稳健证据。'))
    line(f"2. **零样本环肽 · {light(CP)}**。{ringbrief(CP)}。"+
         ('两项配对区间均支持零样本迁移，仍需外部环肽复合物验证。' if color[CP]=='green' else '未同时证明定位和全环闭合稳健改善。建议补充独立环肽训练对照，并把本组继续留作盲测。现有对照无法证明补充训练是唯一途径。'))
    rr=decision['SM_relative']
    line(f"3. **小分子防遗忘 · {light(SM)}**。命中率相对变化 {(rr['hit']-1)*100:+.2f}%，中位 RMSD 相对变化 {(rr['rmsd']-1)*100:+.2f}%。"+
         ('锁定点满足双门槛，test_dev 两项点估计均在 5% 容许退化范围内。' if color[SM]=='green' else '未同时满足选模与 test_dev 的两项相对 5% 保护要求。')+
         '该判断仅适用于 Mode 1 对接，不能证明其他生成任务零遗忘。')
    bounds=decision['SM_relative_change_ci']
    h,r=bounds['hit'],bounds['rmsd']
    line(f"按口袋重采样，命中率相对变化的 95% 区间为 [{100*h['low']:+.1f}%, {100*h['high']:+.1f}%]，中位 RMSD 的为 [{100*r['low']:+.1f}%, {100*r['high']:+.1f}%]。"+
         ('两区间也都在允许的退化边界内。' if h['low']>=-.05 and r['high']<=.05 else '至少一项区间延伸至 5% 退化线以外，不能据此证明统计非劣效。'))
    line(f"4. **U2 · {light('U2')}**。"+
         ('可进入受控的统一生成原型实验，另行验证生成头的能力。' if color['U2']=='green' else '暂缓扩大统一生成训练。先为未过关的考卷补充独立对照，复核未见样本与小分子能力，再决定是否扩模。'))
    write('REPORT_P3_CROSSMODAL_ZH.md','\n'.join(f).rstrip()+'\n')
