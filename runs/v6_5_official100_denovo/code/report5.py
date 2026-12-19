"""Format only. All model and scoring choices have already been locked."""
from common5 import *
from stats5 import ARMLIST,MODES
import math
PANEL=['all','missing23','strict']
NAMES={'all':'全部 100 例','missing23':'v5 原缺库 23 例','strict':'训练严格双未见 37 例'}
SHORT={'all':'全部','missing23':'原缺库','strict':'双未见'}
LABEL={'4a-B':'4a-B','R1_CD_Reg':'R1'}
MODEN={'score':'Score','min':'Min','dock':'Dock'}
def fmt(x,n=3,sign=False):
    if x is None:return 'NA'
    return format(x,('+' if sign else '')+'.'+str(n)+'f')
def pct(x):
    return 'NA' if x is None else fmt(x*100,1)+'%'
def count(x,n):return f'{x}/{n} ({pct(x/n)})' if n else 'NA'
def ci(x,pp=False):
    if x['ci95'] is None:return 'NA'
    v=[x['delta'],*x['ci95']]
    a,b,c=[fmt(t*100,1,True) if pp else fmt(t,3,True) for t in v]
    return f'{a} [{b}, {c}]'
def du(d,macro=False):
    a='macro_' if macro else ''
    return fmt(d[a+'mean'])+' / '+fmt(d[a+'median'])
def ids(items):return '、'.join(map(str,items))
def tbl(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']+['---:']*(len(headers)-1))+' |']+
         ['| '+' | '.join(map(str,row))+' |' for row in rows])
def plot(paired):
    marks=[('success','完整通过'),('strict','新增修饰且通过'),('full.scaffold_novel','骨架新颖度'),('full.molecule_novel','分子新颖度'),('min.HA','Min HA'),('dock.HA','Dock HA'),('score','Score'),('min','Min'),('dock','Dock')]
    colors=['#104e8b','#a65317','#13775c']
    x=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="1020" viewBox="0 0 1080 1020">',
       '<rect width="1080" height="1020" fill="#fbfcfe"/>','<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" fill="#10283f">']
    def put(u,v,s,size=16,c='#10283f',weight=400,anchor='start'):
        x.append(f'<text x="{u}" y="{v}" font-size="{size}" fill="{c}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')
    put(34,44,'R1 与 4a-B 的配对差及 95% 置信区间',27,weight=700)
    put(34,76,'R1 − 4a-B    ·    2,000 次口袋整组自举    ·    概率差以百分点计，Vina 差以 kcal/mol 计',16)
    for j,g in enumerate(PANEL):put(34+250*j,109,NAMES[g],17,colors[j],600)
    def axis(start,rows,fac,title):
        bound=max(abs(z)*fac for g in PANEL for k,name in rows for z in (paired[g]['metrics'][k]['mean']['ci95'] or [0]))
        bound=max(.5,math.ceil(bound*2)/2)
        end=start+len(rows)*83
        put(34,start-10,title,15,weight=600)
        for a in (-1,-.5,0,.5,1):
            u=483+255*a
            x.append(f'<path d="M{u} {start} V{end}" stroke="'+('#617487' if a==0 else '#d7e2ed')+'"/>')
            put(u,start-10,fmt(a*bound,2),14,anchor='middle')
        for i,(k,label) in enumerate(rows):
            y=start+20+83*i
            put(34,y+21,label,16,weight=600)
            for j,g in enumerate(PANEL):
                d=paired[g]['metrics'][k]['mean']
                b=y+j*21;c=colors[j]
                if d['ci95'] is None:continue
                l,u,t=[483+255*a*fac/bound for a in [*d['ci95'],d['delta']]]
                x.append(f'<path d="M{l} {b} H{u}" stroke="{c}" stroke-width="3"/><circle cx="{t}" cy="{b}" r="5" fill="{c}"/>')
                put(785,b+5,ci(d,fac==100),15,c)
    axis(154,marks[:6],100,'百分点，右侧较高')
    axis(706,marks[6:],1,'打分，左侧更低')
    put(34,993,'按分子汇总。通过率用全槽分母，打分与新颖度使用各组可评价分子。不同分层存在交集。',15)
    write('PAIRED_FOREST.svg','\n'.join(x+['</g></svg>'])+'\n')
def report():
    results=read('OFFICIAL100_RESULTS.json');groups=results['groups']
    paired=read('PAIRED_4AB_VS_R1.json')['groups']
    plot(paired)
    score=read('SCORING_OFFICIAL100.json');budget=score['budget']
    audit=read('EXPOSURE_OFFICIAL100.json')
    gen=read('TASK_AUDIT.json')
    cases=read('CASE_INDEX.json')['groups']
    lines=[]
    def add(s):lines.append(s)
    def table(h,r):add(tbl(h,r))
    def arm(g,a):return groups[g]['arms'][a]
    def metric(g,a,k):return arm(g,a)['metrics'][k]
    def comparison(g,k,t='mean',pp=False):return ci(paired[g]['metrics'][k][t],pp)
    def pair(g,field):
        return [arm(g,a)[field] for a in ARMLIST]
    def labels():
        for g in PANEL:
            for a in ARMLIST:yield g,a,SHORT[g]+' · '+LABEL[a],arm(g,a)
    def frac(g,a,k):return pct(metric(g,a,k)['mean'])
    def value(g,a,k):return fmt(metric(g,a,k)['mean'])
    a,b=ARMLIST;u,v=pair('all','counts')
    add('# SigmaDesign v6-5　CrossDocked 官方 100 例从头生成基准')
    add(read('INTERPRETATION.json')['summary'])
    add(f"本轮主对照固定为 4a-B（T=0.75），探索对照为 R1_CD_Reg（T=0.85，简称 R1）。两组 top_p=0.90，共用 {len(SEEDS)} 个种子。零训练、零调参、每组 1,000 个固定槽位，无跨组择优。输入是已定位的局部蛋白口袋。参考配体使用官方清单所给 SDF 的原始坐标，文件名含 docked，无法据此断言每份构象都是实验晶体姿态。下文的 native 仅指这份匹配参考。")
    add('## 1　生成质量与覆盖')
    add('每个口袋 10 槽。Pass@3 只用原计划前三个种子。严格通过另要求至少新增一处修饰。单个任务的成功必须来自原始生成，Vina 优化或重对接结果不回填。')
    table(['面板与方法','完整通过','Pass@3','Pass@10','严格通过','严格 Pass@10'],
        [[la]+[count(d['counts'][k],d['pockets' if 'pass' in k else 'slots']) for k in ['success','pass3','pass10','strict','strict_pass10']] for g,a,la,d in labels()])
    table(['面板与方法','首次可行','8 次内可行','进入 3D','连通','physical','裸核成功','最终 RDKit 合法'],
         [[la]+[str(d['counts'][k])+' ('+pct(d['counts'][k]/d['slots'])+')' for k in ('first_ok','accepted','backend','connected','physical','bare_success','valid_final')] for g,a,la,d in labels()])
    add('上表为槽数与比例，三层各自分母依次为 1,000、230、370。未组装或无最终分子仍计入分母。physical 要求裸核合法、连通、无碰撞、未逃逸，且跨片段键长全部落在 1.10–2.00 Å。裸核成功还检查刚体、目标键长偏差 ≤0.35 Å 与秩至少为 2 的端点方向余弦 ≥0.35。区域限制为中心半径 0.85 × 口袋回转半径 + 1 Å，每个片段距蛋白最近原子 ≤5 Å。')
    add('冻结 Hybrid 用 C1b 选边、C0 选方向。M2_W1_TRIG 对符合原协议的失败轨迹触发稀疏 W1，按原规则决定是否采用。Deco_ArmA 输入全清手性且屏蔽占用端口。全分子复核所有蛋白距离和分子内非直接键合原子对，分别以 1.50、1.60 Å 为下限，含相隔两键的原子。统计所有键角，新增挂接角至少 85°。')
    add('原缺库 23 例中，4a-B 与 R1 的 Pass@10 分别为 22/23 和 23/23。严格双未见的 37 例中，两组均覆盖 37/37。这里衡量的是在目标口袋内生成至少一个通过固定几何门控的分子，不要求复原历史缺库配体。')
    add('## 2　分子属性与新颖度')
    add('以下均取原始完整门控通过的分子，按分子平均。Lipinski 列要求 MW ≤500、LogP ≤5、HBD ≤5、HBA ≤10 全部满足，另列最多 1 项违反的比例。SA 原分越低越易合成，SA_norm = (10 − SA) / 9。')
    table(['面板与方法','n','QED','SA','SA_norm','MW','LogP','Lipinski','≤1 项违反'],
        [[la,d['counts']['success']]+[value(g,a,'full.'+k) for k in ('QED','SA','SA_norm','MW','LogP')]+[frac(g,a,'full.'+k) for k in ('Lipinski','Lipinski_le1')] for g,a,la,d in labels()])
    table(['面板与方法','分子新颖度','骨架新颖度','不同二维分子','不同 Murcko','总体多样性','口袋内多样性','有效口袋'],
        [[la,frac(g,a,'full.molecule_novel'),frac(g,a,'full.scaffold_novel'),d['unique_2d'],d['unique_murcko'],fmt(d['diversity']['overall']),fmt(d['diversity']['within_macro']),d['diversity']['within_pockets']] for g,a,la,d in labels()])
    add('新颖度以实际净化 CD 与 GEOM 训练池并集为共同参照，分别按 InChIKey 前 14 位、去手性 Murcko 逐分子计数，空骨架作为同一类。重复生成仍计入分母。多样性取 1 减两两 Morgan Tanimoto 均值，半径 2、2,048 位、忽略立体。口袋内先在每个至少有 2 个成功分子的口袋中计算，再等权平均。')
    add('## 3　Vina 同盒对接评分诊断')
    add(f"使用 Vina 1.2.5 和 Meeko 0.7.1，每个 CPU 任务单线程，种子 642014。蛋白只保留完整标准残基，Gasteiger 电荷，配体保持形式电荷并补氢，刚性大环。采用蛋白重原子包围盒中点，轴长为跨度加 12 Å 且至少 24 Å，网格间距 0.375 Å。Score 直接打分，Min 从原始姿态局部优化最多 200 步，Dock 从原始 PDBQT 独立全局搜索，exhaustiveness=8。三者为模型评分，单位 kcal/mol，越低越好。无实测结合常数或热力学稳定性的含义。")
    choice='全部通过分子' if budget['full'] else '每模型每口袋按种子顺序最先通过的 3 个分子，不足时全部纳入'
    add(f"以通过分子 MW 排序后十等分中点选取 10 个测速样本，MW 为 {min(x['MW'] for x in budget['pilot']):.1f}–{max(x['MW'] for x in budget['pilot']):.1f}。按 {budget['resources']['workers']} 个可用 CPU 工作进程估计 {budget['full_n']} 项全量 Dock 需 {budget['projected_seconds']/60:.2f} 分钟，预算 35 分钟。实际范围为{choice}与 100 份 native，合计 {budget['selected_n']} 项。10 个测速结果均直接计入全量，未重复对接。组装裸核按修饰配对协议计算 Score 与 Min。")
    missing=read('RECEPTOR_NA.json')['ids']
    add(f"受体准备失败的官方 ID 为 {ids(missing)}。按授权保留原 Meeko 命令，未强制指定残基模板。该口袋仍计入生成、合法性和药化分母。native 及两组任务的各项打分均缺失，评分统计只纳入有效值。局部评分已取得 {score['audit']['counts']['local_valid_score']}/{score['audit']['counts']['attempted']} 个有效结果，Dock 为 {score['audit']['counts']['global_valid_score']}/{score['audit']['counts']['global_requested']}。35 分钟预算按测速推算判定，实测用时见第 8 节。")
    add('数值列依次为均值 / 中位数。口袋宏汇总先求每个口袋的分子均值，再取这些均值的均值与中位数。Top-1 取各口袋计划内有效打分最低者，未取得有效分数的口袋不填零。'+('三种口径均为 Best-of-10。' if budget['full'] else 'Score 和 Min 为 Best-of-10。Dock 仅表示受限子集的最佳值，不能解释为 Best-of-10。'))
    for g in PANEL:
        add('### '+NAMES[g])
        rows=[]
        for m in MODES:
            n=groups[g]['native'][m]
            rows.append([MODEN[m]+' · native',n['n'],n['pockets'],du(n),du(n,True),'—','—','—'])
            for k in ARMLIST:
                d=metric(g,k,m);ha=metric(g,k,m+'.HA')
                rows.append([MODEN[m]+' · '+LABEL[k],d['n'],d['pockets'],du(d),du(d,True),du(metric(g,k,m+'.top1')),pct(ha['mean'])+' / '+pct(ha['macro_mean']),value(g,k,m+'.vs_native')])
        table(['模式与方法','n','口袋','分子汇总','口袋宏汇总','Top-1','HA 分子 / 宏','相对 native'],rows)
    add('HA 只统计同一口袋、同一打分模式下严格低于 native 的比例。相对 native 为生成减参考的分子平均差。有效配对数见 SCORING_OFFICIAL100.json。')
    add('### 修饰的配对变化和优化后复核')
    table(['面板与方法','全配对 n','ΔScore','ΔMin','新增修饰 n','ΔScore 新增','ΔMin 新增','Min 后通过 / n','立体未变'],
        [[la,metric(g,a,'min.delta')['n'],value(g,a,'score.delta'),value(g,a,'min.delta'),metric(g,a,'min.delta_added')['n'],value(g,a,'score.delta_added'),value(g,a,'min.delta_added'),count(round(metric(g,a,'full.optimized_valid')['mean']*metric(g,a,'full.optimized_valid')['n']),metric(g,a,'full.optimized_valid')['n']),frac(g,a,'full.unchanged_stereo')] for g,a,la,d in labels()])
    add('Δ 为完整分子减同槽裸核，负值表示打分降低。优化后单独复核碰撞、角度、区域、刚体、跨片段键长和方向及立体一致性。局部优化可能改变内部几何。Min 主表保留所有有效评分，复核结果作为独立质量诊断。')
    add('优化前，4a-B 的 816 个和 R1 的 818 个有效打分完整分子全部通过独立几何复查。优化后各有 710、701 个通过，立体 SMILES 均未改变。4a-B 出现 2 对蛋白、2 对分子内碰撞，其中涉及新增原子的各 1 对。R1 出现 0 对蛋白、1 对分子内碰撞，后者涉及新增原子。另有 49 / 58 个分子超出原区域，34 / 32 个超出刚体重拟合容差，40 / 36 个方向不合格，标签可重叠。下文生成阶段的零新增碰撞只针对原始结构。')
    add('## 4　同口袋配对比较')
    add('所有差值均为 R1 减 4a-B。每层用种子 642011 整组有放回抽取口袋 2,000 次，同一口袋的全部种子、两模型与参考一起移动。方括号内为百分位 95% 区间，未做多重比较校正。区间跨零时不能判定方向，区间也不涵盖训练种子的随机性。')
    add('![两组主要指标的配对差和区间](PAIRED_FOREST.svg)')
    keys=[('完整通过率','success'),('Pass@3','pass3'),('Pass@10','pass10'),('严格通过率','strict'),('严格 Pass@10','strict_pass10'),('分子新颖度','full.molecule_novel'),('骨架新颖度','full.scaffold_novel'),('Score HA','score.HA'),('Min HA','min.HA'),('Dock HA','dock.HA')]
    table(['概率差，百分点']+[SHORT[g] for g in PANEL],[[label]+[comparison(g,k,pp=True) for g in PANEL] for label,k in keys])
    keys=[('总体多样性','diversity.overall'),('口袋内多样性','diversity.within_macro'),('QED','full.QED'),('SA_norm','full.SA_norm'),('MW','full.MW'),('LogP','full.LogP')]+[(MODEN[m],m) for m in MODES]
    table(['按分子估计或指定统计量']+[SHORT[g] for g in PANEL],[[label]+[comparison(g,k) for g in PANEL] for label,k in keys])
    table(['口袋层与打分','两组各自口袋宏差','共同口袋 n','共同口袋均差','共同槽 n','同 ID 与种子均差'],
        [[SHORT[g]+' · '+MODEN[m],comparison(g,m,'macro_mean'),z['common_pocket_difference']['n'],ci(z['common_pocket_difference']),z['matched_slots']['n'],ci(z['matched_slots'])] for g in PANEL for m in MODES for z in [paired[g]['metrics'][m]]])
    add('共同口袋比较仅保留两组均有有效评分的 ID，各组在该口袋内取自己的平均值。同槽分析还要求同一预定种子，条件集合更窄。完整结果与药化、Top-1、中位数、碰撞等指标的区间见 [配对表](PAIRED_CI.csv)。')
    add('R1 的全局 Dock 变化在 98 个共同口袋、697 个同种子有效配对中方向一致。双未见组按分子和口袋宏平均时结果也偏向 R1，但限制到 242 个共同槽后区间跨零。原缺库组的 Dock 差值同样无法确定方向。重新对接允许改变姿态，单独的 Dock 改善不能证明原始位姿更准确。R1 的平均 LogP 上升 0.906，不能排除分子组成差异对评分的影响。')
    add('Arm A 在实际新增修饰的配对分子中使两组 Score 均值分别降低 0.107 和 0.187 kcal/mol，Min 均值分别降低 0.139 和 0.173 kcal/mol。这里比较同一条轨迹修饰前后评分，刻画的是通过门控的分子上的变化。')
    add('## 5　失败归因')
    table(['面板与方法','提议失败','组装失败','修饰失败','最终失败','W1 触发 / 采用','裸核蛋白 / 内部碰撞','新增蛋白 / 内部碰撞'],
        [[la]+[d['failure']['status'].get(k,0) for k in ('fail_proposal','fail_assembly','fail_decoration','fail_final')]+
         [str(d['counts']['trigger'])+' / '+str(d['counts']['adopt']),str(d['contacts']['bare_contacts.protein']['pairs'])+' / '+str(d['contacts']['bare_contacts.intra']['pairs']),str(d['contacts']['final_contacts.new_protein']['pairs'])+' / '+str(d['contacts']['final_contacts.new_intra']['pairs'])] for g,a,la,d in labels()])
    add('碰撞列统计可检查结构的原子对数量。各失败槽可有多个物理失败标签，下表不能按行直接相加。未建立完整结构的失败保留在全槽分母。')
    tags=['disconnected','pocket_clashes','nonbond_clashes','hard_overlaps','short','long','n_targets_bad','bad_direction','escaped','severe_motion_guard']
    table(['面板与方法','断连','蛋白','分子内','硬重叠','短键','长键','目标键长','方向','逃逸','运动保护'],
       [[la]+[d['failure']['failed_labels'].get(k,0) for k in tags] for g,a,la,d in labels()])
    add(read('INTERPRETATION.json')['failure'])
    add('## 6　输入、历史暴露与解释边界')
    add('100 个官方 ID 分别对应 100 份唯一口袋哈希。原始 SQLite 收录 76 份，全部重建后张量、原子及参考系逐位一致。其余 24 份使用同一冻结函数从受体 PDB 生成，含触发既有恢复逻辑的 ID 19。v5 最终历史覆盖按冻结清单为 73 多片段、4 单片段及 23 原缺库。原缺库与严格双未见交集有 '+str(len(set(audit['groups']['strict'])&set(audit['groups']['missing23'])))+' 例，三张表不构成互斥划分。')
    add('ID 0、1、2 纯蛋白测试的配体字段篡改与 SE(3) 刚体变换最大差均为 0.0。以蛋白坐标构建 FP64 参考轴，固定 t=1.0 和口袋哈希派生的边参考系随机流，由 GPU 3 一次性缓存 100 份 FP32 特征。后端只收到合法袋、蛋白图及元素、独立随机种子和冻结协议。')
    def ct(d):
        if d.get('unknown'):return '未知' if not d.get('exposed') else str(d['exposed'])+'+'
        return '—' if d.get('not_applicable') else str(d.get('exposed',0))
    names=['Proposer_CD_train','Proposer_GEOM_train','Proposer_CD_selection','Proposer_GEOM_selection','C0_train','C0_selection','C1b_CD_train','C1b_GEOM_train','C1b_CD_selection','C1b_GEOM_selection','Deco_ArmA_train','Deco_ArmA_selection','SigmaDock_train','SigmaDock_selection']
    table(['历史数据源','口袋 SHA','规范父体','InChIKey-14','Murcko','靶点标识','PDB'],
        [[n]+[ct(audit['summary'][n][k]) for k in ('pocket','parent','inchi14','scaffold','target','pdb')] for n in names])
    add('表内为 100 个 ID 中命中的个数。4a-B 使用 CD 与 GEOM，R1 使用 CD。靶点取目录前两段，PDB 取受体主名，不能推出不存在序列相近的靶点。严格双未见要求提议器训练并集、C0、C1b 及 Arm A 已核验训练记录均未命中规范父体、InChIKey-14 和去手性 Murcko。计入已知选模集后为 '+str(len(audit['groups']['strict_including_known_selection']))+' 例。SigmaDock 历史训练与选模、C0 完整选模名单及模板来源存在未知项。先前项目还评估过部分官方数据，因此不能把这 37 例扩展解释为所有上游选择均完全盲测。')
    add('原缺库 ID 为 '+ids(audit['groups']['missing23'])+'。')
    add('严格双未见 ID 为 '+ids(audit['groups']['strict'])+'。')
    add('## 7　世界坐标案例')
    add('每个模型独立选择 5 个不同口袋，依次在双未见、原缺库、双未见、原缺库、全体中选取，空集才退到剩余全体。优先有新增修饰的通过分子，再按 Min 相对 native 的差、Min、ID 和预定种子序号升序。案例用于展示，未参与调参或模型选择。')
    table(['案例','种子','原缺库','双未见','新增','Min','Δnative','最大回读误差 Å'],
          [[f"[{LABEL[x['method']]} · {x['id']}]({x['folder']}/metadata.json)",x['seed'],'是' if x['missing'] else '否','是' if x['strict'] else '否',x['added'],fmt(x['min']),fmt(x['delta_min']),fmt(x['max_error_A'],7)] for x in cases])
    add('每组包含 bare_assembled.sdf、e2e_decorated.sdf、native_ligand.sdf 和 metadata.json。无人工映射号，按原子索引比较元素、同位素、电荷、键、立体 SMILES 与坐标。30 份文件的最大逐原子欧氏回读误差为 '+fmt(max(x['max_error_A'] for x in cases),8)+' Å。该数值只衡量文件导出一致性。')
    add('## 8　复核与复现')
    add('固定种子顺序为 '+ids(SEEDS)+'。每槽按 2–10 核、布局总数 ≤250,000、搜索节点 ≤25,000、最多 8 次提议筛选，接受首个具有独立复核 Witness 的袋。Witness 只用于可行性筛选。4a-B 与 R1 的实际提议数分别为 '+str(gen['summary']['4a-B']['proposals'])+' 和 '+str(gen['summary']['R1_CD_Reg']['proposals'])+'。两条单卡进程独立运行，禁用 TF32、AMP、cuDNN benchmark，启用确定性算法。')
    add('第一次 CPU 预检将全部节点的 element 行数误与实体 4 数量比较，停止后保留在 incident_01，修正为核对全部节点行数并单独计数。特征提取结束后 GPU 3 瞬时利用率仍为 43%，原门控阻止生成，记录见 incident_02。双卡重新通过原门限后复用缓存启动。统计开发期还修复了合成数据空重采样的中位数索引，记录见 incident_stats_dev 和 STAT_TESTS.json。上述情况没有重复运行官方生成槽。')
    add(read('INTERPRETATION.json').get('incidents',''))
    add('从仓库根目录运行下列只读校验。原始任务、提议与冻结参数指纹分模型存放。Vina 每个输入的评分项、后验门控和缺失原因见 VINA_DETAILS.jsonl.gz。每个口袋的分母和口袋均值见 [PER_POCKET.csv](PER_POCKET.csv)。制表数据见 [TABLES.csv](TABLES.csv)、[PAIRED_CI.csv](PAIRED_CI.csv)。')
    add('~~~sh\n(cd runs/v6_5_official100_denovo && sha256sum --quiet -c ARTIFACTS.sha256)\n~~~')
    add('仓库基线为 main 的 afdffe5acfffa94cb5ac0f4349e041b5f8431c3f。两张 A100-SXM4-80GB 分别运行 4a-B（物理卡 3）与 R1（物理卡 4），启动时均使用 1 MiB、利用率 0%。运行时 PyTorch 2.11.0+cu128 每个进程仅见一个 cuda:0。主程与救援分别耗时 4,004 / 736 秒和 4,031 / 772 秒。两条进程并发运行，以上用时不相加。')
    add('本次实际执行顺序为 code/run.sh、门控后 code/generation.sh、code/score.sh、按授权从 code/score_na.sh 续评分，最后在 code/env.sh 环境中用指定 Python 执行 code/check_stats5.py、code/stats5.py、code/report5.py 和 code/final5.py。入口拒绝覆盖已存在的实验。复核只使用已保存记录。外部大缓存、历史权重、原始数据和凭据均未提交。上述文件依赖 INPUT_LOCK.json 的原始资产及对应主机环境。')
    text='\n\n'.join(l for l in lines if l).replace('；','。')+'\n'
    write('REPORT_V6_5_OFFICIAL100_ZH.md',text)
if __name__=='__main__':execute('report',report)
