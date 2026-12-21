"""Render the Chinese seal from the locked analysis, retaining the denominators."""
from locked import *
from figure import draw,LABELS,GROUPS
from estimate import LABELS as FULL
NAME=dict(zip(FULL,LABELS))
PCT={'success','strict','pass3','pass10','strict10','clash75','molecule_novel','scaffold_novel'}
COLS='方法 完整% 严格% P@3% P@10% 严@10% 软碰撞% E85 E90 最近Å Score Min Dock QED SA 新分子% 新骨架% 口袋内多样性'.split()
n,b,c,d=ARMS
PAIRS=[(b,'v7-final'),(n,'v7-final'),(d,'v7-final'),(b,n),(c,'v7-final'),(d,c),(d,b)]
def fmt(v,k=''):
    if v is None:return 'NA'
    if k in PCT:return f'{100*v:.1f}'
    if k in ('QED','within_macro'):return f'{v:.3f}'
    return f'{v:.2f}'
def report():
    lock=sealed()
    s=read('SUMMARY.json')
    dg=s['diagnostics']
    sc=s['scoring']
    gate=s['gate']
    fixed(R/'SLOTS.csv',s['checks']['slot_sha'])
    fixed(R/'PAIRED_CI.csv',s['checks']['paired_sha'])
    with (R/'PAIRED_CI.csv').open() as f:
        pairs={(x['panel'],x['comparison'],x['reference'],x['scope'],x['metric']):x for x in csv.DictReader(f)}
    def cell(g,a,b,k):
        scope='endpoints' if k in METRICS[:5] else 'common_pass'
        r=pairs[g,a,b,scope,k]
        if not r['delta']:return 'NA'
        scale=100 if k in PCT else 1
        def number(z):
            v=float(r[z])*scale
            if v==0:return '0.00'
            return f'{v:+.3f}' if abs(v)<.005 else f'{v:+.2f}'
        return '{} [{}, {}]'.format(*(number(z) for z in ['delta','delta_lo','delta_hi']))
    draw(s)
    text=[]
    def p(v):text.extend([v,''])
    def table(head,lines):
        if isinstance(head,str):head=head.split()
        text.extend(['| '+' | '.join(head)+' |','|:---|'+'---:|'*(len(head)-1)])
        for row in lines:
            check(len(row)==len(head),'table width')
            text.append('| '+' | '.join(map(str,row))+' |')
        text.append('')
    p('# U1 单检查点盲测封箱 · CrossDocked 100')
    p((R/'code/conclusions.md').read_text().strip())
    p('![四级历史基线与四个 U1 臂的通过率、软碰撞和 Vina 代理指标](PROGRESSION_U1.svg)')
    p('## 比较方法')
    p('B 逐槽使用官方 R1 初始袋，C 只从蛋白图自提袋。NN 和 A3 共享各自面板的 17 步无外力主轨迹。NN 在编辑回拨时也关闭手写外力。A3 沿用 v6-6a 的触发条件和 M 档后缀，仅在触发的后缀中引入 0.90 倍 Bondi 软排斥。四臂均运行 U1 内置编辑器和 D2。')
    p('完整通过沿用装配、物理、化学有效性与硬碰撞门控。严格通过另要求至少新增一个取代基。失败槽留在分母。P@3、P@10 和严@10 分别统计既定顺序前 3、10、10 个槽至少一次相应通过的口袋比例。两个子面板沿用归档 ID，存在重叠。')
    p('几何与药化指标取各自完整通过集的均值。软碰撞指某个配体重原子与蛋白节点的距离小于两者 Bondi 半径和的 0.75 倍，含实体 5 的 Cα。E85 与 E90 为相应比例下正重叠量的平方和（Å²）。最近距离为每个分子到蛋白的最短距离。能量取通过槽非缺失值的均值，单位 kcal/mol。')
    p(f'分子新颖度依据去手性 InChIKey 前 14 位，骨架依据去手性 Murcko。沿用 v7-final 的 CD 与 GEOM 并集，共 {dg["training_union"]["inchi14"]:,} 个分子键、{dg["training_union"]["murcko"]:,} 个骨架键。多样性为各口袋内通过分子两两 Morgan（半径 2、2,048 位、无手性）Tanimoto 距离均值，再等权平均至少有两个通过分子的口袋。')
    p('差值均为前者减后者。完整和严格通过用所有槽，软碰撞与能量用双方共同通过且该项均可测的槽。前三项差值单位为百分点。每个面板用随机种子 642011 有放回抽取口袋 2,000 次，保留每个口袋全部种子和臂间配对，报告百分位 95% CI。比较未作多重检验校正。各自通过集的差值另见 PAIRED_CI.csv 的 own_pass 行。')
    for group,name in GROUPS.items():
        arms=s['panels'][group]['arms']
        p('## '+name+' 个口袋')
        table(COLS,[[NAME[a]]+[fmt(arms[a]['metrics'][k]['mean'][0],k) for k in METRICS] for a in FULL])
        p('**配对差值与 95% CI**')
        rows0=[]
        for a,b in PAIRS:
            nr=pairs[group,a,b,'common_pass','clash75']['n_cmp']
            nv=[pairs[group,a,b,'common_pass',k]['n_cmp'] for k in ENERGY]
            rows0.append([NAME[a]+' − '+NAME[b],nr,'/'.join(nv)]+[cell(group,a,b,k) for k in ['success','strict','clash75',*ENERGY]])
        table('比较 共同通过 S/M/D槽数 Δ完整 Δ严格 Δ软碰撞 ΔScore ΔMin ΔDock',rows0)
    p('## 生成审计')
    p('D0 只做诊断。新增软碰撞指修饰后相对于同一裸核增加至少一对 0.75 倍 Bondi 碰撞。“同核 D0”固定 D2 最终选择的裸核，排除两档回滚决定不同的影响。斜线后为相应分母。')
    rows0=[]
    for a in ARMS:
        z=dg['panels']['all'][a]
        rows0.append([NAME[a],f"{z['D0_new']}/{z['D0_pass']}",f"{z['D0_same_core_new']}/{z['D0_same_core_n']}",
            f"{z['D2_new']}/{z['passed']}",f"{z['D0_all_valid_new']}/{z['D0_all_valid']}",f"{z['D2_all_valid_new']}/{z['D2_all_valid']}",z['D0_other_edit'],z['no_ring_sites']])
    table('方法 D0新增 同核D0新增 D2新增 D0全部可测新增 D2全部可测新增 回滚决定不同 最终无环位点',rows0)
    p('从世界坐标独立复算了 7,908 条可测记录。四臂的完整通过槽中，D0、D2 均未引入软碰撞。纳入未通过但有结构的槽后，C 组两臂各有一次 D0 新增碰撞，均为槽 605，各增加 1 对，D2 均为零。不能据此把通过集的全部碰撞改善归因于 D2。')
    p('编辑器阈值 0.75，候选须满足概率优势和成树约束。回拨从第 6 步起执行 11+9 步。触发但无更优可行核时不进入换核尝试。')
    table('方法 编辑前通过 尝试 接受 回滚 救回 通过变失败 最终通过 原袋运行后缀',[
        [NAME[a]]+[dg['panels']['all'][a][k] for k in ['before_pass','tried','accepted','rollback','rescued','lost','passed','suffixes']] for a in ARMS])
    p('### C 组可行性与重复检查')
    p('温度 0.85、top-p 0.90、至多 8 次、成树预算 25,000。失败不补种。按排序后的片段 ID 多重集统计编辑前的可行袋。')
    rows0=[]
    for k,v in dg['proposals'].items():
        rows0.append([GROUPS[k],v['n'],f"{v['first']} ({v['first']/v['n']:.1%})",f"{v['valid']} ({v['valid']/v['n']:.1%})",
            v['n']-v['valid'],v['unique'],v['top_frequency'],v['unique_fragments'],f"{v['pocket_unique_mean']:.2f}",v['one_or_zero']])
    table('面板 槽数 首提可行 最终可行 失败 不同袋 最高频次 不同核 每口袋不同袋 ≤1袋口袋数',rows0)
    p('## 基础几何与立体化学')
    p(f'使用 PoseBusters {dg["versions"]["posebusters"]} 的距离几何与 RDKit 化学检查模块，按 dock 配置检查原位通过分子。键长与键角距离界限容差各 25%，内部碰撞容差 30%。硬碰撞另按蛋白距离 <1.50 Å、配体内排除直接成键后距离 <1.60 Å 计算。异常计数为受影响的槽数。')
    rows0=[]
    for a in ARMS:
        z=dg['panels']['all'][a]
        g=z['geometry']
        rows0.append([NAME[a],z['passed'],g['bad_bonds'],g['bad_angles'],g['pb_clashes'],g['hard_protein'],g['hard_intra'],
                 fmt(g['min_nonbond_min_A']),fmt(g['min_nonbond_median_A']),g['valence_ok'],g['stereo_ok'],
                 g['undefined_centers'],g['geometry_joint_pass']])
    table('方法 通过数 键长异常 键角异常 PB内碰撞 蛋白硬碰 内部硬碰 非键最小Å 非键中位Å 价态有效 立体一致 未指定中心 联合通过',rows0)
    p('从生成的 3D 坐标重新指派立体信息，比较异构 SMILES，另列有未指定四面体中心的槽数。没有原生配体对照，无法推断绝对构型与实验真值一致。联合通过要求三项距离几何检查、两项绝对距离检查、RDKit 化学检查、价态和立体一致均通过。未指定中心单列。本次只覆盖所列 PoseBusters 模块，未执行完整套件。几何审计不参与生成或选模。')
    p('## 评分与封箱证据')
    p(f'所有 {sc["passes"]:,} 个 D2 通过槽按口袋哈希与规范化 MolBlock 去重为 {sc["unique"]:,} 个唯一任务，合并 {sc["deduplicated"]:,} 次重复。其中新算 {sc["unique_by_source"].get("new",0):,} 个，按相同受体、相同世界坐标二进制摘要及未取整坐标、图与立体哈希复用 v7-final {sc["unique_by_source"].get("v7-final",0):,} 个，ID 24 缺受体的唯一任务 {sc["unique_by_source"].get("NA24",0)} 个。全部 100 个盒子都从蛋白坐标复算一致。原归档 ID 24 的 receptor_sha 为 null，另外 99 份受体文件的 SHA-256 全部一致。ID 24 的 10 个槽仍计入每种方法的生成统计，能量记 NA，未制备替代受体。')
    p(f'CPU 使用 Vina {sc["versions"]["vina"]}、Meeko {sc["versions"]["meeko"]}，{sc["worker"]["capacity"]["workers"]} 个并发工作进程，每个 Vina 实例 1 核，随机种子 642014，网格间距 0.375 Å。Score 为原位分，Min 最多优化 200 步，Dock 从原始 PDBQT 独立重对接，搜索强度 8。三者均为计算代理指标，不能替代结合、选择性或活性实验。')
    table('方法 通过 Score有效 Min有效 Dock有效 ID24缺失 复用槽',[
       [NAME[a],v['passed'],*[v['finite'][k] for k in ENERGY],v['source'].get('NA24',0),v['source'].get('v7-final',0)]
       for a,v in sc['arms'].items()])
    p(f'唯一权重为 runs/u1_unified_smallmol/best_unified.pt，SHA-256 为 {MODEL_SHA}。训练、调参和选模次数均为 0。Gate-0 全量核对 1,000 个 B 袋及先验，三类口袋各 3 次刚体变换，最大 SE(3) 误差 {gate["max_se3"]:.3g}，世界坐标回写最大误差 {gate["world_max_A"]:.3g} Å，均小于 10⁻⁴。')
    p('Vina 对部分大盒子给出搜索空间体积超过 27,000 Å³ 的提示，保留原盒子与搜索强度。RDKit 在部分含硫分子的几何检查中报告 UFF 原子类型提示，所列距离几何和化学检查均返回结果。')
    p('各 GPU 进程只加载同一份 U1 权重，使用 FP32 确定性模式并关闭 TF32。GPU 3 先跑 B。GPU 4 空闲后先跑 C，B 结束后 GPU 3 加入 C。每卡三个独立 C 进程，逐槽独占锁防止重复。C 进程禁读 R1。历史训练索引中的分子键和骨架键仅用于冻结后的新颖度统计。')
    p('首次运行的轨迹临时文件重命名被误拦。保留现场后只开放本次运行的指定写路径，复跑 Gate-0。B 槽 661 的裸核没有环位点，原修饰调用自动重试三次后停下。沿用 v6-4a 与 v7-final 的 no_ring_sites 规则，空位点直接保留裸核，记零添加、非严格通过，仍执行物理门控和编辑回滚。主轨迹与裸核摘要未变。详见 RECOVERY.json。')
    p(f'生成锁 SHA-256 为 {sc["lock"]}。封存后先释放两张 GPU，锁定案例索引，再进行 CPU 分析。历史四级数据来自 v7-final 的生成分子逐槽表，所有展示指标经复算核对归档。未访问原生参考配体。')
    p('SLOTS.csv 含八种方法共 8,000 行，以槽号、口袋 ID 和种子配对。SLOT_DELTAS.csv 给出 22 组比较的逐槽差，碰撞与能量只在双方通过且数值可用时计算。SUMMARY.json 提供各指标分母和区间，AUDIT.json 含三张面板的明细。')
    p('## 世界坐标案例')
    p('在普通、仅缺库、仅严格双未见三类口袋中，分别取按槽序首个四臂均通过的槽，在评分前固定。每个文件按 B_NN、B_A3、C_NN、C_A3 排列，每臂先裸核后最终分子。')
    for item in read('CASE_INDEX.json')['cases']:
        text.append(f'- [口袋 {item["id"]}，槽 {item["slot"]}，种子 {item["seed"]}]({item["file"]})，SDF 回读坐标最大绝对误差 {item["max_abs_A"]:.3g} Å。')
    write('REPORT_U1_OFFICIAL100_ZH.md','\n'.join(text)+'\n')
if __name__=='__main__':report()
