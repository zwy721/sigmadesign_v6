from checks import *
REPORT='REPORT_V3_S0_DYNAMIC_EDITOR_DIAG_ZH.md'
def rows(file):
    with (R/(file+'.csv')).open() as f:return list(csv.DictReader(f))
def one(source,**keys):
    a,=[r for r in source if all(r[k]==str(v) for k,v in keys.items())]
    return a
def pct(v):return f'{float(v)*100:.1f}%'
def fmt(v):return f'{float(v):.4f}' if v!='' and v is not None else '—'
def report(g,h):
    summary=rows('SUMMARY_DELETE_S0')
    ci=rows('PAIRED_CI_DELETE_S0')
    att=rows('DELETE_ATTRIBUTION_SUMMARY_S0')
    sub=rows('SUBPOCKET_SUMMARY_S0')
    out=[]
    emit=out.append
    def table(header,body):
        emit('| '+' | '.join(header.split())+' |')
        emit('|'+'---|'*len(header.split()))
        for r in body:emit('| '+' | '.join(map(str,r))+' |')
        emit('')
    def pick(arm,t=1,policy='protected',panel='ALL',selector=SEL[0],scope='tier',metric=None):
        return one(summary if metric is None else ci,arm=arm,tier=t,policy=policy,panel=panel,selector=selector,scope=scope,
                   **({} if metric is None else dict(metric=metric)))
    def interval(x):
        return fmt(x['delta'])+' ['+fmt(x['ci95_low'])+', '+fmt(x['ci95_high'])+']'
    best=g['best']['arm']
    emit('# SigmaDesign V3 Stage 0｜动态编辑器零训练诊断\n')
    emit(f"**Stage 1 Delete　{g['decision']}　·　Tier-2 附加项　{g['tier2_bonus']}　·　Stage 2 Add　{h['decision']}**\n")
    emit(f"按预注册规则，Rule-Top1 的 {best} 在 72 个内部失败槽中救活 {g['best']['rescued']} 个端到端 PB22，D1+C2 与 D2 的数量均过线。六组救活集的 LE 中位数均高于 −0.25，未通过质量底线。Oracle 的单臂上限为 26/72。C2 成功槽中有 {h['covered']}/73 个存在符合几何定义的开放出口，支持进入 Add 验证阶段。这里没有训练或验证新增片段的结合收益。\n")
    emit('## 1　输入与归因\n')
    emit('仅使用 60 个开发口袋。D1 与 C2 共享 30 个口袋，D2 另有 30 个，每口袋 3 个种子。总计 270 槽，198 内过，172 端到端通过。主权重 B-1 EMA 5000，训练步、参数修改、选模均为 0。各臂共享固定资产和种子。完整时间网格与单槽逐步回放见 GATE0.json，主判据见 PREREGISTERED_GATES.json。\n')
    t=[]
    for p in PANEL:
        a,b,c=[one(att,panel=p,slot_group=x,failure_type='all') for x in ['fail_internal','ok_pb22_fail','ok_pb22_pass']]
        t.append([p,a['n'],a['any_deletable'],a['local_leaf'],a['local_orphan'],b['single_leaf_localizable']+'/'+b['n'],c['zero_contact_solvent']+'/'+c['n']])
    table('面板 内败 可删 内败全定位叶 全定位孤点 内过PB失败全定位 PB成功零接触叶',t)
    emit('内部失败中方向错误 39 槽、逃逸 29 槽、断连 8 槽，可重叠。对照 assess.quality、rawscore、geom 和 m33c.risk 逐槽复核。边、碰撞对按涉及的片段各记一次，同片段内只记一次，所以片段值不可跨片段直接求和。n_engine_fail_flags 计具体失败事件，断连单列，由删后连通性和孤点判据处理。单片段全定位要求该片段涉及全部事件，且删后连通、求解可行。附加原子归挂载片段。PB 的两项整分子能量问题含一项缺测，不分摊到原子。\n')
    a=one(att,panel='ALL',slot_group='ok_pb22_pass',failure_type='all')
    emit('端到端成功槽按有、无零接触可删叶分组。两组 Score / LE / heavy 均值分别为 '+ ' 和 '.join(' / '.join(fmt(a[k+'_tail'+j]) for k in ('Score','LE','heavy')) for j in ('1','0'))+'。前组只有 4 槽。\n')
    emit('## 2　Delete 救活与代价\n')
    emit('Tier-1 的分母固定为 11、54、7，12 槽无可删片段，按原值计。按孤点、失败事件数、碰撞对、碰撞能、最小蛋白距离降序，最后按片段序号升序。Direct 调用末端第 17 步 LinkerHead，116/116 保持存活子图的成键原子对。Gentle 从第 8 步（t=0.148778）运行 9 步，Rewind6 从第 6 步运行 11 步。按生产路线决定 W，再做 DecorIntra。Tier-1 只接收内部通过结果。没有内部通过或 PB22 通过回退。\n')
    emit('**Oracle-Leaf 仅为有限候选的诊断上限，禁止当作可部署成绩。** 每臂仅对保护后仍未端到端通过且有多个可疑候选的槽追加至多 3 个，按原排名取首个通过者，否则沿用 Top1。未跨臂拼接。下表仅在各臂 Tier-1 端到端救活集上统计质量。\n')
    table('口径 机制 D1 C2 D2 合计 LE中位 Score QED SA 达标',[[a['selector'],a['arm'],*[pick(a['arm'],panel=p,selector=a['selector'],scope='rescued_PB22')['n'] for p in ['D1','C2','D2']],a['rescued'],*[fmt(a[k]) for k in ['median_LE','Score','QED','SA']],'是' if a['quality_pass'] else '否'] for a in g['arms']])
    emit('门槛要求同臂 D1+C2 ≥ 3/18、D2 ≥ 10/54，救活集同时满足 LE 中位数 ≤ −0.25、Score 均值 ≤ −5.0、QED ≥ 0.50、SA ≤ 4.0。Score 单位 kcal/mol，LE 为 Score 除以重原子数，两者越负越好。Oracle 也未通过质量要求，故两个条件分支均不成立。\n')
    emit(f'按救活总数列出 Rule-Top1 的 {best} 分面板结果。D2 的救活分子更大，LE 中位数和 QED 均未过线，D1 和 C2 通过四项质量检查。门控使用合并救活集，C2 只有两例。\n')
    t=[]
    for p in PANEL:
        x=pick(best,panel=p,scope='rescued_PB22')
        t.append([p,x['n'],*[fmt(x[k]) for k in ['heavy','median_LE','Score','Min','Dock','QED','SA']]])
    table('面板 救活 heavy LE中位 Score Min Dock QED SA',t)
    emit('### Tier-1 单独启用时的全开发面板变化\n')
    emit('仅列 Rule-Top1 单调保护结果。每格为变化量和配对 95% 区间，率用 0–1 比例。化学与能量指标按各臂内过槽取均值，k 按全部槽取均值。新增成功分子会改变均值的样本构成。\n')
    table('指标 基线 '+' '.join(ARMS.values()),[[k,fmt(pick(best,scope='panel',metric=k)['baseline']),*[interval(pick(arm,scope='panel',metric=k)) for arm in ARMS.values()]] for k in METRICS])
    emit('Gentle 将端到端 PB22 从 172/270 提高到 194/270，增量 8.15 个百分点。条件通过率、平均 Score、LE、QED 和 SA 的差值区间均跨零。总体均值不能替代救活集的质量门控。\n')
    emit('每面板按 30 个口袋配对重采样 2,000 次，种子 642011。合并面板保留 D1/C2 的共同口袋，独立重采 D2。条件指标分母为零的抽样不计，有效次数见 PAIRED_CI_DELETE_S0.csv。区间跨零或触零的差值不作显著性结论。未校正多重比较，开发集最佳臂只作描述。rescued_matched 限救活且原结构可评分的同槽，存在事后筛选。\n')
    emit('### Tier-2 和 Tier-3 独立诊断\n')
    emit('Tier-2 共 17 槽，D2 11、C2 6、D1 0。保护要求内过且 clash_pairs、E_total 同时严格下降。附加门控只看 D1+C2 的 6 槽，净增 > 0、零回退且 ΔLE ≤ +0.01。下表右三列是另一个独立子集，限定只删零接触叶（4 槽），保护只要求内部通过。\n')
    t=[]
    for a in ARMS.values():
        b=next(v for v in g['tier2_by_arm'] if v['arm']==a and v['selector']==SEL[0])
        c=pick(a,t=3,selector='Solvent-Top1')
        t.append([a,b['net'],b['losses'],fmt(b['delta_LE']),b['tier2_bonus'],fmt(c['delta_Score']),fmt(c['delta_LE']),c['joint']+'/4'])
    table('机制 T2净增 T2回退 T2ΔLE 附加项 尾巴ΔScore 尾巴ΔLE 尾巴PB通过',t)
    emit('Tier-2 的 Gentle 在 D1+C2 由 2/6 变为 6/6，D2 由 4/11 变为 9/11。前者样本均来自 C2，不能单独推断 D1。Tier-3 中两槽的全局首选并非零接触叶，另列 Solvent-Top1。D2 第 30 槽同时触发 Tier-2，复用相同结构。样本量只有 4，不能据此推断总体收益。SLOTS_DELETE_S0.csv 的 raw 与 protected 列分别给出无条件与单调保护结果，chosen 标记各口径采纳的候选。SUMMARY_DELETE_S0.csv 按面板、触发池、救活集合拆分。\n')
    emit('## 3　模板开放出口与未占用区域\n')
    emit('以裸核含氢、容量未满且未成键的模板端口为起点，同宿主方向余弦 > 0.95 去重。完整分子 4.5 Å 内的蛋白重原子视为已占用。净空取 1.5–8 Å 连续无撞网格的末点，步长 0.25 Å，首点碰撞记 1.25 Å。配体排除宿主及一键邻居。3.5、4.5 Å 中先取无撞、再取 5 Å 内未占用原子更多者，平局取 3.5 Å。边界沿用 escaped 的半径与最近蛋白判据，包围度按 64 条有限线段与 2 Å 蛋白球的交计算。\n')
    emit('主定义使用 2.2 Å 探针、4 Å 净空、至少 5 个未占用蛋白原子、包围度 ≥ 0.40，并要求探针无撞且通过边界。以下按出口计数，最后一列按槽计。\n')
    t=[]
    for cohort,p in [('internal','ALL')]+[('PB22',p) for p in PANEL]:
        a=one(sub,kind='primary',panel=p,cohort=cohort)
        t.append([p,cohort,a['ports'],*[a[k] for k in LABELS],a['true_slots']+'/'+a['n']])
    table('面板 集合 出口 Blocked 边界3.5–4 溶剂暴露 True-Subpocket 有真出口槽',t)
    a=one(sub,kind='primary',panel='C2',cohort='PB22')
    emit(f"C2 覆盖 {h['covered']}/73（{pct(h['coverage'])}），净空出口中真出口 {h['true']}/{h['clear']}（{pct(h['purity'])}）。有真出口且（heavy ≤ 24 或 Score > −6.5） 的槽共 {h['underoccupied']} 个，超过 15 槽门槛。以有真出口组减无真出口组，heavy、k、Score 均值差分别为 {h['delta']['heavy']:+.2f}、{h['delta']['k']:+.2f}、{h['delta']['Score']:+.3f}。这三项未触发门槛，无真出口组仅 4 槽。\n")
    t=[]
    for rad in ('2.0','2.2','2.5'):
        q=[x for x in sub if x['kind']=='sensitivity' and x['panel']=='C2' and x['cohort']=='PB22' and x['radius']==rad]
        check(len(q)==36,'grid')
        a0=one(q,min_clear=4.,min_unocc=5,min_enclosure=.4)
        t.append([rad,a0['true_slots'],pct(a0['purity']),*[pct(fn(float(x[k]) for x in q)) for k in ('coverage','purity') for fn in (min,max)]])
    table('半径 主阈值覆盖槽 主阈值纯度 最低覆盖 最高覆盖 最低纯度 最高纯度',t)
    emit(f"每个半径扫描 4×3×3 组阈值。C2 的 {a['H_sites']} 个裸核含氢位点中有 {a['uncovered_H_sites']} 个无模板方向，涉及 {a['slots_uncovered']} 槽。{a['decorated']} 个方向的宿主在成品上已修饰，保留标志。一个宿主可有多个方向，出口数不能直接视作独立腔体数。几何扫描未检验加片后的可合成性、结合能力或动力学。交叉表按精确 k、heavy 宽 5、Score 宽 1、LE 宽 0.05 的左闭右开区间统计。\n")
    emit('## 4　审计范围\n')
    emit('按追加授权共享物理卡 4、5、6，逐卡双锁、UUID 核验与进程监测。Gate-0 在 4 号卡完成。345 个计划项去重为 342 个实际分支，其中 D2/81 的 Oracle Gentle 删片 1 后断连，不能进入 W。对 339 个不同口袋与世界坐标哈希组合复用锁定评测协议，PoseBusters 0.6.5 dock 全 22 项、Vina 1.2.5 / Meeko 0.7.1、种子 642014。未变槽使用原总账，按原始分子补算缺少的化学列。历史写保护和复核限定于获准输入，未遍历禁区。')
    emit('\n### 复核入口\n')
    emit('在 v6 根目录执行 `bash runs/v3_s0_dynamic_editor_diag/code/start.sh 阶段名`。各阶段在独立 tmux 内异步运行，先核对 `.work/logs/阶段名.log` 通过再进入依赖阶段。基础执行顺序为 `gate → diag → audit → ports → tables → rule → score_rule → t3 → score_t3 → oracle → score_oracle → checks → validate → delete_tables → final`。本次还使用了 `fill5 / fill6` 补算、逐结构加锁的 CPU 队列以及三卡 Oracle 分片。复核当前封存结果可在本目录执行 `sha256sum -c ARTIFACTS.sha256`。')
    write(REPORT,'\n'.join(out)+'\n')
