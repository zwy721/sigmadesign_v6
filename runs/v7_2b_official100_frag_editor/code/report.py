"""Chinese report, paired intervals and compact vector plots."""
from closed import *
panels={'all':'全部 100','missing23':'原缺库 23','strict':'严格双未见 37'}
pol={BASE:'A3_D0',ACTIVE:'Active',CONS:'Cons',RESCUE:'RescueOnly'}
scopes={'own_pass':'各自通过','common_pass':'共同通过','adopted_paired':'已换核且双侧可评分'}
modes={'score':'Score','min':'Min','dock':'Dock'}
est=['mean','median','macro_mean','top1','HA']
def fmt(x,n=3):
    if x is None:return 'NA'
    return f'{x:.{n}f}'
def pct(x):return fmt(x*100,2)+'%' if x is not None else 'NA'
def diff(q,mult=1,n=3):
    return 'NA' if q['delta'] is None else f"{q['delta']*mult:+.{n}f} [{q['delta_lo']*mult:.{n}f}, {q['delta_hi']*mult:.{n}f}]"
def val(p,k,key,scope='endpoints',stat='mean'):
    return table[p,ACTIVE if k==BASE else k,scope,key,stat]
def rate(p,k,key):
    return pct(val(p,k,key)['base' if k==BASE else 'value'])
def figure():
    import html
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="695" viewBox="0 0 1060 695" role="img" aria-label="Paired differences for Active versus A3_D0">',
         '<rect width="1060" height="695" fill="#f7f9fc"/><g font-family="Inter,DejaVu Sans,sans-serif" fill="#142941">']
    def text(x,y,s,size=15,bold=False,color='#142941',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{html.escape(s)}</text>')
    def line(x,y,xx,yy,color,w=1):
        svg.append(f'<line x1="{x:.2f}" y1="{y}" x2="{xx:.2f}" y2="{yy}" stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>')
    text(36,43,'Active vs A3_D0',27,True)
    text(36,70,'Paired differences with 95% confidence intervals   /   2,000 pocket bootstrap samples',16)
    text(36,113,'PASS RATE     •     percentage points, higher is better',16,True)
    labs=['All 100','Missing 23','Double-unseen 37']
    cols=['#07685e','#3062a8','#995731']
    def block(data,top,step,ticks):
        xx=lambda v:334+364*(v-ticks[0])/(ticks[-1]-ticks[0])
        for r in ticks:
            x=xx(r)
            line(x,top-19,x,top+(len(data)-1)*step+16,'#8c9cb0' if not r else '#dae2eb',1.5 if not r else 1)
            text(x,top+(len(data)-1)*step+36,fmt(r,2),12,False,'#52667f','middle')
        for j,(name,q,m,col) in enumerate(data):
            y=top+j*step;text(38,y+5,name,15)
            if q['delta'] is not None:
                line(xx(m*q['delta_lo']),y,xx(m*q['delta_hi']),y,col,3)
                svg.append(f'<circle cx="{xx(m*q["delta"]):.2f}" cy="{y}" r="4.5" fill="{col}" stroke="white" stroke-width="1"/>')
            text(745,y+5,diff(q,m,2 if m==100 else 3),15,True,col)
    block([(lab,val(p,ACTIVE,'success'),100,c) for p,lab,c in zip(panels,labs,cols)],148,35,[-1,0,2,4,6,7])
    text(36,294,'VINA     •     kcal/mol, lower is better     /     99 usable receptors',16,True)
    data=[(label+'   /   '+modes[t],val('all',ACTIVE,t,scope),1,c) for scope,label,c in zip(scopes,['Own pass sets','Common passes','Accepted pairs'],cols) for t in MODES]
    block(data[:6],328,28,[-.6,-.45,-.3,-.15,0,.1])
    text(36,548,'ACCEPTED PAIRS     •     131 slots, expanded range',16,True)
    block(data[6:],580,29,[-3.5,-2.5,-1.5,-.5,0,.5])
    svg.append('</g></svg>')
    write('PAIRED.svg','\n'.join(svg)+'\n')
def report():
    global table
    lock=sealed()
    require(read('DONE_3.json')['estimates']==sha(R/'PAIRED_CI.csv') and read('DONE_4.json')['index']==sha(R/'CASE_INDEX.json'),'report inputs')
    table={(x['panel'],x['policy'],x['scope'],x['metric'],x['estimate']):x for x in read('ESTIMATES.json')}
    su=read('PANEL_SUMMARY.json');sc=read('SCORING.json');cases=read('CASE_INDEX.json');ut=read('UNIT_TESTS.json')
    figure()
    doc=[]
    def para(x):doc.extend([x,''])
    def tab(headers,records):
        doc.append('| '+' | '.join(headers)+' |')
        doc.append('|---'+'|---:'*(len(headers)-1)+'|')
        for row in records:doc.append('| '+' | '.join(str(x) for x in row)+' |')
        doc.append('')
    main=su['all'][ACTIVE]
    audit=read('FINAL_AUDIT.json')
    require(audit['verified'] and sc['counts'][BASE]['pass']==sc['counts'][BASE]['reuse'] and not sc['counts'][BASE].get('edited',0),'baseline count')
    sc['counts'][BASE]['edited']=0
    para('# SigmaDesign v7-2b · Official CrossDocked 100 单次盲测')
    para(f"预登记主方案 **V7_Edit_Active** 将完整通过数从 835 提高至 **{main['pass_count']}/1,000**，救回 {main['rescues']}/165 个失败槽，覆盖 {main['rescued_ids']} 个 ID，原通过槽退化 {main['lost']}/835。完整通过率的配对变化为 **{diff(val('all',ACTIVE,'success'),100,2)} 个百分点**。")
    para('**改善主要体现在完整通过、蛋白接触和局部评分。** 软碰撞率从 15.93% 降至 12.51%。826 个双方均可评分的共同通过槽中，Score 与 Min 分别平均降低 0.400 和 0.186 kcal/mol。Dock 平均降低 0.017 kcal/mol，配对区间包含零。当前数据不足以确认全局重对接改善。')
    para('**代价与适用范围。** Active 的 SA_norm 提高，QED、分子与骨架新颖度、总体及口袋内多样性均有下降。完整通过零退化只约束原通过槽的二元状态，不能保证每个槽的修饰、能量或药物化学性质均改善。RescueOnly 保留所有原通过分子，救活相同的 36 槽，仅用于解释换核对已通过分子的影响。')
    para('![Active 与 A3_D0 的配对差及口袋聚类区间](PAIRED.svg)')
    para('## 盲测与复核')
    para(f"基线为 v6-6b 的 R1_CD_Reg + A3_D0。按槽锁定 100 个 ID 和 10 个固定种子，复用原袋、初始先验与终态，训练、调参、重新提议和跨组挑优均为零。封存的 v7-2 训练与验证排除审计中，官方口袋、身份和 InChIKey14 重叠均为零。严格双未见与原缺库沿用历史 ID 清单，两组可能重叠。")
    para(f"76 份 SQLite 口袋和 24 份 PDB 重建口袋对应的 1,000 份终态均已核验。坐标逐位一致，图签名和 E75、E85、E90 完全一致，另验 {ut['files']} 份结构文件。6 槽 Critic 和 Editor 输出均有限，三次刚体变换最大绝对误差 {max(max(v) for v in ut['se3']):.3g}，阈值为 1e-4。回滚、排斥符号及零力对照通过。GPU 3 采用确定性 FP32，关闭 TF32、AMP 和 cuDNN benchmark，五个网络的推理前后参数指纹一致。")
    para(f"编辑器 SHA256 为 `{MODEL}`。阈值文件 SHA256 为 `{CAL}`。沿用 val_select 的校准值，Active 要求 p_bad ≥ 0.027525128796696663 且 gap > 0。Cons 要求高风险 p_bad ≥ 0.1928240805864334、原失败、E75 > 0 三者至少一项成立，且 gap ≥ 0.15。RescueOnly 只采用 Active 对原失败槽的救活。")
    para('每槽选择最高风险片段，按原 witness_b 树可行性筛选替代核。由端口 Kabsch 对齐，保持其余初始位姿，回到 k=6、t≈0.271，运行 11 步开放主轨、9 步 A3_Ref_B90_M 和 D0 修饰。硬门控失败即回滚。其余候选按救活、降低 E85、风险至少下降 0.10 且 pairs75 与 E75 均不升的顺序判断。失败候选保留在分母内。')
    para(f"三个策略共用 {lock['shared_trajectories']} 条候选轨迹，全部决策在 Vina 评分前写入 [决策封条](DECISION_LOCK.json)。任务表 SHA256 为 `{lock['tasks']}`。平均额外开销 **{lock['seconds_per_slot']:.4f} 秒/槽**，计入基线加载、网络推理、候选生成及回滚判断，按全部 1,000 槽摊薄，排除独立核验、检查点写入与 Vina。")
    para('## 通过率与回滚')
    para('逐槽复核显示，244 个候选均完成 11 步主轨。其中 238 个进入并完成 9 步后缀，另 6 个因主轨断连未满足原后缀条件，全部回滚。采纳的 167 个候选均完成 11+9 步。Active 在原通过槽中实际换核 131 次，其余 704 个分子保持不变。')
    para('严格通过率由 48.3% 升至 51.0%，差值为 +2.70 个百分点，95% CI 为 [0.80, 4.50]。逐槽有 51 个新增严格通过，另有 24 个原严格通过槽仍完整通过但不再含修饰。')
    para('严格通过指完整通过且至少添加一个修饰。Pass@3 和 Pass@10 依据固定顺序前 3 或 10 个种子中有无通过槽。保护数仅统计原通过、触发后未采纳的槽。')
    tab(['面板','方案','通过/总槽','通过率','Pass@3','Pass@10','严格率','严格 Pass@10','触发','采纳','保护','救活/原失败','退化'],
        [[label,pol[k],f"{d['pass_count']}/{d['n']}",*[rate(p,k,a) for a in ['success','pass3','pass10','strict','strict_pass10']],d['trigger'],d['adopted'],d['protected'],f"{d['rescues']}/{d['original_failures']}",d['lost']] for p,label in panels.items() for k in POL for d in [su[p][k]]])
    para('### 几何决策原因')
    para('按策略单独归因。第 804 槽仅达到 Cons 的风险条件，但没有更优可行核。共享候选日志记为 no_better_feasible_core，Active 单独记为 risk_below_threshold。')
    tab(['原因']+[pol[k] for k in POL[1:]],[[label]+[su['all'][k]['reasons'].get(label,0) for k in POL[1:]] for label in ['rescue','lower_E85','risk_decrease','no_improvement','rejected_hard_gate','no_better_feasible_core','risk_below_threshold','margin','pass_excluded']])
    para('### Active 救活分布')
    tab(['面板','有救活的 ID','每个 ID 救活槽数 × ID 数','救活前的失败标签（可重叠）'],[[label,d['rescued_ids'],'、'.join(f'{k} × {v}' for k,v in sorted(d['histogram'].items())), '、'.join(f'{k} {v}' for k,v in sorted(d['rescue_labels'].items())) or '无'] for p,label in panels.items() for d in [su[p][ACTIVE]]])
    para('## 蛋白接触与分子质量')
    para('各自通过集上的完整分子。软碰撞率为任一原子对距离低于 Bondi 半径和的 0.75 倍的分子比例。能量为重叠深度平方和的均值，单位 Å²。SA_norm = (10 − SA) / 9。Lipinski 要求四项均不超限。新颖度以原 CD 与 GEOM 训练并集为参照，分别按 InChIKey14 和 Murcko 骨架计。多样性为 Morgan 半径 2、2048 位指纹的 1 − Tanimoto，口袋内以有至少两份通过分子的 ID 等权。')
    keys=['clash75','E85','E90','QED','SA_norm','Lipinski','molecule_novel','scaffold_novel','diversity.overall','diversity.within_macro']
    tab(['面板','方案','软碰撞','E85','E90','QED','SA_norm','Lipinski','分子新颖','骨架新颖','总体多样','口袋内多样'],
        [[label,pol[k]]+[(pct if j in [0,5,6,7] else lambda x:fmt(x,4))(val(p,k,a)['base' if k==BASE else 'value']) for j,a in enumerate(keys)] for p,label in panels.items() for k in POL])
    para('### Active 的配对变化与不确定性')
    tab(['面板','指标','基线','Active','变化 [95% CI]'],[[label,lab,fmt(q['base'],4),fmt(q['value'],4),diff(q,1,4)] for p,label in panels.items() for key,lab in zip(keys,['软碰撞率','E85','E90','QED','SA_norm','Lipinski','分子新颖度','骨架新颖度','总体多样性','口袋内多样性']) for q in [val(p,ACTIVE,key)]])
    para('## Vina 评分')
    para(f"Vina 1.2.5、Meeko 0.7.1，固定种子 642014，原蛋白包围盒各轴跨度加 12 Å 且不小于 24 Å，格距 0.375 Å，Min 最多 200 步，Dock exhaustiveness 8。原 99 份有效受体 SHA256 均已核验。ID 24 沿用 NA，保留在通过率分母。10 个未改槽的原始评分文件与封存表三项最大绝对误差 0.000000，未重跑。三方案并集采纳 {sc['union']} 槽，按受体、精确世界坐标、图和立体化学去重后新算 {sc['unique_new']} 份。")
    tab(['方案','通过','沿用','换核','Score','Min','Dock'],[[pol[k]]+[sc['counts'][k][a] for a in ['pass','reuse','edited','score','min','dock']] for k in POL])
    para('能量单位为 kcal/mol，越低越好。差值均为对应策略减 A3_D0，方括号为配对 95% CI。各自通过集包含新救活槽，共同通过集固定双方都通过且有该项分数的槽，最后一套账仅保留其中实际换核的槽。宏均值先在 ID 内求均值。Top-1 为每个有分数 ID 的最低能量再等权平均。HA 为优于同一 ID 原生配体的比例。')
    para('### Active 主分析')
    tab(['面板','账本','评分','n 基线/主方案','基线均值','主方案均值','均值差 [95% CI]'],[[label,scope,modes[m],f"{q['n_base']}/{q['n_policy']}",fmt(q['base']),fmt(q['value']),diff(q)] for p,label in panels.items() for t,scope in scopes.items() for m in MODES for q in [val(p,ACTIVE,m,t)]])
    para('### 统计口径')
    para('在 131 个双方可评分且实际换核的槽中，95 个 Score 改善、98 个 Min 改善、74 个 Dock 改善，57 个同时改善 Score 与 Dock。原通过槽坏转好与好转坏均计入配对均值。Min 后几何和立体同时合格的比例由 87.77% 变为 87.35%，区间包含零。')
    para('按 v6-6b 协议在各层内有放回抽取相同数量的 ID，保留该 ID 的 10 个种子及两侧结果。随机种子 642011，2,000 次，逐指标取 2.5% 和 97.5% 百分位，未做多重比较校正。分母为零的抽样不计入该项区间。各自通过集的均值变化同时包含新增样本的影响。已换核子集受几何选择条件限制，案例经过结果筛选，均不能代表未经选择的全部槽。')
    para('[完整配对区间表](PAIRED_CI.csv) 含各层、各策略、各账本的两侧区间、差值区间与有效重采样次数。[逐口袋救活记录](PER_ID.csv) 和 [逐槽评分](SCORES.csv) 可用于核对分母。')
    para('## 世界坐标案例')
    para('仅在锁定决策并完成评分后选例。优先保留断连救活，再按 Score 与 Dock 两项中较小的改善量排序，兼顾两类面板覆盖和 ID 去重。改善量为基线减编辑后。断连起点按原图签名和坐标重建，保留断连，不计基线分数。')
    tab(['案例','类型','归属','Score 改善','Min 改善','Dock 改善','最大误差 Å'],[[f"[ID {q['id']} / {q['slot']}]({q['folder']}/metrics.json)",q['kind'],'、'.join(panels[v] for v in q['panels']),*[fmt(q['gain'][v]) for v in MODES],fmt(max(v['max_error_A'] for v in q['sdf'].values()),7)] for q in cases['cases']])
    para('每组含 base.sdf、edit.sdf、native_ligand.sdf 和 metrics.json。[索引](CASE_INDEX.json) 列出结构哈希、原子顺序、立体化学及 RDKit 回读误差。')
    para('## 附表 · 主方案与两种诊断方案的三套账')
    para('各单元按基线 → 方案列出。HA 用百分比，其余为 kcal/mol。NA 表示没有对应样本。')
    for k in POL[1:]:
        para('### '+k)
        def cell(q,e):
            f=pct if e=='HA' else fmt
            return f(q['base'])+' → '+f(q['value']) if q['value'] is not None else 'NA'
        tab(['面板','账本','评分','均值','中位数','宏均值','Top-1','HA'],[[label,scope,modes[m],*[cell(val(p,k,m,t,e),e) for e in est]] for p,label in panels.items() for t,scope in scopes.items() for m in MODES])
    para('## 执行审计')
    para('两次工程事件均先归档后修复。Vina 工作环境的 Python 3.9 缺少 file_digest，改为读取相同字节计算 SHA256，沿用评分计划。报告生成时基线零换核字段缺省，核验全部复用后显式显示为零。导出案例时临时字体缓存的退出清理被只读保护拦截，已将缓存归档。无重复编辑、重复评分或科研红线触发。')
    para('[配置](CONFIG.json) · [测试](UNIT_TESTS.json) · [逐槽决策](TASKS.jsonl) · [评分核验](SCORING.json) · [冻结参数](FROZEN_AFTER.json) · [独立复核](FINAL_AUDIT.json) · [校验清单](ARTIFACTS.sha256)')
    write('REPORT_V7_2B_OFFICIAL100_ZH.md','\n'.join(doc).rstrip()+'\n')
if __name__=='__main__':protect('5',report)
