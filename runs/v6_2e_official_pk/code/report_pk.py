"""Render tables from the frozen comparison. Every denominator is explicit."""
from panels_pk import R,read,write,rows,HIST,SHORT
MODELS=HIST+SHORT
TITLES=dict(all='全部 49 例',p1='面板 1 · 原缺库 7 例',p2='面板 2 · 多片段 42 例',p2_both='面板 2 · 双方严格未见 9 例',all_both='双方严格未见 12 例')
def num(x):
    return '—' if x is None else f'{x:.4f}' if isinstance(x,float) else str(x)
def pair(*x):
    return ' / '.join(num(t) for t in x)
def percent(k,n):
    return f'{k}/{n} ({k/n:.1%})'
def ci(t):
    return f"{100*t['delta']:+.1f} [{100*t['CI95'][0]:+.1f}, {100*t['CI95'][1]:+.1f}]"
def rate(n,d):
    return f'{n}/{d}'
def matrix(header,records):
    h=header.split('|')
    table=['|'+header+'|','|'+'|'.join(['---']+['---:']*(len(h)-1))+'|']
    for row in records:
        assert len(row)==len(h),(header,row)
        table.append('|'+'|'.join(num(c) for c in row)+'|')
    return '\n'.join(table)

def details(data):
    g=data['groups']
    text=[]
    emit=text.append
    emit('## 口径与暴露边界')
    emit('三组新采样使用封存的 v6-2b 主库、2,183 个活跃裸核及同一 Arm A。920 隔离。C0、C1b 为原生零阈值，Hybrid 取 C1b 边分数、C0 方向分数。三个组都使用 v5 蛋白口袋参考系和完全相同的四条一批主程顺序。Reuse 直接读取 v6-1a 封存终态、原端口及原布局，只换 Arm A。v6-1a 和 v6-2a 行保留原 v6-1 修饰头。v5 输入已含正确修饰，仅面板 2 有对应的完整片段结果。')
    emit('按封存的含立体规范 SMILES 和别名核对，C1b 与 Arm A 的训练父体均命中 **0/49**。**去手性图仍有重合**。两者的 CD 训练池均命中 13 个官方复合物，按 InChIKey 前 14 位共有 14 例，多出 ID 26。这些 ID 均在面板 2，入选权重对应的抽样流也有相应命中。GEOM 连接训练池中与本面板的 InChIKey 前 14 位、Murcko 骨架重合均为零。C1b 的 CD 训练池命中 34 例骨架，Arm A 为 35 例。以下严格组排除任一训练池的 InChIKey 前 14 位命中及去手性 Murcko 骨架命中。')
    emit('C0 暴露按 v5 原始、模板和边训练历史的并集。C1b 按 GEOM 第 21,000 步预训练与 CD+GEOM 第 16,000 步精调所用的训练池，Arm A 按纯 CD 训练池。抽样复核对 C1b 按各阶段种子恢复索引及累计丢口袋次数，Arm A 读取实际日志。父体、去手性结构、骨架与抽样明细见 [EXPOSURE_49.csv](EXPOSURE_49.csv)。')
    emit('面板 2 中 C0 已见 20 例、父体未见 22 例，后者包含严格双未见 9 例。C1b 父体未见 42 例，其中 12 例骨架也未见。双方且 Arm A 均严格未见的交集为 **16、53、54、57、70、73、75、79、82**。原缺库面板再贡献 **0、41、72**，组成全体 12 例的严格交集。ID 9 和 44 同属父体 87，故全体为 49 个复合物、48 个父体。')
    emit('## 组装与门控后端到端')
    emit('每例使用种子 14317、28109、46703。147 份平移与旋转张量的逐字节摘要均与 v6-1a、v6-2a 相同。采样器冻结为 M2_W1_TRIG（OLD18_TREE_OPEN + T15_ORIGNOISE + W1）。仅对连通且失败的轨迹触发 W1。续跑成功或最小跨片段非键距离严格增大时采纳。模型推理使用物理 GPU 4，FP32，关闭两项 TF32。采样不读取参考构象、参考边或修饰标签。')
    emit('连通、physical、成功与裸核二维正确率均以全部轨迹为分母。physical 要求有跨片段键、绝对键长合规、连通合法、无碰撞、处于口袋区域。裸核成功还检查目标键长与方向，保留冻结规则对单片段 ID 8 的空边处理，故 ID 8 可以成功而 physical 为 0。拓扑按去手性规范 SMILES 判等。端到端通过要求裸核成功、挂接后合法且最终无蛋白或分子内碰撞。严格通过另要求实际新增至少一个修饰。Pass@3 以三个种子至少一次成功的复合物计。')
    for key in ['all','p1','p2','p2_both','all_both']:
        v=g[key];d=v['models'];n=v['n'];nc=len(v['ids'])
        emit('### '+TITLES[key])
        items=[]
        for a,m in d.items():
            z=m['gated']
            items.append([a,percent(m['connected'],n),percent(m['physical'],n),percent(m['success'],n),rate(m['pass3'],nc),
                         percent(m['topology'],n) if a!='v5' else '—',percent(z['e2e_success'],n),rate(z['pass3'],nc),
                         percent(z['strict'],n) if a!='v5' else '—',z.get('e2e_topology')])
        emit(matrix('组别|连通|physical|组装成功|组装 Pass@3|裸核二维正确|端到端通过|端到端 Pass@3|严格通过|通过且拓扑正确',items))
    emit('v5 的组装及终态列直接引用已知完整修饰的封存结果。v5 没有裸核还原、二次挂接或新增修饰含义，相关项留空。以上各组的原始计数及未舍入比例均在 [RESULTS_PK.json](RESULTS_PK.json)。')
    emit('## 预检门控与化学还原')
    emit('Arm A 推理前全清裸核 ChiralTag，逐条断言第 10 维为零。由跨片段键重建已占端口，逐一核对环位点掩码并检查新增键。两个模式共用同一次推理的概率及 directions_v2。raw 直接取预测，gated 按置信度尝试候选，门限为键角 ≥85°、非键距离 ≥1.60 Å、蛋白距离 ≥1.50 Å。回退按位点计，碰撞按轨迹计。新增碰撞与裸核继承的总碰撞分开列出。')
    emit('RDKit 合法数以能进入修饰的连通合法输出为分母。化学均值只统计合法输出，包括组装几何未通过者。T 为二维 Morgan 指纹 Tanimoto（半径 2，2,048 位，不含手性）。精确数按去立体和含立体规范 SMILES 分别列出。')
    for key in ['all','p1','p2','p2_both','all_both']:
        emit('### '+TITLES[key])
        lines=[]
        for a,m in g[key]['models'].items():
            for mode in ('raw','gated'):
                if mode not in m:continue
                z=m[mode]; known=a=='v5'
                lines.append([a+' '+('完整片段' if known else mode),rate(z['valid'],m['scored']),
                    pair(z.get('new_protein_clash'),z.get('new_intra_clash')),pair(z.get('protein_clash'),z.get('intra_clash')),
                    z.get('fallbacks'),pair(z['e2e_success'],z['pass3'],z.get('strict')),z.get('attached_per_valid'),
                    z['tanimoto'],pair(z['exact_2d'],z['exact']),pair(z['qed'],z['sa'])])
        emit(matrix('模型|合法|新增蛋白 / 内碰撞|总蛋白 / 内碰撞|回退|通过 / Pass@3 / 严格|平均新增|T|2D / 含立体精确|QED / SA',lines))
    emit('## 分层结果')
    emit('每格按 **组装成功 / 门控端到端通过 / 至少新增一项的严格通过 / 裸核二维正确** 排列，均使用该行全部轨迹。分层之间允许重叠。v5 仅列已知完整片段通过数。每层的完整指标、两种门控模式和分母可查看 [METRICS.csv](METRICS.csv)。')
    sections={'p1':'缺库','p2':'多片段','all':'全部'}
    names={'c0_seen':'C0 已见父体','c0_unseen':'C0 父体未见','c0_unseen_scaf_seen':'C0 父体未见且骨架已见','c0_strict':'C0 严格双未见','c1b_seen_scaf':'C1b 骨架已见','c1b_strict':'C1b 严格双未见','arma_strict':'Arm A 严格双未见','both':'双方严格双未见','cd_inchi14':'CD InChI14 命中','cd_no_inchi14':'CD InChI14 未命中','N1':'N=1','N2-3':'N=2–3','N4-6':'N=4–6','N7+':'N≥7'}
    def counts(m):return pair(m['success'],m['gated']['e2e_success'],m['gated']['strict'],m['topology'])
    ss=[]
    for k,band in sections.items():
        for label,title in names.items():
            name=k+'_'+label
            if name not in g:continue
            d=g[name];m=d['models']
            ss.append([band+' · '+title,rate(len(d['ids']),d['n']),m['v5']['success'] if 'v5' in m else '—',
                       *[counts(m[a]) for a in MODELS[1:]]])
    emit(matrix('分层|例 / 轨迹|'+'|'.join(MODELS),ss))
    emit('### 原缺库逐例')
    bycase=read(R/'BY_CASE.json')
    emit(matrix('ID|片段数|'+'|'.join(MODELS[1:]),[[i,next(int(q['N']) for q in rows(R/'EXPOSURE_49.csv') if int(q['id'])==i),
                  *[counts(bycase[str(i)][a]) for a in MODELS[1:]]] for i in g['p1']['ids']]))
    return '\n\n'.join(text)

def diagnostic(data):
    g=data['groups']
    parts=[]
    emit=parts.append
    emit('## 失败归因与选边、方向拆解')
    emit('以下按部署选择后的轨迹计数，同一轨迹可以违反多个条件。碰撞包括硬重叠、跨片段非键距离不足或蛋白碰撞。硬重叠是跨片段原子间距离 <1.10 Å，包含短键。绝对键长不在 1.10–2.00 Å 内算失败。目标键长偏差 >0.35 Å 算失败。方向沿用 v5 的秩与余弦检查。空边集不记作实测键长或方向失败。仅碰撞指除碰撞外所有组装门槛均过。')
    lines=[]
    for key in ('p1','p2','p2_both','all_both','all'):
        for a in SHORT[:3]:
            v=g[key]['models'][a];f=v['failures']
            lines.append([TITLES[key]+' '+a,v['n'],f['disconnected'],f['collision'],pair(f['protein'],f['nonbond']),f['overlap'],
                          pair(f['short'],f['long']),f['absolute'],f['target'],f['direction'],f['outside'],pair(f['collision_only'],f['bond_only'])])
    emit(matrix('分组|轨迹|断连|碰撞|蛋白 / 非键|硬重叠|短 / 长|绝对|目标|方向|离域|仅碰撞 / 仅键几何',lines))
    emit('在相同初态及隐藏特征上，Hybrid 的边分数与 C1b 逐位相等，模板分数与 C0 逐位相等。下表比较首次刷新和最终采纳的端点与方向槽。首步以后，模板选择会改变动力学条件、后续姿态和边分数。两组差值反映整条采样路径的变化，不能解读为两个独立的静态分类误差。')
    lines=[]
    for key in ('p1','p2','p2_both','all_both','all'):
        for pairname,d in g[key]['choices'].items():
            lines.append([TITLES[key],pairname,d['n'],d['first_same_edges'],d['first_same_edge_slots'],d['final_same_edges'],
                          d['final_same_edge_slots'],rate(d['final_changed_direction_on_common'],d['final_common_edges'])])
    emit(matrix('分组|对照|轨迹|首步同边|首步同边同槽|终态同边|终态同边同槽|终态共有边中异槽',lines))
    emit('## 配对胜负与 95% 置信区间')
    emit('胜、负均从前者视角计算。差值为前者减后者，单位为百分点。按父体有放回抽样 20,000 次，种子 62049，保留同一父体的全部复合物、种子和模型配对。用每次重采样内的轨迹数或复合物数重新计算分母，取 2.5% 和 97.5% 分位。小样本区间仅作描述，未做多重比较校正。完整矩阵含共同通过、共同失败及配对化学差异，见 [PAIRED_CI.csv](PAIRED_CI.csv)。')
    lines=[]
    for key in ('p1','p2','p2_both','all_both','all'):
        for contrast in ('C1b-C0','Hybrid-C0','Hybrid-C1b','Reuse-v6-1a'):
            p=g[key]['paired'][contrast]
            w=p['gated_e2e_success']
            lines.append([TITLES[key],contrast,pair(w['wins'],w['losses'],w['ties']),ci(w),ci(p['gated_strict']),ci(p['topology']),ci(p['pass3'])])
    emit(matrix('分组|前者−后者|门控胜 / 负 / 平|门控差 [CI]|严格差 [CI]|拓扑差 [CI]|Pass@3 差 [CI]',lines))
    emit('## 修饰头的独立检查')
    emit('Reuse 与 v6-1a 对同一组装终态逐条核对刚体哈希、原子顺序、端口与裸核化学量。真值诊断保留每个参考裸核的真实坐标与连接端口。新头和旧头全清分支都清除手性标记。下表每例一次，末组三行按历史报告的 119 条可评分轨迹重复计权。真值结果不参与任何组装决策。')
    lines=[]
    for key,title in [('all','49 例各一次'),('p1','缺库 7 例'),('p2','多片段 42 例'),('p2_both','严格 9 例'),('all_both','严格 12 例'),('p2_v61a_scored','历史 119 条')]:
        d=data['truth'][key]
        for label,text in [('observed','v6-1 原输入'),('clear','v6-1 全清'),('ArmA','Arm A')]:
            v=d[label]['gated']
            lines.append([title,text,d['n'],d[label]['raw']['tanimoto'],v['tanimoto'],pair(v['attached'],d['ref_added']),
                          pair(v['exact_2d'],v['exact']),pair(v['qed'],v['sa']),pair(v['new_protein_clash'],v['new_intra_clash'])])
    emit(matrix('参考口径|头|分母|raw T|gated T|新增 / 参考均数|2D / 含立体精确|QED / SA|门控新增蛋白 / 内碰撞',lines))
    emit('### 同一裸核组装终态的修饰分布')
    lines=[]
    for k in ('all','p1','p2','all_both'):
        for arm in ('v6-1a','Reuse'):
            m=g[k]['models'][arm];v=m['gated'];z=v['labels']
            lines.append([TITLES[k],arm,v['decorated'],v['attached'],pair(*z.values()),m['bare_T'],v['tanimoto'],
                          pair(v['qed'],v['sa']),v['strict'],pair(v['exact_2d'],v['exact'])])
    emit(matrix('范围|组别|有新增轨迹|新增数|F / Cl / CH₃ / OH / NH₂|裸核 T|门控 T|QED / SA|严格通过|精确 2D / 立体',lines))
    emit('## 耗时、复核与样例')
    emit('主程与 W1 计时覆盖按四条一批的实际执行、同步及逐轨迹存储。Tree DP 只统计求解器调用，占比以主程加 W1 为分母。Hybrid 为获取两套分数运行两个解码器。v6-2a 为历史机器实测，仅供参考。Reuse 无组装耗时。')
    lines=[]
    for arm,t in data['timing'].items():
        v=g['all']['models'][arm]
        lines.append([arm,v['raw_success'],t['n_w1'],v['adopt'],v['success'],*[f'{t[k]:.2f}' for k in ('main_s','w1_s','total_s','dp_s')],f"{t['dp_fraction']:.2%}"])
    emit(matrix('模型|主程通过|触发|采纳|终态通过|主程秒|W1 秒|合计秒|DP 秒|DP 占比',lines))
    z=data['cases']
    emit(f"案例只用于事后展示。缺库组先选门控通过，再按严格通过、拓扑正确、Tanimoto 和固定种子顺序排序。其余优先展示面板 2 严格组中胜负不同的配对。共导出 {len(z['groups'])} 组、{z['files']} 份世界坐标 SDF，全部通过 RDKit 回读，最大逐原子欧氏误差为 {z['max_atom_distance_A']:.7f} Å。")
    emit(matrix('ID|种子|输出臂|C0 / C1b / Hybrid 通过|拓扑正确|新增|T|裸核|修饰|参考',
        [[r['id'],r['seed'],r['arm'],pair(*[r[a+'_pass'] for a in SHORT[:3]]),r['topology'],r['attached'],r['tanimoto'],
         *[f"[SDF](cases/{r['folder']}/{fn}.sdf)" for fn in ('bare_assembled','e2e_decorated','reference')]] for r in z['groups']]))
    emit('[完整结果](RESULTS_PK.json) · [逐例结果](BY_CASE.json) · [逐轨迹对照](TRAJECTORIES.csv) · [案例索引](cases/index.csv) · [单测](UNIT_TESTS.json) · [先验](PRIORS.csv) · [输入摘要](INPUT_LOCK.json) · [文件校验](ARTIFACTS.sha256)')
    return '\n\n'.join(parts)

def verdict(data):
    g=data['groups']
    for key,expected in [('all',[116,93,122]),('p1',[14,9,13]),('p2',[102,84,109]),
                         ('p2_both',[18,14,23]),('all_both',[22,14,27])]:
        assert [g[key]['models'][a]['gated']['e2e_success'] for a in SHORT[:3]]==expected
    assert g['all_both']['models']['Hybrid']['topology']==0
    out=['# v6-2e｜官方 CrossDocked 49 例端到端对照',
         '**结论**　建议用 **C1b 选边、C0 选方向、Arm A 修饰**（下称 Hybrid）启动 v6-4 候选生成原型，保留 C0 作对照。Hybrid 的几何通过数和实际带修饰的通过数最高。对双方都未见的父体与骨架，三组都没有精确还原完整分子，Hybrid 连裸核拓扑也未命中。现有证据只支持把它用作生成候选的后端。']
    lines=[]
    for key in ('all','p2_both','all_both'):
        for arm in SHORT[:3]:
            group=g[key];n=group['n'];v=group['models'][arm];z=v['gated']
            lines.append([TITLES[key],arm,percent(z['e2e_success'],n),rate(z['pass3'],len(group['ids'])),
                          rate(z['strict'],n),rate(v['topology'],n),z['e2e_topology'],z['tanimoto'],
                          pair(z['exact_2d'],z['exact'])])
    out.append(matrix('范围|连接头|门控通过|Pass@3|通过且有新增|裸核拓扑正确|通过且拓扑正确|Tanimoto|精确 2D / 含立体',lines))
    out.append("""门控通过检验几何与合法性，允许未挂修饰、拓扑不同。Tanimoto 对各组合法输出求均值。完整面板有暴露差异，优先看双方父体和 Murcko 骨架均未见的交集。9 例属于面板 2，12 例包含这 9 例。

## 裁决一　全体样本上，C1b 选边配 C0 方向的通过数最高

**分面板看胜负。** 原缺库 7 例由 C0 领先，C0、C1b、Hybrid 依次通过 14、9、13 条，共 21 条。多片段 42 例由 Hybrid 领先，依次通过 102、84、109 条，共 126 条。该面板的 v5 已知完整片段、v6-1a、v6-2a 分别通过 88、103、94 条。ID 0 所有种子和模型均失败，导出的是失败示例。

**同一轨迹配对后，领先幅度有不确定性。** 全体 Hybrid 对 C0 为 17 胜、11 负、119 平，通过率差 +4.1 个百分点，父体聚类 95% CI 为 [−4.1, +12.8]。要求实际挂上修饰时差值为 +10.9 [+1.4, +20.7]。在共同双未见 12 例上，通过率差 +13.9 [0.0, +33.3]，而 Tanimoto 的共同合法样本配对差为 −0.0157 [−0.0469, +0.0157]。小样本下不能认定 Hybrid 对 C0 稳定占优。

**方向改变了后续组装轨迹。** Hybrid 与纯 C1b 首次刷新时 147 条全部同边，577 条共有边中 466 条改变了方向槽。终态只剩 50 条轨迹同边。改用 C0 方向后，短键失败从 40 降至 4，硬重叠从 41 降至 5，目标键长失败从 45 降至 7。直接判为方向不合格的轨迹仅从 14 降至 12。总拓扑命中同为 62 条，几何通过且拓扑正确从 51 增至 57 条。Hybrid 对 C1b 配对净增 29 条，差值 +19.7 个百分点 [ +8.7, +31.3 ]。这些结果支持优先替换方向打分，但方向会反馈到后续选边。

**拓扑增益集中在有历史暴露的样本。** 固定 C0 方向后，面板 2 的 C0 已见父体上，换 C1b 选边让拓扑命中从 22/60 增至 45/60。父体未见组两者均为 8/66。Hybrid 的 12 次完整分子二维精确还原中，10 次出自 CD 训练池的 InChIKey 前 14 位命中组。共同双未见组的三臂二维精确还原均为零。

### 参考树和端口是否允许还原

采样结束后才对照 v6-2b 封存的 support3 静态检查。全体 49 例中 41 例能按参考树同时分配端口，含无需连边的 ID 8。共同双未见组有 5 例不满足这一条件。其中 0、16、72 缺少部分参考端点对，41、57 的端点对分别可用，但整树不能同时满足。其余 7 例共 21 条轨迹中，Hybrid 通过 18 条，裸核拓扑仍为 0。仅扩大端口覆盖无法解释全部错误，还要核对可行树中的边和端点选择。此检查以固定切分和允许映射为前提，无法排除其他等价构图方式。""")
    lines=[]
    support=data['reference_support']['groups']
    for label in ('all','all_both'):
        for kind in ('feasible','infeasible'):
            v=support[label+'_'+kind]
            lines.append([TITLES[label],('可分配' if kind=='feasible' else '不可分配'),rate(len(v['ids']),v['n']),
                          *[pair(v[a+'_success'],v[a+'_topology'],v[a+'_success_topology']) for a in SHORT[:3]]])
    out.append(matrix('范围|参考树|例 / 轨迹|C0|C1b|Hybrid',lines))
    out.append('每格为组装通过 / 二维拓扑正确 / 两者都满足。详见[逐例端口检查](REACHABILITY.csv)与[边和方向槽对照](ATTRIBUTION.csv)。')
    out.append("""## 裁决二　Arm A 增加了实际修饰，真实组装上的相似度没有明确改善

**同一组装终态只换修饰头。** 复用 v6-1a 的 147 条轨迹，133 条可挂接。旧头和 Arm A 在门控后均未新增碰撞，仍有裸核遗留的 2 条蛋白碰撞、5 条分子内碰撞。未经门控的新增分子内碰撞从 3 条升至 7 条，门控回退从 4 次升至 10 次。两头均通过 111/147，Pass@3 均为 44/49。要求至少一个新增修饰时，旧头通过 75 条，Arm A 通过 79 条。

**新增数更接近参考，官能团分布仍需检查。** 总新增从 186 增至 206，羟基从 97 增至 112。Arm A 平均每条合法输出新增 1.55 个，参考均值为 2.70。门控后 Tanimoto 从 0.3383 到 0.3359，配对差 −0.0025 [−0.0212, +0.0156]。QED 从 0.5197 到 0.5039，SA 从 3.6651 到 3.6486，二维精确数仍为 3，含立体精确数从 2 降到 1。保留全清手性和门控有明确的输入一致性与碰撞控制价值，暂无证据支持以新增数宣称化学还原改善。

**真实参考裸核上更好，错误组装会抵消收益。** 复现历史 119 条权重时，旧头原输入、全清输入、Arm A 的门控 Tanimoto 分别为 0.6846、0.6468、0.7027。按 49 例等权分别为 0.6644、0.6351、0.6853。共同双未见 12 例分别为 0.6503、0.6693、0.6318。Hybrid 的 145 条合法结果中，拓扑正确的 62 条平均 Tanimoto 为 0.6131，拓扑不符的 83 条为 0.2851。真值诊断只反映给定正确裸核和坐标时的能力。

## 裁决三　先以 Hybrid + Arm A 启动 v6-4 原型

Hybrid 的 25 条组装失败中，12 条有碰撞，仅 3 条在碰撞之外的检查上全部通过。这个计数不能预测避障微调的因果收益。优先在 v6-4 验证片段提议、可用端口和可行树排序，并保留 C0 配对对照。把“通过且有修饰”“通过且拓扑正确”和无历史暴露条件下的相似度分开追踪。若独立验证中仅由碰撞引起的失败成为主要损失，再优先投入 v6-3 双通道避障微调。

本次使用已知片段集合，未验证从口袋直接生成片段的能力。官方样本已用于本次比较和方向决策，后续调参应使用独立开发集。全程训练步数为零。""")
    return '\n\n'.join(out)

if __name__=='__main__':
    data=read(R/'RESULTS_PK.json')
    write(R/'REPORT_V6_2E_PK_ZH.md','\n\n'.join((verdict(data),details(data),diagnostic(data)))+'\n')
