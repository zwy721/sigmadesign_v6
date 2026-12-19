"""Build the Chinese report from the signed artifacts. No fitting or test selection."""
from common_b import R,RECIPES,OLD,SEAL,sealed,read,oldread,sha,state,write,execute
import math
from html import escape
names={k:k[:2] for k in RECIPES}
names[OLD]='4a-B'
labels=['Real','Null','Donor','Reference-Bag']
sets=['all','double_unseen']
arms=[OLD]+RECIPES
def num(v,p=4):
    return 'NA' if v is None else f'{v:.{p}f}'
def percent(x):
    return 'NA' if x is None else f'{100*x:.1f}%'
def yes(x):
    return '通过' if x else '未通过'
def ci(d,p=3,scale=1,signed=True):
    x=d['value']
    if x is None:return 'NA'
    def f(v):
        return f'{v*scale:+.{p}f}' if signed else f'{v*scale:.{p}f}'
    bounds=d['ci95']
    return f(x)+(f' [{f(bounds[0])}, {f(bounds[1])}]' if bounds else ' [NA]')
def k3(z,p='top'):
    return ' / '.join(percent(z[p+str(k)]) for k in (1,5,10))
def plot(records,baseline):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="423" viewBox="0 0 1080 423">',
         '<title>三种配方每 1000 步的真实口袋验证 NLL</title>',
         '<rect width="1080" height="423" fill="#f9fafc"/>','<g font-family="system-ui, sans-serif" font-size="15">']
    def line(x,y,u,v,color,width=1,style=''):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{width}" {style}/>')
    def label(x,y,s,style='',anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="#172f40" {style}>{escape(s)}</text>')
    legend=['R1  CD','R2  GEOM + 14:2','R3  GEOM + CD','4a-B']
    colors=['#00736d','#b45309','#553fa5','#75808f']
    for j,x in enumerate([76,279,562,830]):
        line(x,35,x+38,35,colors[j],3,'stroke-dasharray="6 4"' if j==3 else '')
        label(x+48,40,legend[j])
    for i,(metric,s,heading) in enumerate([('score','double_unseen','双未见口袋'),('all','all','全部选模口袋')]):
        left=76+526*i
        label(left,87,heading+'   ·   NLL ↓','font-size="20" font-weight="600"')
        val=[baseline[s]]+[row[metric] for r in records.values() for row in r['evaluations']]
        lo=math.floor((min(val)-.02)*10)/10
        hi=math.ceil((max(val)+.02)*10)/10
        def x(k):return left+(k-1)*47
        def y(k):return 347-(k-lo)/(hi-lo)*225
        for j in range(6):
            tick=lo+j*(hi-lo)/5
            label(left-12,y(tick)+5,f'{tick:.2f}',anchor='end')
            line(left,y(tick),x(10),y(tick),'#dbe3eb')
        for n in range(1,11):label(x(n),371,str(n),anchor='middle')
        label(x(5.5),403,'更新步数（千步）',anchor='middle')
        line(left,y(baseline[s]),x(10),y(baseline[s]),colors[-1],2,'stroke-dasharray="7 5"')
        for j,rec in enumerate(records.values()):
            pts=[]
            for row in rec['evaluations']:
                p=x(row['step']/1000);q=y(row[metric])
                pts.append(f'{p},{q}')
                r=6 if row['step']==rec['best']['step'] else 3
                svg.append(f'<circle cx="{p}" cy="{q}" r="{r}" stroke="white" stroke-width="1.6" fill="{colors[j]}"/>')
            coords=' '.join(pts)
            svg.append(f'<polyline points="{coords}" fill="none" stroke-width="2" stroke="{colors[j]}"/>')
    svg.append('</g></svg>')
    write('NLL_CURVES.svg','\n'.join(svg)+'\n')

def run():
    blocked=read('STATE.json')['status']=='BLOCKED'
    if blocked:
        assert read('ERROR.json')['stage']=='3' and read('ERROR.json')['kind']=='Blocked'
        assert not (R/(SEAL+'.json')).exists() and not (R/(SEAL+'.sha256')).exists()
    else:
        doc=sealed()
    t=read('UNIT_TESTS.json')
    w=read('WITNESS_UPGRADE_TESTS.json')
    cache=read('CACHE_AUDIT.json')
    weights=read('CD_WEIGHT_AUDIT.json')
    train=read('TRAINING_RESULTS.json')
    read_teach=read("TEACHER_RESULTS.json")
    sel=read('RECIPE_SELECTION.json')
    cal=read('CALIBRATION.json')
    tb=read('TEST_B_POCKET_ABLATION.json')['results']
    free=read('OFFLINE_RESULTS.json')['free']
    if blocked:
        assert cal['selected'] is None and not any(z['eligible'] for z in cal['grid'])
        assert not (R/'TEST_TASKS.json').exists() and w['reference'] is None
        stats=sel['scores']
        winner=sel['winner']
    else:
        pair=read('PAIRED_30.json')
        slot=read('DENOVO_30_RESULTS.json')
        base=oldread('DENOVO_30_RESULTS.json')
        scores=read('SCORING.json')
        prev=oldread('SCORING.json')
        methods=doc['sampler']['groups']
        real=methods[0]
        winner=doc['recipe']
        c=slot['groups']['all']['metrics'][real]
        preal=pair['new'][real]
        oldreal=pair['old'][real]
        decision=pair['promote']
        stats=sel['scores']
        delta=pair['vs_v6_4a'][real]['difference_in_means']
    plot(train,stats[OLD])
    content=[]
    def para(s):content.extend([s,''])
    def table(header,rows):
        def row(v):
            assert len(v)==len(header)
            return '| '+' | '.join(str(x) for x in v)+' |'
        content.extend([row(header),row(['---']*len(header))])
        content.extend(row(v) for v in rows)
        content.append('')
    if blocked:
        change=tb['double_unseen']['paired_recipes'][winner+'_minus_'+OLD]['Real']
        para('# SigmaDesign v6-4b　提议器正则化与 Witness 去重验证')
        para(f"**Stage 3 硬停，未锁定 v6-5 模型。** 三臂共完成 30,000 步。{winner} 是唯一通过口袋有效性门限的新配方。相对 4a-B，双未见宏 NLL 变化 {ci(change['macro'],4)}，T=1.00 时双未见新袋率提高 {ci(change['novel'],1,100)} 个百分点。但四档温度的全体重原子 MAE 均高于预先规定的 4.0。没有合格温度，不能晋级。保留 v6-4a 作为对照。")
        para('本轮未解封 test_dev，原计划的第二次使用没有发生。30 口袋复核、Vina 和案例导出均未执行。官方 CrossDocked 100 保持封存。下列结果只来自训练和选模阶段。所有 95% 区间按口袋整组重采样 2,000 次，种子 642011，保留口袋内全部记录、方法和种子，取百分位数。区间不覆盖训练随机性和选模偏差。')
    else:
        para('# SigmaDesign v6-4b　提议器正则化、求解器去重与 30 口袋配对复核')
        verdict='建议将胜出模型作为 v6-5 主模型。' if decision else '暂不建议单独晋级 v6-4b，保留 v6-4a 作为并列对照。'
        para(f"**{verdict}** 仅用 val_select 选出 {winner}，温度 {doc['temperature']:.2f}。相对 4a-B，双未见 NLL 变化 {ci(pair['double_unseen_delta'],4)}。在重复使用的 30 个口袋中，Real 通过 {c['counts']['success']}/90，Pass@3 为 {c['pass3']['success']}/30。通过分子的骨架新颖度从 {percent(oldreal['scaffold_novel']['value'])} 变为 {percent(preal['scaffold_novel']['value'])}，口袋内多样性从 {num(oldreal['within_pocket_diversity']['value'],3)} 变为 {num(preal['within_pocket_diversity']['value'],3)}。局部优化后 Vina 均值变化 {ci(delta['after_full'])} kcal/mol。官方 CrossDocked 100 保持封存。")
        para('这是 **test_dev 的第二次使用**。本次选择及校准均早于测试集开封。该面板用于诊断，不能充当独立最终基准。全部区间为相同抽样单位的 2,000 次口袋聚类自举百分位区间，种子 642011，保留口袋内所有记录、方法与种子。区间只覆盖评测口袋的抽样波动，不覆盖训练随机性及选模偏差。')
    para('## 1　资产、隔离和执行记录')
    para(f"沿用 [v6-4a](../v6_4a_pocket_proposer/) 切分、词表、训练统计、标签、Donor 和后端。实查 74,880 条 CD 训练记录、4,155 个骨架、137,048 个 GEOM 训练分子。开发缓存 {cache['pockets']:,} 个唯一口袋，{cache['shards']} 个分片全部只读复核，未重提取特征。GEOM 20k 只载入已有最佳权重，未再训练。见 [资产](INPUT_LOCK.json) 和 [开发缓存](CACHE_AUDIT.json)。")
    if not blocked:para("封存后校验测试索引、30 个既有特征和历史逐槽结果。见 [测试缓存](TEST_CACHE_AUDIT.json)。")
    para(f"物理 GPU 3，单卡 FP32，关闭 AMP、TF32、cuDNN benchmark，启用确定性算法。模型参数 {t['parameters']:,}，有效 batch 16。零平滑与原 NLL 最大差 {t['eps_0_max_abs_diff']}，非法梯度 {t['illegal_gradient_max']}，FP64 刚体误差 {max(t['SE3_FP64']):.3g}，单条对 8 条最大误差 {max(t['batch_1_vs_8']):.3g}，未来 token 影响 {t['future_diff']}。压力测试峰值 {t['memory_peak_GiB']:.2f} GiB。详见 [单测](UNIT_TESTS.json)。")
    para('两次开训前代码异常均即时停止。首次把外部缓存索引当成仓库文件，修正为限定路径及逐索引摘要验证，重跑预检通过。另一次在合成槽冲突用例中漏解包原子索引，修正后重跑开发袋，逐一比对见证与节点数。保留[索引错误](incident_index_path/)及[重分配错误](incident_slot_binding/)，未放宽门限。')
    para('首次离线复核时，我额外关闭了提议器参数的 requires_grad，改变了 Null 展开张量的线性投影算子。旧基线逐口袋一致性断言触发停机。保留[中止现场](incident_null_dispatch/)并用[独立测试](DISPATCH_REGRESSION.json)确认算子差异，恢复历史 eval 和 no_grad 调用后，三种条件逐口袋与各层汇总均精确复现。没有重训或改动阈值。')
    para('## 2　Witness 求解器')
    para('在原始 FastLayouts 候选上限 250,000 内，先检查剩余价态，再以端点原子及两端模式交集为键，按原顺序保留代表。重复核按实例区分。同一原子需要多个槽时，在已选等价类内部核验槽分配的互异性。完整见证交由原 independent_check 独立复核。布局超限和搜索超限均保留为未决。见证不输入 3D 组装。')
    rows=[]
    for k,title in [('development','开发'),('reference','固定参考')]:
        if blocked and k=='reference':continue
        z=w[k]
        for solver,title2 in [('old','原版'),('new','新版')]:
            u=z[solver]
            rows.append([title,title2,z['n'],u['status'].get('feasible',0),u['status'].get('proven_infeasible',0),
                         u['status'].get('budget_exceeded',0),num(u['p95_nodes'],1),num(u['p95_ms'],2),num(u['total_seconds'],3)])
    table(['样本','算法','袋数','可行','证不可行','超限','节点 p95','毫秒 p95','总秒'],rows)
    if blocked:
        para(f"原已决的开发袋无矛盾，所有可行见证均通过独立复核。13 个旧超限袋挽回 {w['development']['recovered']} 个。两版上限同为 25,000。新版对合法等价类及必要的槽重分配计数，均计入递归状态。时间使用预热后的相同布局缓存，各计一次，受机器负载影响。参考袋检验受开封条件约束，5 个口袋共 15 槽的恢复数为 NA。详见[求解记录](WITNESS_UPGRADE_TESTS.json)和[首版性能](development_review/REVIEW_ZH.md)。")
    else:
        para(f"两套样本原已决结论均无矛盾。开发袋挽回 {w['development']['recovered']}/13，参考袋挽回 {w['reference']['recovered']}/5，对应 {w['reference_slots_recovered']}/15 个任务。两版搜索上限都是 25,000。旧版计原始槽对，新版计合法等价类及重分配，均计入递归状态。时间使用预热过的相同布局缓存，各计一次，受机器负载影响。详见 [求解器测试](WITNESS_UPGRADE_TESTS.json) 及[首版性能](development_review/REVIEW_ZH.md)。")
    para('## 3　正则、训练曲线与选模')
    top=weights['frequency'][0]
    para(f"按训练记录的 Murcko 频次 c 使用 min(1,10/c)。降权 {weights['downweighted']:,} 条，权重和 {weights['weighted_count']:,.0f}，Kish 有效样本量 {weights['kish_ess']:,.1f}。最热骨架 {top['n']:,} 条，首抽概率从 {top['before']:.4%} 降到 {top['first_draw_mass']:.4%}。按权重批内无放回抽取，R1/R3 共享 16 条，R2 复用前 14 条并加 2 个 K=5 的 GEOM 空口袋样本。详见[频率审计](CD_WEIGHT_AUDIT.json)、[随机流](STREAMS.json)。")
    para('EqV2 输入与 2 层口袋编码、4 层因果解码保持一致。3 组使用独立 AdamW，10,000 步，余弦到 1e−6，权重衰减 0.01，梯度裁剪 1.0。R1 随机初始化，起始学习率 3e−4。R2/R3 从同一 GEOM 权重严格加载，起始学习率 1.5e−4。仅 R2 混入 GEOM，因此比较 R2 与 R3 可以考察混锚影响。无法从 R1 与 R3 单独分离预训练收益。')
    para('训练 dropout 0.20，独立整口袋丢弃率 0.10。按口袋随机舍弃约 10% 有效节点且至少保留 min(16,P)，按训练标准差对 h_p 和 9 个几何标量加 σ=0.05 高斯噪声，保留原投影尺度。坐标、原子化学、实体和残基 ID 不加噪声。仅合法类别参与 ε=0.05 平滑，非法类别的对数概率在归约前置零。验证关闭全部增强，精确 NLL 含 EOS、忽略 PAD，先按序列归一化，再去重口袋–父体、等权父体及口袋。')
    para('![每千步的选模集 NLL](NLL_CURVES.svg)')
    para('虚线为历史 4a-B。大圆点为各配方双未见 NLL 最小的检查点。两图纵轴范围不同。每 1,000 步的精确数值及 Top-k 见各训练曲线文件。')
    table(['配方','最佳步','最佳双未见','相同步全体','末步双未见','末步全体','末步减最佳双未见'],
          [[f"[{k}](curve_{k}.json)",r['best']['step'],num(r['best']['score']),num(r['best']['all']),num(r['evaluations'][-1]['score']),num(r['evaluations'][-1]['all']),num(r['evaluations'][-1]['score']-r['best']['score'])] for k,r in train.items()])
    para('历史 4a-B 仅作基线。其三种条件的逐口袋无平滑 NLL 和汇总统计已重算并与原值精确比对。每臂以双未见 Real NLL 最低点选检查点，完全平局取早。以下仅在双未见子集判断口袋有效性，Null−Real 必须大于 0.30，Donor−Real 大于 0.60，且两项 95% 区间下限均大于 0。')
    table(['模型','双未见 NLL','全体 NLL','Null−Real [95% CI]','Donor−Real [95% CI]','门控'],
          [[names[k],num(stats[k]['double_unseen']),num(stats[k]['all']),ci(stats[k]['gaps']['Null']),ci(stats[k]['gaps']['Donor']),yes(stats[k]['eligible'])] for k in arms])
    para(f"过门后，选择双未见 NLL 距最低不超过 0.015 的集合，再取全体 NLL 最低者。候选为 {', '.join(sel['shortlist'])}，胜出 **{winner}**。详见[选择记录](RECIPE_SELECTION.json)。")
    if sel['shortlist']==[RECIPES[0]]:
        base_gap=tb['all']['paired_recipes'][winner+'_minus_'+OLD]['Real']['macro']
        para(f"R1 是唯一满足两个条件增益要求的新配方，因此没有使用 0.015 容差决胜。R1 对双未见口袋的预测改善，但全体验证口袋 NLL 相对 4a-B 上升 {ci(base_gap,4)}。两项口袋增益都小于旧模型。三个新配方在第 6,000 步之后的双未见 NLL 均未继续改善。全体 NLL 仍可能下降，单看全体曲线会错过这一分化。")

    para('## 4　选模集口袋消融')
    para('三个自由采样种子在各方法间共用，T=1、top_p=0.90。组成指标取第一次完整提议，使用多重集 Jaccard，袋新颖度相对实际 CD＋GEOM 训练并集。口袋内的袋多样性取同口袋三次采样的 1 减平均两两相似度。Donor 全部字段来自预定错配口袋，Null 只含空口袋 token。下表列点估计，[完整区间及配对差值](TEST_B_POCKET_ABLATION.json) 覆盖所有指标。')
    for subset,title in [('all','全部 5,103 口袋'),('double_unseen','口袋和骨架双未见 2,361 口袋')]:
        para('### '+title)
        score_rows=[];draw_rows=[]
        for k in arms:
            for mode in ['Real','Null','Donor']:
                tag=names[k]+' '+mode
                e=read_teach[k]['metrics'][mode][subset]
                score_rows.append([tag,num(e['macro']),num(e['micro']),k3(e,'first'),k3(e)])
                z=free[k][mode][subset];m=z['first']['metrics']
                draw_rows.append([tag,num(m['heavy_r'],3),num(m['heavy_MAE'],3),num(m['jaccard'],3),percent(z['first_rate']),percent(z['accepted_rate']),percent(m['novel']),num(m['diversity'],3)])
        table(['模型 / 条件','宏 NLL','微 NLL','首核 Top 1 / 5 / 10','全部 Top 1 / 5 / 10'],score_rows)
        table(['模型 / 条件','重原子 r','MAE','袋 J','首次','≤8 次','新袋','多样性'],draw_rows)
        items=tb[subset]['paired_recipes']
        rows=[]
        for a,b in [(k,OLD) for k in RECIPES]+[(RECIPES[1],RECIPES[2])]:
            if a==RECIPES[1] and b==RECIPES[2]:
                z=items[b+'_minus_'+a]['Real']
                z={k:dict(value=-v['value'],ci95=[-v['ci95'][1],-v['ci95'][0]]) for k,v in z.items()}
            else:z=items[a+'_minus_'+b]['Real']
            rows.append([names[a]+' − '+names[b],ci(z['macro']),ci(z['heavy_MAE']),ci(z['novel'],1,100),ci(z['diversity'])])
        table(['Real 配对差','宏 NLL','重原子 MAE','新袋百分点','袋多样性'],rows)
    mix=tb['double_unseen']['paired_recipes'][RECIPES[2]+'_minus_'+RECIPES[1]]['Real']['macro']
    reversed_mix=dict(value=-mix['value'],ci95=[-mix['ci95'][1],-mix['ci95'][0]])
    para(f"**7∶1 混合的影响。** 在相同初始化和更新预算下，R2 相对 R3 的双未见 Real 宏 NLL 差为 {ci(reversed_mix,4)}。将每批两个 CD 样本替换为 GEOM 后，Null−Real 从 {num(stats[RECIPES[2]]['gaps']['Null']['value'],3)} 变为 {num(stats[RECIPES[1]]['gaps']['Null']['value'],3)}，Donor−Real 从 {num(stats[RECIPES[2]]['gaps']['Donor']['value'],3)} 变为 {num(stats[RECIPES[1]]['gaps']['Donor']['value'],3)}。这组比较同时包含减少 CD 样本数的影响。跨配方仅有一个训练种子，口袋重采样区间不能覆盖训练随机性。")
    para('## 5　温度校准')
    rows=[]
    for x in cal['grid']:
        a=x['summary']['all'];m=a['first']['metrics'];d=x['summary']['double_unseen']['first']['metrics']
        why='、'.join(k for k,v in x['gates'].items() if not v)
        rows.append([num(x['temperature'],2),percent(a['first_rate']),percent(a['accepted_rate']),num(m['heavy_MAE']),percent(d['novel']),num(m['diversity']),num(x['score']),why or '通过'])
    table(['T','首次','≤8 次','重原子 MAE','双未见新袋','全体多样性','平衡分','未过项'],rows)
    if blocked:
        para('每档 5,103 个口袋 × 3 个种子，共 15,309 个任务。8 次内可行率应 ≥97%，首次 ≥80%，全体重原子 MAE ≤4.0 且较 T=0.85 恶化 ≤0.5。通过全部门限后才按双未见新袋率与全体口袋内多样性的等权均值排序。所有判断基于点估计，区间用于说明不确定性。')
        smallest=min(cal['grid'],key=lambda z:z['summary']['all']['first']['metrics']['heavy_MAE'])
        sel_mae=smallest['summary']['all']['first']['metrics']['heavy_MAE']
        para(f"**最小误差仍超过门限。** T={smallest['temperature']:.2f} 的重原子 MAE 为 {ci(smallest['intervals']['all']['heavy_MAE'],5,signed=False)}，比上限高 {sel_mae-4:.5f} 个重原子。各档采用相同 top_p=0.90 与种子。按首次完整提议计数，在每个口袋中对去重父体等权平均，再按口袋等权。只保留通过静态检查的袋会改变评价口径。详见[温度记录](CALIBRATION.json)和[独立核算](STAGE3_STOP_AUDIT.json)。")
        para('## 6　结论与未执行范围')
        base_free=free[OLD]['Real']['all']['first']['metrics']
        trial_free=free[winner]['Real']['all']['first']['metrics']
        para(f"T=1.00 下，Real 重原子相关系数从 {num(base_free['heavy_r'],3)} 变为 {num(trial_free['heavy_r'],3)}，袋 Jaccard 从 {num(base_free['jaccard'],3)} 变为 {num(trial_free['jaccard'],3)}。在选模集上，新袋率提升伴随尺寸误差扩大。袋组成的新颖度不能直接推断完整分子或 Murcko 骨架的新颖度。")
        para('没有重选配方、增扫温度、切换误差统计口径或放宽门限。没有签发 FINAL_SELECTION_V6_4B.json。R1 的最佳检查点仅用于复核。')
        table(['计划组','已运行槽 / 计划槽','完整通过率','Pass@3','Vina 原始 / 优化'],[[k,'0 / 90','NA','NA','NA'] for k in ['Proposer-Real','Proposer-Null','Proposer-Donor','Reference-Bag']])
        para('360 个任务均未启动，未产生可供统计的 3D 分子、碰撞、药化属性、骨架新颖度、分子多样性或 SDF。没有新版 Vina 读数，无法比较修饰前后增益。完整通过率 ≥83% 和优化后 Vina 恶化 ≤0.20 kcal/mol 两项晋级条件均未检验。')
        para('[停止记录](ERROR.json) · [阶段状态](STATE.json) · [复核说明](REPLAY_ZH.md) · [文件清单](ARTIFACTS.sha256)')
        write('REPORT_V6_4B_ZH.md','\n'.join(content))
        return
    para(f"每档 15,309 个任务。先要求全体 8 次内可行率 ≥97%、首次 ≥80%、重原子 MAE ≤4.0 且较 0.85 恶化 ≤0.5。再取双未见新袋率与全体口袋内多样性的等权平均最高者。封存 T={doc['temperature']:.2f}，top_p=0.90。此处未使用 3D 结果。[温度记录](CALIBRATION.json) · [最终封存](FINAL_SELECTION_V6_4B.json) · [最佳权重]({doc['checkpoint']['file']})")
    para(f"选择文件 SHA256 为 \x60{sha(R/(SEAL+'.json'))}\x60，胜出权重 SHA256 为 \x60{doc['checkpoint']['sha256']}\x60。")
    para('## 6　30 个开发测试口袋复核')
    para('与 4a 使用逐槽一致的目标、参考父体、Donor 和 14317、28109、46703 三个种子。Real、Null、Donor 仅改变提议条件。每槽最多 8 次提议，首个可行袋进入后端。Reference-Bag 只检查一次锁定多重集，不提供参考连接或位姿。各槽至多一次主调用并保留原有救援流程。所有组都使用真实目标口袋。')
    para('冻结 Hybrid 用 C1b 选边、C0 选方向，M2_W1_TRIG 初始 17 步，保留原稀疏 W1 救援。Deco_ArmA 全清输入手性、屏蔽占用端口，沿用 directions_v2。完整成功要求裸核成功、单连通、RDKit 合法、绝对碰撞与新增碰撞均为零，新增挂接角至少 85°。蛋白和配体非键距离下限分别为 1.50 和 1.60 Å，后者排除自身与直接键，包含两跳原子对。严格通过另需至少新增一处修饰。')
    rows=[];chem=[];vana=[]
    for method,label in zip(methods,labels,strict=True):
        for tag,source,sc in [('4a',base,prev),('4b',slot,scores)]:
            g=source['groups']['all']['metrics'][method]
            count=g['counts'];p=g['pass3'];touch=g['contacts']['final_contacts']['pair_or_angle_counts']
            v=tag+' '+label
            rows.append([v,count['first_ok'],count['backend'],count['bare_success'],count['valid_final'],f"{count['success']}/90",f"{p['success']}/30",f"{count['strict']}/90",f"{p['strict']}/30",f"{touch['new_protein']}/{touch['new_intra']}"])
            mol=g['molecules']['full']['passed'];m=mol['means'] or {}
            chem.append([v,mol['n'],percent(m.get('molecule_novel')),percent(m.get('scaffold_novel')),num(mol['diversity'],3),num(mol['within_pocket_diversity'],3),mol.get('within_pockets',0),num(m.get('QED'),3),num(m.get('SA'),3),num(m.get('MW'),2)])
            sg=sc['by_method'][method]
            vana.append([v,sg['n']]+[num(sg['paired'][st][k]['mean'],3) for st in ['before','after'] for k in ['bare','full','change']]+[sg['post_pass_full']])
    table(['版本 / 方法','首次可行','进入 3D','裸核成功','合法','通过','Pass@3','严格','严格 Pass@3','新增碰撞'],rows)
    para('每行固定 90 个任务，口袋级分母为 30。新增碰撞按蛋白 / 分子内计数。下表为 4b 减 4a 的配对差，单位为百分点。')
    table(['方法','首次','进入 3D','完整通过','Pass@3','严格通过'],[[lb]+[ci(pair['vs_v6_4a'][m]['common_pairs'][k],1,100) for k in ('first_ok','backend','success','success_pass3','strict')] for m,lb in zip(methods,labels,strict=True)])
    para('### 失败与边界')
    rows=[]
    for m,lb in zip(methods,labels,strict=True):
        g=slot['groups']['all']['metrics'][m]
        why='，'.join(f'{k} × {v}' for k,v in sorted(g['failure_slots'].items(),key=lambda x:(-x[1],x[0]))[:6]) or '无'
        rows.append([lb,g['proposals'],90-g['counts']['backend'],g['counts']['backend']-g['counts']['bare_success'],g['counts']['bare_success']-g['counts']['success'],g['counts']['all_angles_sensitivity'],why])
    table(['方法','提议数','提议失败','组装失败','后续失败','全部夹角也通过','失败标签，可重叠'],rows)
    subgroup=slot['groups']['proposer_double_unseen']
    historical=slot['groups']['pipeline_strict']
    para(f"相对提议器训练集，双未见子集有 {subgroup['n']} 个口袋。全链条历史严格未见 {historical['n']} 个口袋，指标 NA。封存面板经历过历史冻结模型训练或选模暴露。分项见 [360 槽结果](DENOVO_30_RESULTS.json) 与[逐任务记录](TASKS.jsonl)。")
    table(['提议器双未见','完整通过','Pass@3','严格通过'],[[lb,f"{subgroup['metrics'][m]['counts']['success']}/{3*subgroup['n']}",f"{subgroup['metrics'][m]['pass3']['success']}/{subgroup['n']}",f"{subgroup['metrics'][m]['counts']['strict']}/{3*subgroup['n']}"] for m,lb in zip(methods,labels,strict=True)])
    para('## 7　通过分子的药化与多样性')
    table(['版本 / 方法','n','分子新颖','骨架新颖','总体多样性','口袋内','有效口袋','QED','SA','MW'],chem)
    para('以 CD＋GEOM 实际训练并集为参照。分子按 InChIKey 连接层，Murcko 去立体，空骨架统一计为一种。多样性使用 2,048 位、半径 2、无手性 Morgan 指纹，取 1 减平均两两 Tanimoto。口袋内多样性只对至少 2 个通过分子的口袋等权平均。下表按各组全部通过分子计算 4b 减 4a，重采样时保留同一批口袋和全部种子，重新计算分母。')
    table(['方法','分子新颖百分点','骨架新颖百分点','总体多样性','口袋内多样性'],[[lb]+[ci(pair['vs_v6_4a'][m]['difference_in_means'][k],1 if k.endswith('novel') else 3,100 if k.endswith('novel') else 1) for k in ('molecule_novel','scaffold_novel','diversity_global','within_pocket_diversity')] for m,lb in zip(methods,labels,strict=True)])

    para('## 8　Vina 评分与配对差值')
    para(f"4b 有 {scores['n']}/{scores['attempted']} 份成功读数。采用 4a 同版本 Vina、Meeko 准备链、相同受体和评分盒。原始坐标直接 score_only，再局部优化至多 200 步。单位为 kcal/mol，负差表示评分降低。优化结果另行复核，未回填原始通过率。Vina 评分属于对接诊断，不能当成实测结合自由能。")
    table(['版本 / 方法','配对 n','原裸核','原完整','原修饰差','优化裸核','优化完整','优化修饰差','优化完整再通过'],vana)
    para('下表仅对同一目标和种子且两侧均有有效完整分子评分的任务作差。旧版和新版总体相减包含通过集合变化，故与共同配对差可能不同。')
    rows=[]
    for m,lb in zip(methods,labels,strict=True):
        z=pair['vs_v6_4a'][m]['common_pairs']
        rows.append([lb+' 4b − 4a',z['after_full']['n'],z['after_full']['pockets'],ci(z['before_full']),ci(z['after_full'])])
    for key,u in pair['within_v6_4b'].items():
        z=u['common_pairs']
        rows.append([key.replace('Proposer-','').replace('_minus_',' − '),z['after_full']['n'],z['after_full']['pockets'],ci(z['before_full']),ci(z['after_full'])])
    table(['配对差','共同槽','口袋','原始 [95% CI]','优化后 [95% CI]'],rows)
    para('Deco_ArmA 修饰差取相同任务的完整分子减裸核，分别给出全部有评分配对及确实新增修饰的子集。')
    table(['4b 方法','全部 n','原始差','优化后差','有新增 n','新增原始差','新增优化后差'],
          [[lb,z['after_change']['n'],ci(z['before_change']),ci(z['after_change']),z['after_added_only']['n'],ci(z['before_added_only']),ci(z['after_added_only'])] for m,lb in zip(methods,labels,strict=True) for z in [pair['new'][m]]])
    para('## 9　晋级判定和案例')
    met=pair['met']
    table(['判据','实际值或差值 [95% CI]','判定'],[
       ['双未见 Real 宏 NLL 降低',ci(pair['double_unseen_delta'],4),yes(met['lower_double_unseen_nll'])],
       ['骨架新颖度差下限 > 0，百分点',ci(delta['scaffold_novel'],1,100),yes(met['higher_scaffold'])],
       ['口袋内多样性差下限 > 0',ci(delta['within_pocket_diversity']),yes(met['higher_diversity'])],
       ['Real 通过率 ≥ 83%',percent(preal['success']['value']),yes(met['adequate_success'])],
       ['优化后均值恶化 ≤ 0.20 kcal/mol',ci(delta['after_full']),yes(met['adequate_vina'])]])
    para(f"**{verdict}** 对“明显抬升”采用训练前配置中的保守口径，要求两项配对增量的 95% 区间下限均大于 0。通过率与优化后 Vina 门限用所有通过样本的对应点估计，分母分别是全部 90 槽与有评分的成功槽。两项选模集指标也不能代替闭环成功、药化或结合实验。详见 [配对数据](PAIRED_30.json)。")
    cases=read('CASE_INDEX.json')
    para(f"Real 在 {cases['available']} 个口袋上至少有一次严格通过，按锁定顺序导出 {cases['exported']} 组共 {cases['sdf_files']} 份世界坐标 SDF。原子映射号均为零，按索引校验元素、电荷、同位素、键、3D 立体归一化和坐标。下列误差是写盘前后同一原子的最大欧氏距离，不能解释为对原生构象的拟合误差。")
    table(['槽','口袋哈希前缀','种子','新增','最大误差 Å','文件'],[[x['slot'],x['pocket'][:12],x['seed'],x['added'],num(x['max_error_A'],8),f"[案例]({x['path']}/)"] for x in cases['items']])
    para('[运行与复核说明](REPLAY_ZH.md) · [最终验收](FINAL_AUDIT.json) · [文件清单](ARTIFACTS.sha256)')
    write('REPORT_V6_4B_ZH.md','\n'.join(content))
    state('report','中文报告与验证曲线已生成，等待最后核验')
if __name__=='__main__':
    if read('STATE.json')['status']=='BLOCKED':run()
    else:execute('report',run)
