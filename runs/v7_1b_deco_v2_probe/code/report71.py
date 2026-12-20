from stats71 import *
def ci(r):
    return f"{fmt(r['delta'])} [{fmt(r['lo95'])}, {fmt(r['hi95'])}]"
def report(hist,best,summary,stats,picks,scoring):
    doc=[];add=doc.append
    au=read('SPLIT_AUDIT.json');test=read('UNIT_TESTS.json')
    base=hist[0];opt=next(x for x in hist if x['step']==best)
    add('# SigmaDesign v7-1b · 空隙探针与软碰撞感知修饰\n')
    add(f"选中第 **{best:,}** 步。验证集综合分从 {base['quality']:.4f} 变为 {opt['quality']:.4f}，未门控非氢预测中软碰撞占比从 {base['raw_soft_rate']:.2%} 变为 {opt['raw_soft_rate']:.2%}。")
    def find(panel,k,subset='success'):
        return next(r for r in stats if r['panel']==panel and r['reference']==BASE and r['comparison']==V2 and r['subset']==subset and r['metric']==k)
    for p,title in [('main','A3 主面板'),('combined','Active 合流面板')]:
        a,b=[summary[p+'/'+h] for h in (BASE,V2)]
        add(f"\n**{title}**　ArmA_D0 与 DecoV2_D2 分别有 {a['success']}、{b['success']} 槽完整通过，新增修饰 {a['added']}、{b['added']} 个，新增蛋白软碰撞 {a['post_pairs']}、{b['post_pairs']} 对。Dock 的配对变化为 {ci(find(p,'Dock'))} kcal/mol。")
    add('\n## 数据和训练\n')
    add(f"从哈希固定的 cd_deco_clean.sqlite 读取纯 CD 样本。原训练和验证各 {au['original_db']['train']:,}、{au['original_db']['val']:,} 条。只纳入 v6-4a 有封存排除证据的 {au['certified']['train']:,}、{au['certified']['val_select']:,} 条，优先保留 test_dev，再保留 val_select，最后保留 train。口袋、父体、InChIKey 前 14 位与 Murcko 骨架在三组间均去重。最终训练 {au['kept']['train']:,} 条，验证 {au['kept']['val_select']:,} 条。Official 100 的口袋、母体和连接标识隔离继承自聚合审计，未打开其文件或口袋，未声称对该集合实施骨架隔离。原版 ArmA 沿用历史训练切分，未重训。")
    add(f"\n冻结 SigmaDock，训练 {test['parameters']:,} 个参数。每位点沿方向计算三档距离、五类真实键长的软重叠与净空，以及两个半径内的原子计数。包含实体 5 的 Cα，三邻近平面二义位点按 1.45 Å 处蛋白和分子内最小距离择优。空口袋只保留内部距离。18 维探针经 18→256→128 投影叠加到位点特征，保持六分类、端口屏蔽及手性清零。")
    add('\n在 ArmA 刚体噪声上以 60% 概率叠加 t 为 0.005 至 0.06 的刚体微扰和标准差 0.04 Å 的坐标噪声。真实口袋且真值为 H 的活跃位点上，取会碰撞的非氢类别概率和的均值，乘 0.5 加入加权交叉熵。AdamW 训练 20,000 步，批量 12，配置及权重见 CONFIG.json。')
    add(f"\n6 个复合物各做 3 次同步刚体变换，探针最大差 {test['probe_max']:.3g}，logits 最大差 {test['logit_max']:.3g}，屏蔽后差 {test['dummy_delta']}。冻结参数无梯度，修饰头逐参数梯度均有限且非零。门控后新增蛋白硬碰撞和分子内硬碰撞均为零。")
    add('\n## 固定验证集\n')
    add('综合分为非氢 AP 与六类宏 F1 的均值。选模限定每个非氢预测的原始软碰撞率不超过 ArmA。回退指 D0 判定后输出类别有变化。每个活跃位点的发生率和各类精确率、召回率、F1 在 VAL_METRICS.jsonl 中。\n')
    add('|模型或步数|AP|宏 F1|综合分|Top-1|非氢预测|原始软撞率|原始硬撞率|回退率|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for x in hist:add(f"|{x['step'] or 'ArmA'}|{x['pr_auc']:.4f}|{x['macro_f1']:.4f}|{x['quality']:.4f}|{x['top1']:.2%}|{x['predicted_nonH']}|{x['raw_soft_rate']:.3%}|{x['raw_hard_rate']:.3%}|{x['fallback_rate']:.3%}|")
    add('\n![验证曲线](validation.svg)')
    add('\n## 终态双面板\n')
    add('主面板复用 A3_Ref_B90_M，合流面板沿用 V7_Edit_Active 封存选择。每组分母为 30 个口袋各 3 个种子。未通过的裸核保留失败，零重新扩散。完整通过要求原裸核合格、最终结构有效且无硬碰撞。严格通过还要求实际新增至少一个取代基。均数按可修饰裸核计。软碰撞数统计新增原子与蛋白原子之间低于 0.75 倍 Bondi 半径和的原子对。每组的无门控计数来自原始 argmax 独立放置。\n')
    add('|面板与方法|完整通过|严格通过率|Pass@3|新增总数|平均新增|回退次数|原始软撞对|门控后软撞对|原始硬撞对|门控后硬撞对|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for n,x in summary.items():add(f"|{n}|{x['success']}/90|{x['strict_rate']:.1%}|{x['pass3']:.1%}|{x['added']}|{x['added_mean']:.3f}|{x['fallbacks']}|{x['raw_pairs']}|{x['post_pairs']}|{x['raw_hard']}|{x['post_hard']}|")
    add('\n## Vina 与理化性质\n')
    add(f"Vina 1.2.5 单 CPU，种子 642014，同口袋同盒。Min 为 200 步，Dock 从未优化结构起步，exhaustiveness 为 8。按口袋与相同三维结构去重，共 {scoring['inputs']} 个输入，完整复用 {scoring['reuse'].get('reuse_all',0)} 个，仅补 Dock {scoring['reuse'].get('reuse_score_min',0)} 个，全新评分 {scoring['reuse'].get('new_all',0)} 个。Δ 为完整分子减对应裸核，能量单位为 kcal/mol，越低越好。不可用值不作零填充，各项有效数在 SUMMARY.json。")
    for tag,title in [('all','全部通过槽'),('added_subset','各组实际新增修饰的通过槽')]:
        add('\n### '+title+'\n')
        add('|面板与方法|n|Score|Min|Dock|ΔScore|ΔMin|QED|SA|MW|LogP|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for n,x in summary.items():
            sub=x[tag]
            add(f"|{n}|{sub['n']}|"+'|'.join(fmt(sub[k]) for k in ENERGY+NET[:2]+PROPS)+'|')
    add('\n## 配对不确定性\n')
    add('下表为 DecoV2_D2 减 ArmA_D0。按 30 个口袋有放回聚类重采样 2,000 次，保留同一口袋全部种子，报告均差和百分位 95% 区间。两侧均新增的子集与上表各组单独子集分母不同。各头和门控的单独效应、净增益、回退及碰撞统计见 PAIRED_CI.csv。\n')
    add('|面板|范围|Score|Min|Dock|\n|---|---|---|---|---|')
    for p in ['main','combined']:
        for s,label in [('success','两侧通过'),('strict','两侧均新增'),('either_added','任一侧新增')]:
            add('|'+p+'|'+label+'|'+'|'.join(f"{ci(find(p,k,s))} (n={find(p,k,s)['n']})" for k in ENERGY)+'|')
    add('\n![同口袋配对变化](paired.svg)\n')
    add('在两面板共同通过的同槽上，将合流面板的修饰效应减去主面板的修饰效应，检查换核后是否出现额外收益。负值有利，区间跨零时无法确认额外收益。')
    for k in ENERGY:
        r=next(x for x in stats if x['panel']=='interaction' and x['metric']==k)
        add(f"\n- {k}　{ci(r)}，n={r['n']}")
    add('\n## 世界坐标案例\n')
    add(f"共导出 {len(picks)} 组。优先按 Score 和 Min 两者中改善较小的一项排序。两项都下降的有 {sum(p['both_improved'] for p in picks)} 组，两项都至少下降 0.5 kcal/mol 的有 {sum(p['minimum_gain_at_least_0_5'] for p in picks)} 组。该描述性阈值不代表统计显著。新增无碰撞位点只作为漏修饰的候选证据。")
    for p in picks:
        a,b=p[BASE],p[V2]
        add(f"\n- {p['panel']} 槽 {p['slot']}　[裸核]({p['bare']['file']})、[ArmA]({a['file']})、[DecoV2]({b['file']})。软撞对 {a['post']['pairs']} → {b['post']['pairs']}。"+'，'.join(k+' '+fmt(a[k])+' → '+fmt(b[k]) for k in ENERGY)+'。')
    add('\n各案例的 SMILES、取代位置、回读误差与文件校验见 CASE_INDEX.json。单一开发面板和对接打分无法证明真实结合亲和力，后验挑选的案例不用于选模。')
    write('REPORT_V7_1B_DECO_V2_ZH.md','\n'.join(doc)+'\n')
def seal():
    files=[p for p in R.iterdir() if p.is_file() and p.suffix in {'.json','.md','.pt','.csv','.jsonl','.svg'}]
    files+=list((R/'code').glob('*.py'))+list((R/'code').glob('*.sh'))+list(R.glob('cases/slot_*/*.sdf'))
    write('ARTIFACTS.sha256',''.join(sha(p)+'  '+str(p.relative_to(R))+'\n' for p in sorted(files)))
def main():
    if (R/'DONE_3.json').exists() and (R/'ARTIFACTS.sha256').exists():return
    require((R/'DONE_2.json').exists(),'missing scores')
    state('3','核对冻结权重、聚类置信区间和案例回读')
    scores=read('SCORING.json')
    require(scores['decision_sha']==sha(R/'TASKS.jsonl'),'score seal')
    groups=enrich(decisions(),scores)
    summaries=summary(groups)
    stats=paired(groups)
    picks=cases(groups)
    hist=[json.loads(s) for s in (R/'VAL_METRICS.jsonl').read_text().splitlines()]
    fo=read('FROZEN_AFTER.json')
    require(fo['before']==fo['after']==fo['after_replay'] and check_inputs()==fo['inputs'],'frozen audit')
    plots(hist,fo['best'],stats)
    report(hist,fo['best'],summaries,stats,picks,scores)
    write('DONE_3.json',dict(time=now(),stage=3))
    state('3','报告、配对区间、案例与哈希核验完成','COMPLETE')
    seal()
if __name__=='__main__':
    if sys.argv[1:]==['pending']:
        state('git','远程推送未完成，保留本地完整归档','PUSH_PENDING')
        seal()
    else:run(main)
