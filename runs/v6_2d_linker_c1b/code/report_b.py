from audit import *

LABELS={'C0':'C0','C1_raw':'C1 原生','C1_bias_1.50':'C1 +1.50','C1_bias_1.75':'C1 +1.75',
        'C1_bias_2.00':'C1 +2.00','C1_edge_1.75_plus_C0_dir':'C1 +1.75 配 C0 方向','C1b_raw':'C1b 原生'}
def model(k):
    return LABELS.get(k,k.replace('C1b_bias_','C1b '))
def table(headers,rows):
    return ['','|'+'|'.join(headers)+'|','|---|'+'---:|'*(len(headers)-1)]+['|'+'|'.join(map(str,row))+'|' for row in rows]+['']
def frac(v):
    return f'{v}/32 ({v/32:.1%})'
def count_table(arms,checks):
    counts={model(k):v['counts'] for k,v in arms.items()}
    out=table(['连接头','连通','physical','success','二维拓扑正确','成功且拓扑正确'],
              [[name]+[frac(c[k]) for k in (*KEYS,'success_topology')] for name,c in counts.items()])
    out+=['主轨迹每次刷新都重新选树，终态后仅对满足条件的失败个案启动 W1。下表的中途断连指主轨迹 0 到 16 步的 9 次刷新中至少出现过一次不连通。失败项按最终采用的结构计数，允许重叠。']
    out+=table(['连接头','中途断连','主程成功','W1 触发','W1 采用','碰撞','硬重叠','绝对键长','目标键长','方向','碰撞且目标键长'],
        [[model(k),checks[k]['intermediate_disconnected']]+[m['counts'][j] for j in
          ['main_success','W1','adopted','failed_collision_ok','failed_ok_overlap','failed_absolute','failed_ok_target','failed_ok_direction']]+
          [checks[k]['collision_and_target']] for k,m in arms.items()])
    return out+['physical 要求连通、化学有效、绝对键长合格、无碰撞且未逸出口袋。success 还要求目标键长和方向合格。绝对键长范围为 1.10–2.00 Å，目标键长容差为 0.35 Å。硬重叠指跨片段原子间距小于 1.10 Å。方向检查仅对秩至少为 2 的片段生效，余弦下限为 0.35。二维拓扑以去立体标记、规范化的裸核分子图一致为准，独立于三维成功判定。','']

def calibration_text(ph):
    a=ph['arms']
    def contrast(name,ref):
        d=paired(a[name],a[ref])
        x=d['success']
        return [model(name)+' 相对 '+model(ref)]+[f"{d[k]['gain']:+d}" for k in KEYS]+[len(x['gained_ids']),len(x['lost_ids'])]
    out=['从 CrossDocked 严格未见组的 32 个不同父体各取 1 对，2–3、4–6、7+ 片段分别为 11、11、10 例。固定种子 14317，核对 32 个初态哈希。使用冻结 SigmaDock 和 OLD18_TREE_OPEN、T15_ORIGNOISE、W1，主轨迹 17 步，条件精修 9 步。C0 与 C1 原生两组从昨晚的已核验轨迹读取。四组新对照在每次刷新和终态都只给单键相对无边的 logit 差加上偏移，混合组额外改用冻结 C0 的方向分。','',
         '### 阈值与方向的配对差异']
    contrasts=[contrast(k,'C1_raw') for k in a if k.startswith('C1_bias_')]
    contrasts.append(contrast('C1_edge_1.75_plus_C0_dir','C1_bias_1.75'))
    out+=table(['对照','连通差','physical 差','success 差','拓扑差','新增成功','失去成功'],contrasts)
    out+=['- 三个偏移都只多成功 1 例，编号为 15703。+1.75 与 +2.00 消除了主程刷新中的断连，最终连通 31 例，但成功仅 18 例。+1.75 组的 14 个失败中，13 个有碰撞，11 个有目标键长问题，两项重叠 10 个。阈值修复只追回了原先与 C0 相差的 9 例中的 1 例。',
          '- 固定 +1.75 并切换到 C0 方向后，连通从 31 例增至 32 例，physical 从 19 例增至 21 例。碰撞从 13 例降到 8 例，硬重叠从 10 例降到 5 例，目标键长失败从 11 例降到 7 例。方向失败总数仍为 4 例。新增成功与失去成功各 5 例，净变化为 0，正确拓扑保持 4 例。',
          '- 方向替换会改变后续扩散位姿与下一次边预测。上述差异反映替换整个方向分支的闭环效果。单种子小面板无法分离所有因果贡献，失败项目也不能相加。','']
    return out

def phase1_report():
    ph=read('PHASE1_CALIBRATION_32.json')
    checks=phase1_check()
    lines=['# v6-2d 第一阶段 · 零重训 3D 校准','',
        '**建议继续检查碰撞与目标键长。** 偏移可以修复部分断连，四组新对照均为 18/32 成功，未追回 C0 的 26/32。','']
    lines+=count_table(ph['arms'],checks)+calibration_text(ph)
    lines+=['首次汇总发生路径拼接异常，进程已退出。修正后重跑四组，+1.50 的 32 条主轨迹和 20 条 W1 轨迹与首次运行逐例核对，初态、终态、输出图及评分一致。','']
    save('PHASE1_SUMMARY_ZH.md','\n'.join(lines))

def metric_table(entries):
    return table(['模型','子集','对数','PR-AUC','F1','整树','方向 Top-1','方向 Top-3','平均端头 Å','总 RMS Å','综合分'],
         [[k,label,m['count'],f"{m['pr_auc']:.4f}",f"{m['f1']:.4f}",f"{m['tree']:.2%}",f"{m['top1']:.2%}",
          f"{m['top3']:.2%}",f"{m['mean_tip_A']:.3f}",f"{m['rms_A']:.3f}",f"{m['score']:.5f}"] for k,label,m in entries])
def threshold_lines(res):
    out=['## 校准阈值','',
         '在 CD 全体验证集上逐一检查 OPEN 选树。每个阈值的平衡分取连通率和已选边精确率的调和均值，优先最大值，并列时取最接近 0 的点。区间取峰值附近平衡分相差不超过 0.01 的连续网格。选边假边率以已选边为分母，候选假阳性率以所有合法负边为分母。','']
    for t,z in res['thresholds'].items():
        th=z['peak']['threshold']
        low,high=z['interval']
        out+=[f'### t={t}','',f'网格最优阈值为 {th:+.2f}，参考区间为 [{low:+.2f}, {high:+.2f}]。'+('峰值在边界，网格外未验证。' if th in (-2.,1.) else '')]
        out+=table(['阈值','偏移','连通率','选边假边率','候选假阳性率','整树可选率','平衡分'],
          [[f"{q['threshold']:+.2f}",f"{-q['threshold']:+.2f}"]+[f'{q[x]:.2%}' for x in ['connected','selected_false_fraction','negative_fpr','tree']]+[f"{q['balance']:.5f}"] for q in z['points']])
    bias=res['calibrated_bias']
    return out+[f'闭环按预先指定的 t=0.05 网格峰值选择全程偏移 {bias:+.2f}。'+('偏移为零，复用原生轨迹。' if bias==0 else '该选择只使用验证集连通率与选边精确率，未用 32 例的成功数调参。'),'']

def ablation_lines(res):
    out=['## Test B · 口袋消融','',
        '同一带噪位姿下比较正常、无口袋、跨父体打乱口袋。打乱时排除相同父体和相同口袋哈希。C1 与 C1b 均在统一的口袋参考系和逐图随机流下重新评估。']
    for t in res['ablation']:
        out+=['',f'### t={t}']
        out+=metric_table([(name+' '+lab,s,modes[mode][scope])
            for name,modes in [('C1',res['reference_ablation'][t]),('C1b',res['ablation'][t])]
            for mode,lab in [('normal','真实'),('null','无口袋'),('shuffled','打乱')]
            for scope,s in [('all','全体'),('unseen','严格未见')]])
        out+=table(['模型与对照','全体综合分增益','严格未见综合分增益','全体平均绝对边分变化','方向首选变化率'],
            [[f'{name} 真实减{lab}']+[f"{modes['normal'][scope]['score']-modes[mode][scope]['score']:+.5f}" for scope in ['all','unseen']]+
             [f"{modes[mode]['paired']['mean_abs_logit_delta']:.5f}",f"{modes[mode]['paired']['direction_switch']:.2%}"]
             for name,modes in [('C1',res['reference_ablation'][t]),('C1b',res['ablation'][t])]
             for mode,lab in [('null','无口袋'),('shuffled','打乱')]])
    ci=res['pocket_bootstrap']
    out+=['### 低噪下的口袋增益变化','',
          f"全体验证集按 {ci['parents']} 个父体进行 1,000 次配对自助重采样。每次保留同一父体的全部验证对，重算综合分。区间为增益之差的 95% 百分位区间，反映固定模型和验证样本的波动，未涵盖训练种子与选模不确定性。",'']
    for mode,label in [('null','无口袋'),('shuffled','打乱口袋')]:
        r=ci[mode];d=r['increase']
        desc='增益增强' if d['low']>0 else '增益减弱' if d['high']<0 else '尚不能判定增益有明确变化'
        out+=[f"- 相对{label}，昨晚 C1 的增益为 {r['C1_archived']:+.5f}，本次统一参考系复评 C1 为 {r['C1']['point']:+.5f}，C1b 为 {r['C1b']['point']:+.5f}。相对本次 C1 的增益变化为 {d['point']:+.5f}，区间 [{d['low']:+.5f}, {d['high']:+.5f}]，{desc}。"]
    return out+['']
def build_report(res):
    stats=res['postflight']
    checks=stats['verified_trajectory_counts']
    ph=read('PHASE1_CALIBRATION_32.json')
    arms=res['sampling'];meta=res['stage2'];t=read('UNIT_TESTS.json')
    low=res['comparison']['0.05']
    c0,c1,b=[low[k]['unseen'] for k in ('C0','C1','C1b')]
    names=[k for k in arms if k.startswith('C1b')]
    targets=dict(PR_AUC_092=b['pr_auc']>=.92,tree_085=b['tree']>=.85,tree_C0=b['tree']>=c0['tree'],
                 top1_C0=b['top1']>=c0['top1'],top3_C0=b['top3']>=c0['top3'])
    res['targets_unseen_t005']=targets
    c0s=arms['C0']['counts']
    headline='当前组装流程建议保留 C0。'
    if any(arms[k]['counts']['success']>=c0s['success'] and arms[k]['counts']['topology']>=c0s['topology'] for k in names):
        headline='C1b 有配置在本面板的成功数和拓扑正确数上达到 C0，建议扩展多种子验证。'
    lines=['# v6-2d 裸核连接头 C1b · 校准、微调与验收','',f'生成于 {now()}。仅使用 GEOM 和 CrossDocked 训练与验证缓存，未访问官方测试集。','',
           '## 结论','',f'**{headline}** 全部估计都来自验证集，其中 32 例闭环面板也属于该验证集。','',
           f"- 严格未见骨架组在 t=0.05 的 C1b 边 PR-AUC 为 {b['pr_auc']:.5f}，整树可选率为 {b['tree']:.2%}，相比本次复评 C1 变化 {(b['tree']-c1['tree'])*100:+.2f} 个百分点。方向 Top-1 为 {b['top1']:.2%}，Top-3 为 {b['top3']:.2%}。",
           '- C1 校准与方向替换的四组成功数均为 18/32。C0 成功 26/32，二维拓扑正确 7/32。']
    for k in names:
        d=arms[k]['counts']
        lines+=[f"- {model(k)} 连通 {d['connected']}/32，physical {d['physical']}/32，成功 {d['success']}/32，二维拓扑正确 {d['topology']}/32，同时成功且拓扑正确 {d['success_topology']}/32。"]
    misses=[v for v,u in zip(arms['C1b_raw']['rows'],arms['C0']['rows'],strict=True) if u['success'] and not v['success']]
    res['C0_only_success_audit']=dict(ids=[x['id'] for x in misses],failures={k:sum(x['failed_'+k] for x in misses) for k in GUARDS})
    lines+=['- 零阈值整树指标已超过 C0。方向 Top-1 和 Top-3 仍有差距。提高有口袋样本比例后，C1b 的正常口袋相对空口袋的低噪综合分增益降至 +0.00402。',
        f"- 配对比较中，C0 成功而 C1b 原生失败的 {len(misses)} 例里，{sum(x['failed_collision_ok'] for x in misses)} 例有碰撞，{sum(x['failed_ok_target'] for x in misses)} 例目标键长未通过，{sum(x['failed_ok_direction'] for x in misses)} 例方向未通过。建议优先排查组装过程中碰撞与目标键长的共同变化。所有组的正确二维拓扑都集中在 2–3 片段组。"]
    lines+=table(['严格未见低噪验收项','目标','实测值','结论'],
       [[label,fmt.format(target),fmt.format(actual),'达到' if actual>=target else '未达到']
         for label,target,actual,fmt in [('边 PR-AUC',.92,b['pr_auc'],'{:.5f}'),('整树达标线',.85,b['tree'],'{:.2%}'),
              ('整树对齐 C0',c0['tree'],b['tree'],'{:.2%}'),('方向 Top-1 对齐 C0',c0['top1'],b['top1'],'{:.2%}'),
              ('方向 Top-3 对齐 C0',c0['top3'],b['top3'],'{:.2%}')]])
    lines+=['## 第一阶段 · 零重训排查','']+calibration_text(ph)+['完整分解见下方闭环对照表。原始结果保存在 [PHASE1_CALIBRATION_32.json](PHASE1_CALIBRATION_32.json)。','',
         '## 第二阶段 · 训练和选模','',
         f"从上一轮 GEOM 第 21,000 步预训练权重加载，冻结 SigmaDock EMA。完成 {meta['steps']:,} 步，共 {len(res['validation'])} 轮验证，最佳步为 {meta['best_step']:,}，综合分 {meta['best_score']:.6f}。{'触发早停。' if meta['early_stop'] else '未提前结束。'}训练记录累计 {meta['seconds']/3600:.2f} 小时，断点切换期间的部分验证及等待未计入。",
         '',
         f"每批 7 条 CD 和 1 条 GEOM。CD 独立丢口袋概率 0.05，实测丢弃 {meta['cd_drops']:,} 条，全部输入实际有口袋比例 {meta['observed_pocket_fraction']:.3%}，期望 83.125%。GEOM 沿用 K=5 的 Murcko 权重。AdamW 学习率从 1.5×10⁻⁴ 余弦退火至 10⁻⁶，权重衰减 10⁻⁴，梯度裁剪 1.0，耐心 5 轮。",
         '',
         '边损失按分子先平均各类交叉熵，再对非空类别等权平均，去掉单侧难负例惩罚。总损失为边损失加两倍方向软交叉熵。沿用训练集标定温度，CD 为 0.26766 Å，GEOM 为 0.25266 Å。有口袋样本使用原始口袋坐标，GEOM 与丢口袋样本仅用带噪配体构建坐标系。多项变化同时生效，不能把微调后的单项变化归因于某一训练改动。','',
         '每轮在 CD 5,197 对和 GEOM 1,000 条上以两个时间点评估。选模只看 CD 严格未见组 t=0.05 的边 PR-AUC、零阈值整树可选率和方向 Top-1 的算术平均。下表同时展示 GEOM 未见组低噪分数。']
    vals=[]
    for v in res['validation']:
        m=v['metrics']['c']['0.05']['unseen']
        vals.append([v['step'],f"{m['pr_auc']:.5f}",f"{m['tree']:.2%}",f"{m['top1']:.2%}",f"{m['top3']:.2%}",
          f"{v['score']:.6f}",f"{v['metrics']['g']['0.05']['unseen']['score']:.6f}",'最佳' if v['step']==meta['best_step'] else ''])
    lines+=table(['步数','CD PR-AUC','整树','Top-1','Top-3','CD 综合分','GEOM 综合分','选择'],vals)
    lines+=['## 第三阶段 · CD 同一验证集复评','',
        '严格未见由 CD 缓存内相对训练划分的标记定义，不额外排除预训练数据重合。全体含 2,814 对已见和 2,383 对严格未见样本。三个模型共享噪声、坐标和冻结特征。昨晚使用配体坐标系，随机边坐标系也按整批采样，原始数值另存于 RESULTS_C1B.json 中的 archived_comparison。',
        '',
        '边 PR-AUC 按全部合法候选微平均，采用 PR 曲线梯形面积。对称等价合法端点均计为正。F1 使用边分大于 0，整树要求每条参考边的分数均大于 0。方向在参考边上计算，预测前 k 个端口组合中有一组端头 RMS 不超过最优值加 0.05 Å 即命中。平均端头误差对每条边的双端 RMS 取均值，总 RMS 将所有端头一起汇总。']
    for ts,models in res['comparison'].items():
        lines+=['',f'### t={ts}']
        lines+=metric_table([(k,lab,models[k][scope]) for scope,lab in [('all','全体'),('seen','已见'),('unseen','严格未见'),
                   ('2-3','N=2–3'),('4-6','N=4–6'),('7+','N=7+')] for k in ('C0','C1','C1b')])
    lines+=ablation_lines(res)+threshold_lines(res)
    lines+=['## 同面板 3D 闭环对照']+count_table(arms,checks)
    if len(names)>1:
        ch=paired(arms[names[1]],arms['C1b_raw'])['success']
        assert ch['lost_ids']==[98810] and ch['gained_ids']==[]
        a,b=[next(x for x in arms[n]['rows'] if x['id']==98810) for n in names]
        assert a['n']==9 and a['adopted'] and not b['adopted'] and b['failed_ok_protein'] and b['failed_ok_target']
        assert a['main_components'][1:3]==[2,2] and max(b['main_components'])==1
        lines+=['### 校准偏移对闭环的影响','',
            '验证集网格内，两个时间点的最优阈值都落在 −2.00 的下界，未观察到最优阈值回到零附近。C1b 在低噪验证集上的 OPEN 连通率从零阈值的 93.52% 提至 97.67%，已选边假边率从 6.22% 升至 6.66%。建议当前 C1b 闭环保留原生阈值。','',
            '9 片段样本 98810 是两种 C1b 配置之间唯一改变成功判定的样本。原生配置在第 2、4 步暂时分成两个连通分量，随后连通，采用 W1 后成功。加入 +2.00 后主程始终连通，但 W1 结果未被采用，最终出现蛋白碰撞和目标键长超差。两种配置的二维拓扑均未命中。该配对结果表明，提前连通不足以保证最终物理成功。','']
    lines+=['### 配对变化和片段规模']
    pairs=[]
    for name in names:
        refs=['C0','C1_raw','C1_bias_1.75']+([] if name=='C1b_raw' else ['C1b_raw'])
        for ref in refs:
            q=paired(arms[name],arms[ref])
            pairs.append([model(name)+' 相对 '+model(ref)]+[f"{q[k]['gain']:+d}" for k in KEYS]+
                         [len(q['success']['gained_ids']),len(q['success']['lost_ids'])])
    lines+=table(['对照','连通差','physical 差','成功差','拓扑差','新增成功','失去成功'],pairs)
    lines+=table(['组别','2–3 成功','2–3 拓扑','4–6 成功','4–6 拓扑','7+ 成功','7+ 拓扑'],
                 [[model(k)]+[str(m['strata'][s][f])+'/'+str(n) for s,n in [('2-3',11),('4-6',11),('7+',10)]
                    for f in ('success','topology')] for k,m in checks.items()])
    lines+=['## 运行核验','',
        '- 物理 GPU 4 通过 UUID 核验，单可见卡 FP32，关闭 TF32。FP64 仅用于固定特征的解码器不变性测试。本任务的 GPU 进程均已退出。',
        '- 首次第一阶段汇总时路径拼接有误，修正后重跑全部四组。首组复现了 32 条主轨迹与 20 条 W1 轨迹。',
        f"- 首次开训前的拼批门控发现最大差 {np.max(read('frame_incident/UNIT_TESTS.json')['mixed_single_bond_template']):.6f}，在第 0 步中止。改为 v5 的逐图随机边坐标系后，保持原门限，拼批最大差 {np.max(t['mixed_single_bond_template']):.3g}。双模式各三次刚体变换，FP64 双头最大差 {max(max(z['fp64_bond_template']) for key in ['SE3_g','SE3_c'] for z in t[key]):.3g}，FP32 端到端最大差 {max(max(z['fp32_e2e_bond_template']) for key in ['SE3_g','SE3_c'] for z in t[key]):.3g}，丢口袋后扰动蛋白差为 0。冻结编码器无梯度。",
        f"- 三个片段规模各取一例对齐 v5，旧配体坐标系下冻结特征最大差 {max(z['old_ligand_frozen_max_abs'] for z in t['frame_parity']):.6f}。同位姿且同步随机流时，新口袋坐标系的图和位置逐项一致，冻结特征与双头分数最大差为 {max(v for z in t['frame_parity'] for k,v in z.items() if k.startswith('pocket_')):.3g}。",
        f"- 独立核验覆盖 {stats['steps']:,} 条逐步训练记录，{stats['validation_rounds']} 轮验证，{sum(v['main'] for v in checks.values())} 条主轨迹和 {sum(v['w1'] for v in checks.values())} 条 W1 精修轨迹。最佳权重 SHA-256 为 `{meta['sha256']}`。",'',
        '[完整结果](RESULTS_C1B.json) · [逐轮验证](VALIDATION.json) · [门控](UNIT_TESTS.json) · [运行后核验](POSTFLIGHT.json) · [校验清单](ARTIFACTS.sha256)','']
    if 'replay_audit' in res:
        x=res['replay_audit']
        lines+=['## 复评一致性','',
            f"首次诊断在比较浮点指标是否逐值相等时退出。原始低噪全体 PR-AUC 差值为 1.49×10⁻⁹。保留原始记录，重新载入第 {x['selection_step']:,} 步权重执行完整验收，未重新训练或改选模型。各组样本计数、F1、整树率、方向 Top-1 和 Top-3 一致，PR-AUC 最大绝对差小于 1.58×10⁻⁸，综合分最大差小于 5.24×10⁻⁹。低噪六个消融文件均逐字节复现。中噪的平均端头误差和总 RMS 有 6 个分组统计量超出独立核验的 10⁻⁶ 误差提示线，最大差为 {x['max_abs']:.5g} Å，已标记并保留。表格采用复评实测值，原选模结果不变。逐项差异见 [REPLAY_AUDIT.json](REPLAY_AUDIT.json)。",'']
    if (job/'acceleration/JOINED').exists():
        acc=read('acceleration/STATUS.json')
        ab=acc['benchmark']
        res['acceleration']=acc
        pre,post=stats['median_step_s']
        lines+=['## 训练加速核验','',
            f"第 {acc['checkpoint']:,} 步完成后，从完整断点恢复了模型、AdamW 状态、早停计数和随机状态。训练微批上限从 4 提至 8，按大小分批，预取 1 批，合并互不相连的边与方向打分。有效批量、数据比例、学习率与验证计划不变。验证仍按原方式分批。",'',
            f"切换前，原权重的 CD 与 GEOM 双时间点全量指标完全复现。四批训练对照中双头分数最大差为 {max(v['logit'] for v in ab['controls']):.3g}，损失最大差为 {max(v['loss'] for v in ab['controls']):.3g}。FP32 归约顺序有改变，后续权重不保证与旧实现逐位一致。",'',
            f"剔除插入验证的间隔，切换前后训练步耗时中位数分别为 {pre:.3f} 秒和 {post:.3f} 秒，变化 {(post/pre-1):+.1%}。该比较也受同卡负载影响。",'']
    return '\n'.join(lines)
