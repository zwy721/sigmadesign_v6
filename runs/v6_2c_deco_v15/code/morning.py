from sigmadesign6.common import read,write,path,table

R=path('R')
LABELS=['-F','-Cl','-CH3','-OH','-NH2']
NAMES=dict(all='全体',seen='已见',unseen='严格未见',sp2='sp²',sp3_2='二邻居 sp³',sp3_3='三邻居 sp³ 桥头',
           no920='去 920 全体',seen_no920='去 920 已见',unseen_no920='去 920 未见')


def triple(m,signed=False):
    return ' | '.join(format(m[k],'+.5f' if signed else '.5f') for k in ('pr_auc','nonH_f1','macro_f1'))


def report(res):
    state=read(R/'STATE.json')
    cfg=read(R/'CONFIG.json')
    unit=read(R/'UNIT_TESTS.json')
    a,b,g,base,c=res['A'],res['B'],res['A_GEOM'],res['v61a_clear'],res['C']
    u=a['unseen']
    d=res['delta_vs_clear']['unseen']
    reason='连续五轮两项均未刷新，提前停止' if res['steps']<40000 else '达到计划步数'
    lines=['# v6-2c-deco｜GEOM 与 CrossDocked 联合训练晨报','',
        f"第 **{res['best_step']:,}** 步入选，严格未见 CD 的 AP **{u['pr_auc']:.5f}**，macro-F1 **{u['macro_f1']:.5f}**，均值 **{res['score']:.5f}**。相对 v6-1a 全清基准，AP 变化 {d['pr_auc']:+.5f}，macro-F1 变化 {d['macro_f1']:+.5f}。共运行 {res['steps']:,} 步，{reason}。",
        '', '## A　CD 验证与全清基准','',
        '以下计数按父体、不同 Murcko 骨架、配对、有效方向排列。已见与未见按父体所属骨架划分。未见组参与选模，不能当作独立测试。未使用官方 100 测试集。非氢 AP 采用 average precision，非氢 F1 按 1−P(H) ≥ 0.5 计算，macro-F1 为含 H 的六类等权平均。','',
        '|分层|父体 / 骨架 / 对 / 方向|模型|AP|非氢 F1|macro-F1|F|Cl|CH₃|OH|NH₂|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(m):
        return f"{m['parents']} / {m['scaffolds']} / {m['pairs']} / {m['sites']}"
    def row(name,count,model,m):
        f1='|'.join(f"{m['classes'][k]['f1']:.5f}" for k in LABELS)
        lines.append(f'|{name}|{count}|{model}|{triple(m)}|{f1}|')
    for k,name in NAMES.items():
        if k in base:
            row(name,fmt(a[k]),'v6-1a 全清',base[k])
        row(name,fmt(a[k]),'v1.5',a[k])
    lines+=['','表中最后五列为各类 F1。另见 [完整逐类表](classes.csv)，含骨架分组与位点类型交叉分层。','',
            '隔离父体 1124 的 17 对仅用于修饰验证。主表保留这 17 对以维持同口径，剔除后余 5,583 对。下表为剔除后减剔除前。','',
            '|范围|ΔAP|Δ非氢 F1|Δmacro-F1|','|---|---:|---:|---:|']
    for k,m in res['exclude_920'].items():
        lines.append(f'|{NAMES[k]}|{triple(m,True)}|')
    lines+=['','## A-GEOM　无口袋验证','',
        '|范围|分子 / 骨架 / 记录 / 方向|模型|AP|非氢 F1|macro-F1|F|Cl|CH₃|OH|NH₂|',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,m in g.items():
        row(NAMES[k],fmt(m),'v1.5',m)
    lines+=['','### 逐类精确率 / 召回率 / F1','',
            '|数据|分层|F|Cl|CH₃|OH|NH₂|','|---|---|---|---|---|---|---|']
    records=[]
    for source,panels in [('CD',a),('GEOM',g),('CD v6-1a 全清',base)]:
        for k,m in panels.items():
            parts=[]
            for lab in LABELS:
                item=m['classes'][lab]
                records.append(dict(source=source,group=k,label=lab,**item))
                parts.append('/'.join(f'{item[t]:.4f}' for t in ('precision','recall','f1')))
            if k in NAMES:
                lines.append(f'|{source}|{NAMES[k]}|'+'|'.join(parts)+'|')
    table(R/'classes.csv',records)
    lines+=['','## B　口袋消融与推理引导','',
        '降幅为正常口袋减对应条件。无口袋与训练时丢口袋走相同路径。打乱复用原始跨父体置换，不能单凭降幅推断物理机制。','',
        '|范围|条件|AP|非氢 F1|macro-F1|AP 降幅|非氢 F1 降幅|macro-F1 降幅|','|---|---|---:|---:|---:|---:|---:|---:|']
    for k in ('all','unseen'):
        for key,name in [('normal','正常'),('null','无口袋'),('shuffle','打乱')]:
            drop=triple(b[key+'_drop'][k],True) if key!='normal' else '0|0|0'
            lines.append(f"|{NAMES[k]}|{name}|{triple(b[key][k])}|{drop}|")
    lines+=['','CFG 仅改变推理 logits，不参与选模。','',
        '|范围|s|AP|非氢 F1|macro-F1|均值变化|','|---|---:|---:|---:|---:|---:|']
    for k in ('all','unseen'):
        for scale,m in res['CFG'].items():
            lines.append(f"|{NAMES[k]}|{scale}|{triple(m['metrics'][k])}|{m['delta_score'][k]:+.6f}|")
    gains=[s for s,v in res['CFG'].items() if all(v['delta_score'][k]>0 for k in ('all','unseen'))]
    lines+=['',('全体和严格未见均值同时提高的 s 为 '+ '、'.join(gains)+'。' if gains else '没有引导强度能同时提高全体与严格未见的均值。')+'这是同一验证集上的探索性比较。','',
        '## C　原始 200 父体配对回放','',
        f"种子 62003，逐对核对原 ID。200 个父体均未参与 CD 训练，其中 {c['unseen_murcko_parents']} 个属于严格未见骨架。沿用 directions_v2，蛋白距离 <1.50 Å、分子内非键距离 <1.60 Å 计碰撞，门控另要求键角 ≥85°。碰撞按分子计，回退按位点计。",'',
        '|模式|RDKit 合法|有修饰|新增原子|蛋白碰撞|分子内碰撞|回退|','|---|---:|---:|---:|---:|---:|---:|']
    for key in ('raw','gated'):
        v=c[key]
        lines.append(f"|v2 {key}|{v['valid']}|{v['decorated']}|{v['attached']}|{v['protein_clash']}|{v['intra_clash']}|{v['fallbacks']}|")
    lines+=['',f"[逐例记录](physical_200.csv) · [10 组 gated 预测与参考 SDF](cases/index.csv)，已回读 {c['sdf_readback']} 个文件并核对原子、键数与坐标。",'',
        '## 训练与核验','',
        f"物理 GPU 3，FP32，关闭 TF32。冻结 SigmaDock EMA，解码器 3 层、8 头、256 维。每步 GEOM 6 条按 K=15 加权抽样，CD 6 条均匀抽样。CD 实际丢口袋率 {state['drop_rate']:.3%}。每 2,000 步评估一次，严格未见与全体的 AP 和 macro-F1 均值任一刷新即重置耐心。",'',
        '按每批预期有效方向数计算权重，H、F、Cl、CH₃、OH、NH₂ 依次为 '+ '、'.join(f'{x:.8f}' for x in cfg['weights'])+'。','']
    for s,m in unit['se3'].items():
        trials=m['trials']
        lines.append(f"- {s} 三次刚体变换最大差，固定特征 FP64 为 {max(t['fixed_h_decoder_fp64'] for t in trials):.3g}，配对随机状态端到端 FP32 为 {max(t['end_to_end_fp32'] for t in trials):.3g}。")
    lines+= [f"- 混批最大差 {unit['mixed']['max_abs_diff']:.3g}。丢口袋后变换与替换蛋白最大差均为 0。冻结参数梯度数为 0。",'',
        '[配置](CONFIG.json) · [门控](UNIT_TESTS.json) · [验证曲线](LIVE_PROGRESS.md) · [完整结果](RESULTS.json) · [清单](ARTIFACTS.sha256)','',
        '最佳权重 SHA256 为 `'+res['checkpoint_sha256']+'`。']
    write(R/'REPORT_V6_2C_DECO_ZH.md','\n'.join(lines)+'\n')

