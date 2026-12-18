from sigmadesign6.common import read,write,table
from experiment import R,LABELS,KEYS,GROUPS,score

NAMES={'v61a_clear':'v6-1a 全清','v15':'v1.5 混训','A':'A 从零','B':'B 精调'}
SETS=dict(all='全体',seen='已见',unseen='严格未见',sp2='sp²',sp3_2='二邻居 sp³',sp3_3='桥头',unseen_sp3_3='严格未见桥头')
MODES={'normal':'正常','null':'无口袋','shuffle':'打乱'}


def fmt(m,signed=False):
    return '|'.join(format(m[k],'+.5f' if signed else '.5f') for k in KEYS)


def report(r):
    cd,g,b,c=r['CD'],r['GEOM'],r['ablation'],r['C']
    arms=r['arms']
    d=r['delta_B_minus_A']
    win=r['winner']
    cfg=read(R/'CONFIG.json')
    u='unseen'
    rows=['# v6-2d-deco｜CD 从零训练与混训后精调','',
       f"**按 CD 严格未见主分，胜出者为 {NAMES[win]}。** A 为 {arms['A']['best_score']:.6f}，B 为 {arms['B']['best_score']:.6f}，B−A 为 {arms['B']['best_score']-arms['A']['best_score']:+.6f}。严格未见 AP 变化 {d['CD'][u]['pr_auc']:+.5f}，macro-F1 变化 {d['CD'][u]['macro_f1']:+.5f}。",'',
       f"相对 v6-1a 全清，B 的 CD 严格未见 AP 变化 {cd['B'][u]['pr_auc']-cd['v61a_clear'][u]['pr_auc']:+.5f}，macro-F1 变化 {cd['B'][u]['macro_f1']-cd['v61a_clear'][u]['macro_f1']:+.5f}。全体 OH 精确率从 v1.5 的 {cd['v15']['all']['classes']['-OH']['precision']:.4f} 变为 B 的 {cd['B']['all']['classes']['-OH']['precision']:.4f}，A 为 {cd['A']['all']['classes']['-OH']['precision']:.4f}。",'',
       f"**无口袋能力**　严格未见 GEOM 的 AP，B 相对 v1.5 变化 {g['B'][u]['pr_auc']-g['v15'][u]['pr_auc']:+.5f}，相对 A 变化 {d['GEOM'][u]['pr_auc']:+.5f}。严格未见 CD 移除口袋后，B 相对 v1.5 变化 {b['B']['null'][u]['pr_auc']-b['v15']['null'][u]['pr_auc']:+.5f}，相对 A 变化 {d['ablation']['null'][u]['pr_auc']:+.5f}。",'',
       '## 对照设计','',
       'B 继承 v1.5 的第 34,000 步权重，预训练阶段已同时接触 GEOM 与 CD。两臂本轮均只使用 CD train，冻结 SigmaDock EMA，保留 5% 独立丢口袋。两臂的学习率、步数和早停策略也不同，差值衡量整套训练方案，无法单独识别 GEOM 的因果贡献。CD 验证参与选模，未使用官方 100 测试集。','',
       '|实验臂|本轮步数|起始学习率|验证间隔|最佳步|主分|实际丢口袋率|','|---|---:|---:|---:|---:|---:|---:|']
    for a,s in arms.items():
        rows.append(f"|[{NAMES[a]}]({s['file']})|{s['trained_steps']}|{s['lr']}|{s['every']}|{s['best_step']}|{s['best_score']:.6f}|{s['drop_rate']:.3%}|")
    rows+=['',f"复核 B 第 0 步主分差 {r['initial_check']['step0_score_diff']:+.9g}。第 0 步仅作核验。两臂前 {r['paired_steps']:,} 步逐步核对 12 条配对 ID、Dropout、抖动时间和实际坐标摘要。B 按主分连续 4 轮未刷新早停，平分时取最早一步。",'',
        'CD 训练有效方向计数与类别权重依 H、F、Cl、CH₃、OH、NH₂ 排列。计数为 '+ ' / '.join(map(str,cfg['cd_counts']))+'，权重为 '+' / '.join(f'{x:.7f}' for x in cfg['weights'])+'。','',
        '## 一　CD 四方对照','',
        '按有效方向汇总。非氢分数为 1−P(H)，AP 采用 average precision，非氢 F1 阈值 0.5，macro-F1 固定计入 H 与五种修饰。无支持或无预测时对应指标取 0。每项差值均为 B 减 A。v6-1a 严格未见桥头由历史全清逐方向预测与同一掩码计算。','',
        '|分组|模型|父体 / 骨架 / 对 / 方向|AP|非氢 F1|macro-F1|','|---|---|---|---:|---:|---:|']
    stats=[]
    def add(group,model,m,label):
        size=' / '.join(str(m[k]) for k in ('parents','scaffolds','pairs','sites'))
        rows.append(f'|{group}|{model}|{size}|{fmt(m)}|')
        for key in LABELS[1:]:
            stats.append(dict(group=label,model=model,label=key,**m['classes'][key]))
    for k in GROUPS:
        for a,m in cd.items():
            add(SETS[k],NAMES[a],m[k],k)
        rows.append(f"|{SETS[k]}|**B−A**|—|{fmt(d['CD'][k],True)}|")
    rows+=['','### 五类精确率 / 召回率 / F1','',
           '|分组|模型|F|Cl|CH₃|OH|NH₂|','|---|---|---|---|---|---|---|']
    for k in GROUPS:
        for a,m in [(NAMES[a],v[k]) for a,v in cd.items()]+[('B−A',d['CD'][k])]:
            cells=['/'.join(format(m['classes'][t][j],'+.4f' if a=='B−A' else '.4f') for j in ('precision','recall','f1')) for t in LABELS[1:]]
            rows.append(f"|{SETS[k]}|{a}|"+'|'.join(cells)+'|')
            if a=='B−A':
                for lab in LABELS[1:]:
                    stats.append(dict(group=k,model=a,label=lab,**m['classes'][lab]))
    rows+=['','## 二　无口袋能力与消融','',
           '|GEOM 分组|模型|分子 / 骨架 / 记录 / 方向|AP|非氢 F1|macro-F1|','|---|---|---|---:|---:|---:|']
    for k in ('all','unseen'):
        for a,m in g.items():
            add(SETS[k],NAMES[a],m[k],'geom_'+k)
        rows.append(f"|{SETS[k]}|B−A|—|{fmt(d['GEOM'][k],True)}|")
    table(R/'classes.csv',stats)
    rows+=['','CD 使用同一跨父体打乱表，降幅为正常口袋 AP 减对应条件 AP。无口袋使用同一 null_pocket 通道。','',
           '|CD 分组|条件|模型|AP|非氢 F1|macro-F1|AP 降幅|','|---|---|---|---:|---:|---:|---:|']
    for k in ('all','unseen'):
        for mode,name in MODES.items():
            for a,m in b.items():
                v=m[mode][k]
                rows.append(f"|{SETS[k]}|{name}|{NAMES[a]}|{fmt(v)}|{m['normal'][k]['pr_auc']-v['pr_auc']:+.5f}|")
            rows.append(f"|{SETS[k]}|{name}|B−A|{fmt(d['ablation'][mode][k],True)}|—|")
    rows+=['','## 三　200 个未见父体挂接','',
        '种子 62003，沿用历史 200 个父体和对应配对，逐一核对 ID。蛋白距离低于 1.50 Å、分子内非键距离低于 1.60 Å 计碰撞，按分子计数。门控还要求键角至少 85°，回退按位点计。','',
        '|实验臂|模式|RDKit 合法率|有修饰分子|新增原子|蛋白碰撞|分子内碰撞|回退|','|---|---|---:|---:|---:|---:|---:|---:|']
    for a,v in c.items():
        for k in ('raw','gated'):
            m=v[k]
            rows.append(f"|[{a}](physical_200_{a}.csv)|v2 {k}|{m['valid']}/200 ({m['valid_rate']:.1%})|{m['decorated']}|{m['attached']}|{m['protein_clash']}|{m['intra_clash']}|{m['fallbacks']}|")
    rows+=['',f"胜出臂 {win} 的 [10 组 gated 预测与参考 SDF](cases/index.csv) 已逐一回读，核验原子序列、键数与坐标。",'',
        '[完整结果](RESULTS.json) · [分类统计](classes.csv) · [验证轨迹](LIVE_PROGRESS.md) · [快速检查](UNIT_TESTS.json) · [配置](CONFIG.json) · [摘要](ARTIFACTS.sha256)']
    write(R/'REPORT_V6_2D_DECO_ZH.md','\n'.join(rows)+'\n')
