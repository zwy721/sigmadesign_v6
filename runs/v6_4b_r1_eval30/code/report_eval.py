"""Render an audited, descriptive post-hoc comparison."""
from fixed_eval import GROUPS,R,SEAL,read,write,sha,oldread,execute,state,sealed
import math
from html import escape

LABELS=dict(zip(GROUPS,['Real','Null','Donor','Reference']))
REAL,EMPTY,DONOR,REF=GROUPS

def pct(x):
    return 'NA' if x is None else f'{100*x:.1f}%'

def f(x,p=3):
    return 'NA' if x is None else f'{x:.{p}f}'

def ci(d,p=3,scale=1):
    if d['value'] is None:return 'NA'
    fmt=lambda x:f'{scale*x:+.{p}f}'
    m=fmt(d['value'])
    if d['ci95'] is None:return m+' [NA]'
    return m+' ['+', '.join(map(fmt,d['ci95']))+']'

def forest(panels):
    """Changes in percentage points with the same target-cluster resamples."""
    keys=[('success','完整通过率'),('success_pass3','Pass@3'),('strict','新增修饰且通过'),
          ('molecule_novel','分子新颖度'),('scaffold_novel','骨架新颖度'),('after_high_affinity','优化后优于原生')]
    a=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 500" width="1120" height="500" role="img">',
       '<title>R1 相对 4a-B 的组间比例差及 95% 口袋自举区间</title>',
       '<rect width="1120" height="500" fill="#f8fafc"/>',
       '<g font-family="system-ui, sans-serif" font-size="16" fill="#152e44">']
    def line(x,y,u,v,stroke,width=1):
        a.append(f'<line x1="{x:.1f}" x2="{u:.1f}" y1="{y:.1f}" y2="{v:.1f}" stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"/>')
    def txt(x,y,s,size=16,bold=False,anchor='start',c='#152e44'):
        a.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{600 if bold else 400}" text-anchor="{anchor}" fill="{c}">{escape(s)}</text>')
    txt(30,37,'Real 组变化 · R1 减 4a-B',23,True)
    txt(1087,36,'比例差　百分点　｜　线段为 95% 区间',16,False,'end')
    for j,(_,name) in enumerate(keys):
        y=143+52*j
        txt(31,y+5,name,16,True)
        line(29,y+26,1091,y+26,'#e0e8f0')
    items=[('all','全体 30 口袋','#007565'),('proposer_double_unseen','双未见 9 口袋','#5252b6')]
    values=[[panels[s]['vs_4a'][REAL]['difference_in_means'][k] for k,_ in keys] for s,_,_ in items]
    extreme=max([.25]+[abs(t) for b in values for d in b for t in (d['ci95'] or [])])
    limit=math.ceil(extreme*10)*10
    for i,(_,label,color) in enumerate(items):
        x0=199+i*457
        def pos(k):return x0+170+164*k/limit
        txt(x0,78,label,18,True,c=color)
        for k in (-limit,-limit/2,0,limit/2,limit):
            line(pos(k),115,pos(k),429,'#788e9e' if k==0 else '#dde5ef',2 if k==0 else 1)
            txt(pos(k),107,f'{k:+.0f}' if k else '0',14,anchor='middle')
        for j,d in enumerate(values[i]):
            y=143+52*j
            if d['ci95'] is not None:
                l,r=map(lambda t:pos(100*t),d['ci95'])
                line(l,y,r,y,color,3)
                for u in (l,r):line(u,y-6,u,y+6,color,2)
            if d['value'] is not None:
                point=100*d['value']
                a.append(f'<circle cx="{pos(point):.1f}" cy="{y}" r="6.5" stroke="#ffffff" stroke-width="1.5" fill="{color}"/>')
                txt(x0+407,y+5,f'{point:+.1f}',16,True,'end',color)
    txt(30,467,'各组按实际分母计算，整口袋配对重采样 2,000 次。双未见子集只作诊断。',15)
    a.extend(['</g>','</svg>'])
    write('PAIRED_CHANGES.svg','\n'.join(a)+'\n')

def run():
    doc=sealed()
    cfg=read('CONFIG.json')
    data=read('PAIRED_VS_4A.json')
    assert data['protocol_sha']==sha(R/(SEAL+'.json'))
    panels=data['panels']
    p=panels['all']
    w=read('WITNESS_UPGRADE_TESTS.json')['reference']
    results=read('DENOVO_30_RESULTS.json')
    sc=read('SCORING.json')
    case=read('CASE_INDEX.json')
    rep=data['reference_replay']
    verdict=read('INTERPRETATION.json')
    out=[]
    def para(s):out.extend([s,''])
    def table(header,rows):
        def line(cells):
            assert len(cells)==len(header)
            return '| '+' | '.join(map(str,cells))+' |'
        out.extend([line(header),line(['---']*len(header))])
        out.extend(line(row) for row in rows)
        out.append('')
    def v(x,key):return x[key]['value']
    def entries(panel):
        for m,short in LABELS.items():
            for key,label in [('old','4a'),('new','R1')]:
                yield label+' '+short,panel[key][m],panel[key+'_counts'][m]
    forest(panels)
    para('# SigmaDesign v6-4b R1　30 口袋后验配对复核')
    para('**'+verdict['recommendation']+'** '+verdict['reason'])
    para(cfg['scope']+'本面板用于诊断和制定下一次实验计划，不能作为独立盲测。')
    para('比较对象为 **4a-B（T=0.75）** 和 **R1_CD_Reg（T=0.85）**，均采用 top_p=0.90。提议器权重、温度和求解器同时变化，结果反映三者的组合。Reference 只更换求解器。模型更新 0 步，30 个已有 EqV2 缓存直接只读复用。')
    para('![两套面板的比例差和双侧区间](PAIRED_CHANGES.svg)')
    para('## 1　求解器与冻结后端核验')
    para(f"原来因预算超限被挡在 3D 后端之外的 5 个口袋中，恢复 {w['recovered']} 个，新增 {rep['entered']}/15 个后端调用。新增任务中，{rep['success']} 个完整通过，{rep['strict']} 个严格通过，{rep['pass3']}/5 个口袋至少通过一次。旧版与新版搜索节点 p95 分别为 {f(w['old']['p95_nodes'],1)} 和 {f(w['new']['p95_nodes'],1)}，耗时 p95 分别为 {f(w['old']['p95_ms'],2)} 和 {f(w['new']['p95_ms'],2)} ms。单次预热计时受主机负载影响。")
    para(f"原有 {rep['shared']} 个共同参考任务的输入、初始位姿和随机流摘要均一致。{rep['same_fields']} 个任务的主要组装和门控字段完全匹配，裸核与完整分子二进制文件逐字节相同 {rep['identical_files']}/{rep['compared_files']}，Vina 成对读数完全相同 {rep['matched_scores']}/{rep['scored']}。全部可行树经 independent_check 独立复核。")
    para('片段数 2–10，原始布局上限 250,000，搜索节点上限 25,000。Real、Null、Donor 每槽最多 8 次，首个可行袋进入 3D。Reference 仅用固定参考多重集，静态检查一次。四组都用目标真实蛋白口袋，种子 14317、28109、46703，各槽最多一次主调用。Witness 不向冻结后端提供连接。')
    para('固定 Hybrid 使用 C1b 选边、C0 选方向，沿用 M2_W1_TRIG 和稀疏 W1 救援。physical 要求连通、化学合法、跨片段键长 1.10–2.00 Å，且通过区域、硬重叠和碰撞检查。裸核成功还要求刚体有效、目标键长误差 ≤0.35 Å、秩 ≥2 的片段方向余弦 ≥0.35。')
    para('Deco_ArmA 清除输入手性、禁用占用端口，再以 directions_v2 挂接。完整通过要求裸核成功、RDKit 合法、单连通，蛋白距离 ≥1.50 Å、分子内非键 ≥1.60 Å，后者保留两跳原子对。新增修饰角 ≥85°。严格通过另需新增至少一处修饰。')
    para('## 2　四组复核')
    para('表中 4a 与 R1 分别代表原方案和本次方案。Reference 无需提议器，版本仅表示所用求解器。分母保留所有计划任务，Pass@3 按至少一次完整通过的口袋计。碰撞按原子对计，顺序为蛋白 / 分子内。分子指标取通过门控的完整分子。袋重原子 MAE 分别基于首次提议和最终通过槽实际组装的裸核。')
    for subset,title in [('all','全体'),('proposer_double_unseen','提议器口袋和 Murcko 骨架双未见')]:
        z=panels[subset]
        n=z['n'];den=z['slots']
        para(f'### {title} · {n} 个口袋，每组 {den} 槽')
        rows=[];med=[]
        for key,x,o in entries(z):
            c=o['counts'];a=o['contacts'];b=o['pass3']
            def collisions(prefix):return str(a[prefix+'protein'])+'/'+str(a[prefix+'intra'])
            rows.append([key,f"{c['first_ok']}/{den}",c['backend'],c['connected'],c['physical'],c['bare_success'],
                f"{c['success']}/{den} ({pct(c['success']/den)})",f"{b['success']}/{n}",f"{c['strict']}/{den}",f"{b['strict']}/{n}",
                collisions('bare_contacts_'),collisions('final_contacts_new_')])
            med.append([key,c['success'],pct(v(x,'molecule_novel')),pct(v(x,'scaffold_novel')),
                f(v(x,'diversity_global')),f(v(x,'within_pocket_diversity')),x['within_pocket_diversity']['n'],
                f(v(x,'QED')),f(v(x,'SA')),f(v(x,'MW'),1),
                f(v(x,'bare_MAE_first'))+' / '+f(v(x,'bare_MAE_passed'))])
        table(['方法','首次','进 3D','连通','physical','裸核成功','完整通过','Pass@3','严格','严格 P@3','裸核碰撞','修饰新增'],rows)
        table(['方法','n','分子新颖','骨架新颖','总体多样','口袋内','有效口袋','QED','SA','MW','MAE 首次 / 通过'],med)
    para('新颖度参照 4a 与本轮共用的净化 CD＋GEOM 训练并集，分子用 InChIKey 前 14 位，Murcko 忽略立体，空骨架合为一类。多样性为 1 减平均两两 Morgan Tanimoto，半径 2、2,048 位、不计手性。每个口袋至少有两个通过分子才计入口袋内多样性。')
    para(verdict['quality'])
    para('## 3　Vina 与修饰差值')
    para(f"使用 Vina {sc['versions']['vina']}、Meeko {sc['versions']['meeko']}。已得到 {sc['n']}/{sc['attempted']} 个原始和优化后读数对。受体、评分盒和质子化准备流程与 4a 对齐。原坐标直接 score()，再局部 optimize(max_steps=200)。优化后重查立体和几何，不回填原生成成功。分值取 Vina 总分，单位 kcal/mol，越低越有利，仅作对接诊断。")
    para('原生差为完整分子减同口袋晶体配体，HA 为分值严格低于配对原生的比例，平局不计。修饰差为同一任务的完整分子减裸核。表内斜线两侧依次为原始和优化后结果，右列为优化后完整分子再次通过检查的数量。')
    for subset,title in [('all','全体'),('proposer_double_unseen','双未见')]:
        z=panels[subset]
        native=z['native']
        para(f"### {title} · 原生配体等口袋均值 {f(v(native,'before'))} / {f(v(native,'after'))}，n={native['after']['n']}")
        rows=[]
        for key,x,o in entries(z):
            def both(label,fmt=f):return ' / '.join(fmt(v(x,st+'_'+label)) for st in ('before','after'))
            rows.append([key,o['scored'],both('bare'),both('full'),both('vs_native'),both('high_affinity',pct),both('change'),o['post_pass_full']])
        table(['方法','n','裸核','完整','原生差','HA','修饰差','再通过'],rows)
    para(verdict['scoring'])
    para('## 4　配对变化和不确定性')
    para('按口袋整组重采样 2,000 次，固定种子 642011，每次保留全部方法和种子。括号为双侧 95% 百分位区间。下表是 Real 组的 R1 减 4a，各自按实际有效样本重算均值和分母。比例差为百分点。')
    rows=[]
    for metric,title in [('first_ok','首次可行率'),('backend','进入 3D'),('connected','连通率'),('physical','physical'),('success','完整通过率'),
                         ('success_pass3','Pass@3'),('strict','严格通过率'),('molecule_novel','分子新颖度'),('scaffold_novel','骨架新颖度'),
                         ('diversity_global','总体多样性'),('within_pocket_diversity','口袋内多样性'),('QED','QED'),('SA','SA'),('MW','MW'),
                         ('bare_MAE_first','首次裸核重原子 MAE'),('bare_MAE_passed','通过裸核重原子 MAE'),
                         ('before_full','原始 Vina'),('after_full','优化后 Vina'),('before_high_affinity','原始 HA'),('after_high_affinity','优化后 HA')]:
        rate=metric in ('first_ok','backend','connected','physical','success','success_pass3','strict','molecule_novel','scaffold_novel','before_high_affinity','after_high_affinity')
        rows.append([title]+[ci(z['vs_4a'][REAL]['difference_in_means'][metric],1 if rate else 3,100 if rate else 1) for z in panels.values()])
    table(['Real 组指标','全体 30 个口袋','双未见 9 个口袋'],rows)
    para('下表仅保留同口袋、同种子且双方均有读数的共同任务。相对上一表，有效样本构成会变化。版本间差值为 R1 减 4a，其余为本轮左组减右组。')
    rows=[]
    for subset,z in panels.items():
        sets=[(LABELS[m]+' 版本差',z['vs_4a'][m]) for m in GROUPS]+[
            ('Real − '+LABELS[m],z['within_R1'][REAL+'_minus_'+m]) for m in GROUPS[1:]]
        for name,entry in sets:
            x=entry['common_pairs']
            rows.append([z['n'],name,x['after_full']['n'],x['after_full']['pockets'],ci(x['before_full']),ci(x['after_full'])])
    table(['面板','Vina 配对','共同槽','有配对的口袋','原始差','优化后差'],rows)
    rows=[]
    for z in panels.values():
        for m,x in z['new'].items():
            rows.append([z['n'],LABELS[m],x['after_change']['n'],ci(x['before_change']),ci(x['after_change']),
                         x['after_change_added']['n'],ci(x['before_change_added']),ci(x['after_change_added'])])
    table(['面板','Arm A 修饰','全部 n','原始差','优化后差','实际新增 n','新增原始差','新增优化后差'],rows)
    para('完整配对表包含每组 57 项指标、全部组间对比、有效分母和联合成功数。9 个双未见口袋的区间容易受单个口袋影响。跨零的区间按证据不足解释。')
    para('## 5　失败、案例与证据边界')
    rows=[]
    for m,short in LABELS.items():
        r=results['groups']['all']['metrics'][m]
        c=r['counts'];problems=r['failure_slots']
        details='，'.join(f'{name} × {k}' for name,k in sorted(problems.items(),key=lambda t:(-t[1],t[0]))[:5]) or '无'
        rows.append([short,r['proposals'],90-c['backend'],c['backend']-c['bare_success'],c['bare_success']-c['success'],
                     f"{c['adopt']}/{c['trigger']}",details])
    table(['本轮','提议数','提议失败','组装失败','后续失败','W1 采用 / 触发','主要失败标签，可能重叠'],rows)
    para(verdict['limits'])
    count=results['groups']['pipeline_strict']['n']
    para(f"全链条均可确认历史未见的口袋数为 {count}，该子集结果为 NA。9 个双未见口袋仅相对提议器训练集定义。此处区间不覆盖训练种子、后验温度和反复使用面板造成的选择不确定性。官方 100 未读取。")
    para(f"Real 有 {case['available']} 个口袋至少一次严格通过。按预定口袋及种子次序，各取首个严格通过槽，导出 {case['exported']} 组、共 {case['sdf_files']} 份世界坐标 SDF。四份文件分别是组装裸核、修饰分子、参考裸核和原生配体。无人工映射号，按原子顺序复核元素、同位素、键、电荷、三维立体归一化结果及坐标。下表报告写入前后最大逐原子欧氏误差。")
    table(['槽','口袋 SHA 前缀','种子','新增修饰','误差 Å','世界坐标'],
          [[x['slot'],x['pocket'][:12],x['seed'],x['added'],f(x['max_error_A'],8),f"[文件]({x['path']}/)"] for x in case['items']])
    para('[评测配置](CONFIG.json) · [只读锁](INPUT_LOCK.json) · [逐槽结果](TASKS.jsonl) · [完整配对统计](PAIRED_VS_4A.json) · [Vina](SCORING.json) · [复核说明](REPLAY_ZH.md) · [审计](FINAL_AUDIT.json) · [清单](ARTIFACTS.sha256)')
    write('REPORT_V6_4B_R1_EVAL30_ZH.md','\n'.join(out))
    state('report','生成中文报告、配对区间图、案例索引和选模建议')
if __name__=='__main__':execute('report',run)
