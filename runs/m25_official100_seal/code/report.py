"""Blind report. Only fixed contrasts and archived summaries enter the narrative."""
from estimate import LABELS as FULL,UARMS,METRICS,UNCOND
from locked import *
from figure import draw,LABELS,GROUPS
NAME=dict(zip(FULL,LABELS))
bn,ba,cn,ca=ARMS
un,ub,uc,ua=UARMS
V='v7-final'
PAIRS=[(ba,ub),(ca,ua),(ba,V),(ca,V),(ba,bn),(ca,cn)]
PCT=set(METRICS[:5])|{'clash75','molecule_novel','scaffold_novel','PB_joint','bad_direction','escaped'}
SMALL={'E85','E90','LE','QED','within_macro'}
ENERGIES={'score','min','dock'}
LOWER=ENERGIES|{'clash75','LE','bad_direction','escaped'}
def fmt(x,k=''):
    if x is None:return 'NA'
    if k in PCT:return f'{100*x:.1f}'
    return f'{x:.3f}' if k in SMALL else f'{x:.2f}'
def report():
    s=read('SUMMARY.json')
    cfg=read('CONFIG.json')
    d=s['diagnostics']
    sc=s['scoring']
    gate=s['gate']
    w=s['world']
    fixed(R/'SLOTS.csv',s['checks']['slot_sha'])
    fixed(R/'PAIRED_CI.csv',s['checks']['paired_sha'])
    with (R/'PAIRED_CI.csv').open() as f:
        pairs={(x['panel'],x['comparison'],x['reference'],x['scope'],x['metric']):x for x in csv.DictReader(f)}
    def row(g,a,b,k,scope=None):
        if not scope:scope='endpoints' if k in UNCOND or k in METRICS[:5] else 'common_pass'
        return pairs[g,a,b,scope,k]
    def cell(g,a,b,k,scope=None):
        r=row(g,a,b,k,scope)
        if not r['delta']:return 'NA'
        mult=100 if k in PCT else 1
        def fmt1(y):
            v=float(r[y])*mult
            if v==0.:return '0.00'
            if abs(v)<.0005:return f'{v:+.5f}'
            return f'{v:+.3f}' if abs(v)<.005 or k=='LE' else f'{v:+.2f}'
        return '{} [{}, {}]'.format(*(fmt1(y) for y in ('delta','delta_lo','delta_hi')))
    def mean(a,k,g='all'):
        return s['panels'][g]['arms'][a]['metrics'][k]['mean'][0]
    def tag(a,b,k):
        x=row('all',a,b,k)
        if not x['delta']:return 'NA'
        if float(x['delta_lo'])<=0<=float(x['delta_hi']):return '未分胜负'
        return '胜出' if (float(x['delta'])<0)==(k in LOWER) else '退化'
    def count(a,k,g='all'):return s['panels'][g]['arms'][a]['failures'].get(k,0)
    def gap(a,u,k):
        before=mean(u,k)-mean(V,k)
        after=mean(a,k)-mean(V,k)
        scale=100 if k in PCT else 1
        sign=-1 if k in LOWER else 1
        change='点估计领先' if after*sign>0 else '点估计持平' if after==0 else '差距缩小' if after*sign>before*sign else '差距不变' if after==before else '差距扩大'
        return f'{scale*before:+.2f} → {scale*after:+.2f}（{change}）'
    draw(s)
    text=[]
    def p(v):text.extend([v,''])
    def table(head,lines):
        if isinstance(head,str):head=head.split()
        text.extend(['| '+' | '.join(head)+' |','|:---|'+'---:|'*(len(head)-1)])
        for r in lines:
            check(len(r)==len(head),'table width')
            text.append('| '+' | '.join(map(str,r))+' |')
        text.append('')
    p('# M2.5 单权重小分子生成 · Official CrossDocked 100 封箱')
    p(f'**1　M2.5 提高了固定袋的完整通过率和自提袋的严格通过率，但固定袋软碰撞增加。** 固定 R1 袋时，完整通过率从 {mean(ub,"success"):.1%} 变为 {mean(ba,"success"):.1%}。从蛋白自提袋时，完整通过率从 {mean(ua,"success"):.1%} 变为 {mean(ca,"success"):.1%}。两种条件均使用 A3 与 D2。两组的三项 Vina 配对区间均覆盖零。下表列出 M2.5 减 U1 的配对差和 95% 区间。')
    table('指标 固定袋 判定 自提袋 判定',([name,cell('all',ba,ub,k),tag(ba,ub,k),cell('all',ca,ua,k),tag(ca,ua,k)] for name,k in zip(
          ['完整通过 pp','严格通过 pp','软碰撞 pp','Score','Min','Dock'],['success','strict','clash75',*ENERGY])))
    p('通过率按所有槽计算，软碰撞及能量差按双方共同通过且可测的槽计算。能量与碰撞越低越好。区间覆盖零时，样本不足以判定胜负或证明等效。pp 为百分点，能量单位为 kcal/mol。')
    p('**2　相对七组件 v7-final，完整通过率与 Dock 的点估计差距缩小，尚不能确认追平。** 两个 A3 臂均保留了原位 Score、软碰撞和骨架新颖度优势。 下表横向比较各自通过集的均值。箭头左侧为 U1 相对 v7-final 的差，右侧为 M2.5 相对 v7-final 的差。判定列另用 M2.5 对 v7-final 的逐槽配对区间，保留分母差异。')
    table('指标 固定袋 配对判定 自提袋 配对判定',([name,gap(ba,ub,k),tag(ba,V,k),gap(ca,ua,k),tag(ca,V,k)] for k,name in
          [('success','完整通过 pp'),('dock','Dock'),('score','原位 Score'),('clash75','软碰撞 pp'),('scaffold_novel','新骨架 pp')]))
    p('**3　两个 A3 臂的方向失败均减少，逃逸仍多于 v7-final。** 相对 U1，固定袋几何联合通过率变化很小，自提袋提高了约 1.57 个百分点。两组几何通过率的配对区间均覆盖零。 下表按失败槽统计方向和逃逸标签。几何列仅统计原始通过分子，从未使用 Vina 优化后的坐标。v7-final 归档缺少同口径的 PoseBusters 逐槽结果与完整原始坐标，保留 NA。')
    table('方法 失败槽 方向不合格 逃逸 PB联合通过',([NAME[a],1000-s['panels']['all']['arms'][a]['passed'],count(a,'bad_direction'),count(a,'escaped'),
            'NA' if a==V else f"{mean(a,'PB_joint'):.2%}"] for a in [V,ub,ba,ua,ca]))
    p(f'**分层限制。** 严格双未见的 37 个口袋中，自提袋完整通过率从 U1 的 {mean(ua,"success","strict"):.1%} 变为 M2.5 的 {mean(ca,"success","strict"):.1%}，差值为 {cell("strict",ca,ua,"success")} 个百分点。全体口袋的点估计变化未在每个分层复现。')
    p('![三张面板的十二路比较与整口袋置信区间](PROGRESSION_M25.svg)')
    p('## 封箱边界与可复核性')
    p(f'训练、调参、选模均为 0。只加载双模态 `best_m25_unified.pt`，SHA256 为 `{MODEL_SHA}`。本次仅检验小分子路径。蛋白图、面板、固定种子、初始袋和先验均与 U1 一致。M2.5 使用开发阶段锁定的编辑阈值 0.79，U1 原值为 0.75。因此跨模型差异也包含各自已锁定的阈值。')
    p('B 的四代历史输入逐槽核对。C 的进程禁止读取 R1，按温度 0.85、top-p 0.90 采样，最多 8 次，成树预算 25,000。每个 B 或 C 槽的 NN 和 A3 共用 17 步 M2_OPEN_BASE 主轨迹。NN 回拨也不加手写力。A3 仅在触发后缀时使用 M 档 0.90×Bondi 排斥，α 为 0.3817202299833298。编辑按 k=6 回拨 11+9 步，沿用原单调保护。无环位点沿用原裸核并正常过化学与碰撞门控，严格通过记 0。')
    p(f'GPU 0、1、2 逐卡核验 UUID，确定性 FP32。三个代表口袋各变换三次，力误差最高 {gate["max_force"]:.3g}，四头误差最高 {gate["max_head"]:.3g}。在 {w["verified_world_files"]:,} 份 D0/D2 记录上独立复算世界坐标，最大回写误差 {w["max_abs_world_A"]:.3g} Å。审计测试覆盖四臂。全程禁止原生参考配体和其他模型权重。')
    p(f'生成锁 {w["sealed"]}，释放 GPU {w["releases"]["released.json"]["time"]}，案例锁 {w["cases_locked"]}，首次评分 {w["first_score"]}。受体共 99 份，ID 24 依原协议保留在生成分母中，所有 Vina 指标缺失。')
    p('## 三面板完整横评')
    p('每臂每口袋 10 个相同种子。完整通过要求化学、单连通、组装与硬碰撞检查全部通过。严格通过还要求至少一次实际修饰。P@3 和 P@10 使用前 3 次及全部 10 次的至少一次通过，严@10 使用严格通过。两个子集有重叠。')
    p('软碰撞按通过分子中存在 <0.75×Bondi 蛋白接触的比例计。E85/E90 为对应阈值的重叠平方和，最近距离单位 Å。LE 为逐分子 Dock/重原子数均值。新颖度参考 CD 与 GEOM 合集的 142,890 个分子键和 49,507 个去手性 Murcko 骨架键。同袋多样性为 Morgan 半径 2、2048 位指纹的平均 1−Tanimoto，先算各口袋再对至少两次成功的口袋等权平均。')
    for g,title in GROUPS.items():
        p('### '+title)
        panel=s['panels'][g]['arms']
        def vals(a,cols):return [fmt(mean(a,k,g),k) for k in cols.split()]
        table('方法 通过数 完整% 严格% P@3% P@10% 严@10% 软碰撞% E85 E90 最近Å',
              ([NAME[a],panel[a]['passed'],*vals(a,'success strict pass3 pass10 strict10 clash75 E85 E90 min_protein_A')] for a in FULL))
        table('方法 Dock数 Score Min Dock 重原子 LE QED SA 分子新颖% 骨架新颖% 同袋多样性',
              ([NAME[a],panel[a]['metrics']['dock']['n'],*vals(a,'score min dock heavy LE QED SA molecule_novel scaffold_novel within_macro')] for a in FULL))
        p('**整口袋配对差与 95% CI**')
        table('对比 完整pp 严格pp 软碰撞pp 共同通过数',
              ([NAME[a]+' − '+NAME[b],*[cell(g,a,b,k) for k in ('success','strict','clash75')],row(g,a,b,'clash75')['n_cmp']] for a,b in PAIRS))
        table('对比 Score Min Dock 重原子 LE',
              ([NAME[a]+' − '+NAME[b],*[cell(g,a,b,k) for k in [*ENERGY,'heavy','LE']]] for a,b in PAIRS))
    p('每个面板以 642011 为种子，对整口袋有放回抽样 2,000 次。每次保留同一口袋的十个种子及所有臂。区间为 2.5% 和 97.5% 分位数，未作多重比较校正。能量和性质的配对表使用共同通过槽，主表按各自通过集统计，二者差值会有区别。其他比较和有效分母见 [配对表](PAIRED_CI.csv)。')
    p('## 失败、编辑与修饰')
    causes=Counter()
    for method in FULL:causes.update(s['panels']['all']['arms'][method]['failures'])
    p('同一失败槽可能有多个标签。下表每列为槽数，分面板统计见 [汇总](SUMMARY.json)。')
    keys=[k for k,_ in causes.most_common()]
    table(['方法',*keys],([NAME[a],*[count(a,k) for k in keys]] for a in FULL))
    def diag(a):return (d if a in ARMS else s['u1'])['panels']['all'][a]
    table('方法 尝试编辑 接受 回滚 挽救 丢失 无环位点 D0新增 D2新增 同核D0新增',
          ([NAME[a],*[diag(a)[k] for k in ('tried','accepted','rollback','rescued','lost','no_ring_sites','D0_new','D2_new','D0_same_core_new')]] for a in UARMS+ARMS))
    p('新增指修饰后额外出现软碰撞对的通过槽数。D0 仅用于诊断。同核 D0 在 D2 最终选择的裸核上复算，可排除两套门控选取不同编辑结果的影响。')
    q=d['proposals']['all']
    p(f'C 臂首提可行 {q["first"]}/1000，最终可行 {q["valid"]}/1000。忽略袋内次序后共有 {q["unique"]} 个不同片段袋，最高频袋出现 {q["top_frequency"]} 次，同一口袋平均有 {q["pocket_unique_mean"]:.2f} 个不同袋。')
    p('## PoseBusters 0.6.5 与立体化学')
    p('下表按分子计数。键长和键角容差 25%，PoseBusters 内部碰撞容差 30%。蛋白硬碰阈值为 1.50 Å，配体内部硬碰阈值为 1.60 Å。联合通过要求几何无异常、RDKit 价态与清洁检查通过、从 3D 重指派后立体标记一致。未指定中心单列，不额外改变联合通过定义。本项为基础几何子集。')
    records=(R/'logs/score.log').read_text().splitlines()
    nt=next(i for i,x in enumerate(records) if '"AUDIT_DONE"' in x)
    warnings=sum('UFFTYPER: Unrecognized atom type: S_5+4' in x for x in records[:nt])
    if warnings:
        p(f'几何检查期间 RDKit 对硫原子类型 S_5+4 给出 {warnings} 条 UFFTYPER 提示。该数值按日志行计。所有通过槽均取得键长、键角和内部碰撞布尔判定，未因提示剔除样本或松弛坐标。')
    def pb(a):
        z=diag(a);m=z['geometry']
        return [NAME[a],z['passed'],*[m[k] for k in ('bad_bonds','bad_angles','pb_clashes','hard_protein','hard_intra','valence_ok','sanitize_ok','stereo_ok','undefined_centers','undefined_centers_events','geometry_joint_pass')],f"{mean(a,'PB_joint'):.2%}"]
    table('方法 通过槽 键长异常 键角异常 PB内碰 蛋白硬碰 内部硬碰 价态合格 清洁合格 立体一致 含未定中心 未定中心数 联合合格 联合率',map(pb,UARMS+ARMS))
    p('## 评分与预锁定案例')
    p(f'Vina 1.2.5 和 Meeko 0.7.1，24 个单核进程，种子 642014，间距 0.375 Å，局部优化上限 200 步，Dock exhaustiveness 8。按口袋哈希与规范 MolBlock 去重，{sc["passes"]:,} 个 D2 通过槽对应 {sc["unique"]:,} 个唯一任务，实际新评分 {sc["unique_by_source"].get("new",0):,} 个，沿用精确历史结果 {sc["unique_by_source"].get("v7-final",0)} 个。Vina 属计算代理指标，不能据此推断实验亲和力。')
    if any('Search space volume is greater' in v for v in records):
        p('部分受体盒触发 Vina 搜索体积提示。所有盒子仍按封存的中心与尺寸计算，未按得分调整搜索参数。')
    for x in read('CASE_INDEX.json')['cases']:
        p(f'- [{x["group"]} · 口袋 {x["id"]} · 槽 {x["slot"]}]({x["file"]})，种子 {x["seed"]}，SDF 最大回读误差 {x["max_abs_A"]:.3g} Å。')
    p('每组按槽序取第一个四臂都通过的槽，未使用 Vina。每个 SDF 含四臂的裸核和最终分子。详见 [结构锁](GENERATION_LOCK.json)、[评分账本](SCORING.json)、[逐槽表](SLOTS.csv)、[逐槽配对差](SLOT_DELTAS.csv) 和 [独立验收](FINAL_CHECKS.json)。')
    write('REPORT_M25_OFFICIAL100_ZH.md','\n'.join(text))
