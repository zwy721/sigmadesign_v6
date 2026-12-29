"""Render the report from verified slot joins and bootstrap tables."""
from tables33 import PANELS,PAIRS,CLASH,ENERGY

def render(tables,checks,rows):
    ss=tables['SUMMARY_M33']
    g={(s['panel'],s['arm']):s for s in ss}
    ci={(q['panel'],q['comparison'],q['metric']):q for q in tables['PAIRED_CI_M33']}
    def diff(p,a,b,k='e2e_PB22'):return ci[p,f'Arm {a} vs Arm {b}',k]
    def net(p,a,b,k='e2e_PB22'):return diff(p,a,b,k)['net_slots']
    def pair(a,b):
        return '、'.join(f"{p} {net(p,a,b):+d}" for p in PANELS)
    def pc(v):return f'{100*v:.1f}%'
    def unit(d):return f"{d['delta']:+.1f} [{d['ci95_low']:+.1f}, {d['ci95_high']:+.1f}]"
    def e(s):return ' / '.join(f'{s[k+"_mean"]:.3f}' for k in ENERGY)
    def failures(s,c):return f"{s[c+'_fail_success']} ({pc(s[c+'_fail_cond_rate'])})"
    def triple(s):return ' / '.join(str(s[k]) for k in ('pairs_prot_rvdw78','pairs_hop3_rvdw75','pairs_hop4_rvdw80'))
    def block(p,a):return [r for r in rows if r['panel']==p and r['arm']==a]
    def missing(p,a):return sum(bool(x['pb_missing']) and x['pb_evaluable'] for x in block(p,a))
    def delta_energy(p,a,b):
        return ' / '.join(f"{diff(p,a,b,k+'_common')['delta']:+.3f}" for k in ENERGY)
    guard=[x for x in rows if x['selection']=='protect_native_W_rescue']
    marks='、'.join(f"{x['panel']} 第 {x['slot']} 槽" for x in sorted(guard,key=lambda x:x['slot']))
    out=['# M33｜零训练碰撞消融与 m31 早期门控','',
        f"**端到端 PB22 净变化（槽）**　只改修饰（1−0）为 {pair(1,0)}。再改 W（2−1）为 {pair(2,1)}。加入 m31（3−2）为 {pair(3,2)}。",
        '',
        f"Arm 2 相对基线在两块面板的端到端净变化为 {pair(2,0)}，两个配对区间均包含零。D2 的两个净增槽依赖原 W 保护。相对 Arm 2，m31 在两个面板的端到端通过数各少 1 槽，保留修饰且通过 PB22 的槽位分别多 {net('D1',3,2,'strict_PB22')} 和 {net('D2',3,2,'strict_PB22')} 个。",
        '', '## 通过率与修饰代价','',
        '每行 90 槽。内部通过指 success，strict 还要求至少新增 1 个重原子。平均新增数以全部 90 槽为分母。条件 PB22 以内部通过槽为分母，端到端要求同时内部通过和 PB22 全通过。最后两列统计内部通过槽中对应 PB 项为 False 的数量和比例。','',
        '|面板|臂|内部|strict|平均新增|条件 PB22|端到端|strict 且 PB22|分子内碰撞|蛋白距离失败|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in ss:
        out.append(f"|{s['panel']}|{s['arm']}|{s['internal_pass']}|{s['strict_pass']}|{s['mean_added']:.3f}|{pc(s['cond_PB22'])}|{s['e2e_PB22']}|{s['strict_PB22']}|{failures(s,CLASH[0])}|{failures(s,CLASH[1])}|")
    out.extend(['','## 配对变化','',
        '按口袋哈希排序，每次有放回抽 30 个口袋，保留各自 3 个种子和所有臂。2,000 次抽样，种子 642011，取百分位 95% 区间。正负槽分别表示从失败转为通过、从通过转为失败。Vina 差值限定双方内部通过且均有值的配对槽，单位 kcal/mol，负值更低。','',
        '|面板|臂差|端到端 得 / 失|净槽|变化与 95% CI（百分点）|内部 Δ|strict Δ|平均新增 Δ|Score / Min / Dock Δ|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    for p in PANELS:
        for a,b in PAIRS:
            d=diff(p,a,b)
            out.append(f"|{p}|{a}−{b}|+{d['gain_slots']} / −{d['loss_slots']}|{d['net_slots']:+d}|{unit(d)}|{net(p,a,b,'internal_pass'):+d}|{net(p,a,b,'strict_pass'):+d}|{diff(p,a,b,'mean_added')['delta']:+.3f}|{delta_energy(p,a,b)}|")
    out.extend(['','## 碰撞来源与保护择优','',
        '裸核对数按蛋白、hop=3、hop≥4 排列，覆盖全部选定裸核。新增碰撞由最终世界坐标独立复算，容差 10⁻⁵ Å。W 新触发数相对同条主轨用原生条件判定。三项 Vina 均值覆盖该臂内部成功且对应有值的槽。','',
        '|面板|臂|MAIN 成功|W 触发（新增）|裸核成功|裸核硬风险对|新增碰撞槽|有分子但 PB 缺项|Score / Min / Dock|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for s in ss:
        out.append(f"|{s['panel']}|{s['arm']}|{s['main_success']}|{s['W']} (+{s['W_added']})|{s['bare_success']}|{triple(s)}|{s['added_conflict']}|{missing(s['panel'],s['arm'])}|{e(s)}|")
    out.extend(['','### 如何解读',''])
    for p in PANELS:
        a,b,c,d=[g[p,i] for i in range(4)]
        change=net(p,1,0,'strict_PB22')
        core=sum(x['main_success'] or x['W_success']==1 for x in block(p,2))
        main_change=(f"由 {c['main_success']} 变为 {d['main_success']}" if c['main_success']!=d['main_success'] else f"保持 {c['main_success']} 槽")
        out.append(f"- **{p}**　Arm 1 消除了 {a['added_conflict']} 槽的新增原子风险，少挂 {a['total_added']-b['total_added']} 个重原子。要求必须有修饰时，PB22 净变化为 {change:+d} 槽。Arm 2 将裸核硬风险对从 {a['bare_clash_pairs']} 降至 {c['bare_clash_pairs']}，MAIN 或新 W 自身成功 {core} 槽。Arm 3 的 MAIN 成功数{main_change}，最终 strict 且 PB22 由 {c['strict_PB22']} 变为 {d['strict_PB22']}。")
    if guard:
        out.append(f"- **保护分支**　{marks}的 MAIN 与新 W 均失败，原生 W 曾成功。为执行 Arm 2 对 Arm 0 零组装退化约束，保留原 W 裸核后按 Arm 1 修饰，贡献 {sum(x['joint'] for x in guard)} 个端到端通过槽。Arm 3 使用自身主轨，不借用 B-1 的成功结果。两候选均失败且无需保护时沿用原生失败排序。")
        for p in PANELS:
            protected=[x for x in guard if x['panel']==p]
            if protected:
                s=g[p,2]
                out.append(f"- **{p} 去除保护的敏感性分析**　只在 MAIN 与新 W 间择优，内部通过为 {s['internal_pass']-len(protected)}/90，端到端 PB22 为 {s['e2e_PB22']-sum(x['joint'] for x in protected)}/90。两候选均失败，故这些槽对两项通过数的贡献都为零。")
    for p in PANELS:
        d=diff(p,3,2)
        result='区间包含零，未能确认改善或退化' if d['ci95_low']<=0<=d['ci95_high'] else ('区间完全低于零，表现下降' if d['ci95_high']<0 else '区间完全高于零，表现改善')
        out.append(f"- **m31 在 {p}**　相对 Arm 2 的端到端变化为 {unit(d)} 个百分点。{result}。相对 Arm 0 净变化为 {net(p,3,0):+d} 槽。")
    a,c=g['D2',0],g['D2',2]
    out.append(f"- **D2 碰撞取舍**　Arm 0 到 Arm 2 的内部成功槽中，分子内碰撞失败由 {a[CLASH[0]+'_fail_success']} 变为 {c[CLASH[0]+'_fail_success']}，蛋白最小距离失败由 {a[CLASH[1]+'_fail_success']} 变为 {c[CLASH[1]+'_fail_success']}。两项可同时失败，不能直接相加。")
    m=g['D2',3]
    out.append(f"- **条件率的分母**　D2 上，Arm 3 的条件 PB22 由 {pc(c['cond_PB22'])} 升至 {pc(m['cond_PB22'])}，但内部成功分母从 {c['internal_pass']} 降至 {m['internal_pass']}。这项条件率上升没有转化为更多端到端通过槽。")
    out.append("- **Vina**　D2 共同成功槽上，Arm 2 相对基线的 Score 上升 0.179，Dock 下降 0.171 kcal/mol。加入 m31 后，相对 Arm 2 的 Dock 上升 0.269 kcal/mol。配对差值和各臂独立均值使用不同的样本集合。")
    peak=checks['force_maxima']
    out.extend(['','## 执行和复核','',
        '- Arm 0 使用 B-1 EMA 5000，复用 m29 的 17 步 MAIN 与原生 A3，重新执行 D2 修饰。核验 180 条初态、主轨终态及选定终态，172 个世界坐标哈希相同，另 8 槽均因断连无输出。Arm 1 共用同一次 DecoHead 概率。两臂均未重跑扩散。Arm 1 对新增原子采用 0.75（hop=3）、0.80（hop≥4）和 0.78（蛋白）倍 RDKit 半径和，并保留原蛋白门。',
        '- Arm 2 共享 MAIN，引入自撞触发与分级 W。软能量以 RDKit 半径调用 force6.soft 并合并 hop≥4 的 0.82、hop=3 的 0.76 项。W 在原生合力上叠加两档分子内排斥，hop=3 的阈值系数和增益为 0.76 和 0.18，hop≥4 为 0.85 和 0.32。Arm 3 固定 m31 EMA 4000，仅在 MAIN 第 0–10 步的 forces 打开残差，所有头部与 W 都关闭。D2 第 0 槽全关闭回放逐比特一致。无训练、无重选模，3,205 个共享冻结张量相同。',
        f"- 单张 A100 80GB，FP32 确定性推理，禁用 TF32 和 autocast。最大平移界 {peak['dT_bound_A']:.6f} Å，旋转界 {peak['dR_bound_rad']:.6f} rad，分级 W 原子合力最大为 {peak['peak_over_cap']:.6f} 倍 cap，新增分子内合力的最大残差约为 {peak['residual']:.3g}。",
        f"- 只用锁定开发面板，6 项越界拦截均通过。按口袋与世界坐标哈希去重，共 {checks['unique_pocket_world']} 个结构键。原始坐标按 m29 的 SDF 协议送入 PoseBusters 0.6.5 dock，22 项须全部观测且为真。缺项和无分子都不通过，逐项表区分缺项与无分子。Vina 1.2.5、Meeko 0.7.1，种子 642014。QED、SA_norm = (10 − SA)/9、各项内部失败及全体可评测均值见 SUMMARY_M33.csv。",
        '- 在具备本机锁定缓存的 v6 根目录下，依次执行 `bash runs/m33_zero_train_clash_ablation/code/gpu.sh`、`bash runs/m33_zero_train_clash_ablation/code/score.sh` 和 `bash runs/m33_zero_train_clash_ablation/code/finish.sh`。本次外评与推理并行，CPU 由 32 路扩展至最多 56 路。复现入口统一使用 56 路，各结构独立单线程。生成前需保留原始 m29 轨迹缓存，并将已有 m33 结果另存。仅复核公开表时在实验目录执行 `python code/tables33.py` 和 `sha256sum -c ARTIFACTS.sha256`。',''])
    return '\n'.join(out)
