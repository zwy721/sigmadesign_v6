"""Rebuild the tables from the sealed per-slot and paired summary artifacts."""
from common6 import *
import numpy as np
from stat6 import MODELS,read_jobs
REPORT='REPORT_V6_6A_PROT_REPULSION_ZH.md'
def f(v,prec=3):
    return 'NA' if v is None else f'{v:.{prec}f}'
def pct(v):
    return 'NA' if v is None else f'{100*v:.1f}%'
def effect(r,m=False,scale=1):
    keys=('matched_difference','matched_low','matched_high') if m else ('difference','diff_low','diff_high')
    if any(r[k] is None for k in keys):return 'NA'
    a,l,h=[r[k]*scale for k in keys]
    n=1 if scale==100 else 3
    return f'{a:+.{n}f} [{l:+.{n}f}, {h:+.{n}f}]'
def table(title,header,rows):
    data=list(rows);col=header.split('|')
    assert all(len(q)==len(col) for q in data),title
    return '\n'.join([title+'\n' if title else '',f'|{header}|','|'+'|'.join(['---']*len(col))+'|']+['|'+'|'.join(map(str,v))+'|' for v in data])
def report():
    d=read('SCORING.json');sel=d['selection'];w=sel['winner'];g=d['group']
    by,native,db=read_jobs()
    s=read('STAGE0_DIAGNOSIS.json');u=read('UNIT_TESTS.json');m=d['metrics'];cfg=read('CONFIG.json')
    case=read('CASE_INDEX.json')['cases']
    short=dict(zip(ARMS,['Base','A1','A2','A3','A4']));short.update({k:k for k in DECO})
    est=lambda a,k:m[a][k]['estimate']
    show=lambda a,k:f(est(a,k))
    full=lambda a,t:show(a,'full_'+t+'_mean')
    count=lambda a,k:g[a]['counts'][k]
    ef=lambda a,k,paired=False,scale=1:effect(m[a][k],paired,scale)
    winner=short[w]
    def form(a,k):
        return f"{count(a,k)}/90"
    def actual(a):
        return sum(q['output']['deco']['attached'] for q in by[a] if q['output']['success'])
    test=m[w]['full_Score_mean']
    held=test['diff_high']<0 if test['diff_high'] is not None else False
    decision=read('INTERPRETATION.json')
    L=['# SigmaDesign v6-6a　蛋白与配体软排斥开发集消融',
        decision['lead'],
        '本次限于重复使用的 30 个开发口袋，固定 R1_CD_Reg 的 Real 组提议袋、T=0.85、top-p=0.90 和种子 14317、28109、46703，各组都是同一批 90 槽。训练 0 步，未访问 Official 100 文件或口袋。Vina 值是打分诊断，单位为 kcal/mol，越低越好。软重叠能的单位是 Å²。']
    put=L.append
    put('## 1　基线诊断与物理门控')
    put('历史 90 槽中有 76 个完整分子通过门控。下表每列按这 76 个槽配对，ρ 为 Spearman 相关，r 为 Pearson 相关，差距指 Score 减 Min。相关性用于描述现象。')
    rows=[]
    for kind,name in [('bare','裸核'),('full','完整')]:
        for k,title in [('min_protein_A','最近距离 Å'),('pairs75','对数 0.75'),('E75','E₀.₇₅'),('pairs85','对数 0.85'),('E85','E₀.₈₅'),('pairs90','对数 0.90'),('E90','E₀.₉₀')]:
            item=s['summary'][kind][k]
            rows.append([name,title,item['n_positive'],f(item['mean']),' / '.join(f(item['q'][i]) for i in [1,3,5])]+[f((item[t] or {}).get(method)) for t in ['Score','gap'] for method in ['Spearman','Pearson']])
    put(table('','结构|量|非零数|均值|P05 / 中位 / P95|Score ρ|Score r|差距 ρ|差距 r',rows))
    put('蛋白坐标逐原子核对了元素与特征首列。原有 s.p 是实体 4 且 mask 有效的子集，s.pk.xyz 中的实体 5 对应真实的 Cα 碳原子。新力、软重叠和修饰检查使用完整的蛋白重原子列表，旧组装硬门控保留 s.p。裸核原子与 RDKit 及布局顺序一致，修饰后再核对前缀。没有氢原子错位。')
    put('单对重叠量取 max(0, c × 半径和 − 距离)，平方后求和得到 E。配置表给出全部 Bondi 半径。仅在配体真实重原子上按蛋白指向配体的单位向量施力。距离小于 0.05 Å 时使用片段中心方向，仍退化时选局部 x 轴。单对力按 cap 截断，单原子合力按 2 × cap 限幅。与原有配体 W1 相加后沿用刚体力学、全分子缩放与步幅检查。')
    zmax=max(x for y in u['zero'] for x in y['diff'].values())
    put(f"前 6 槽 αₚ=0 的主轨、选中裸核及世界坐标最大误差均为 {zmax} Å。触发与择优仅使用原始几何和门控字段，已做函数调用及受限字段测试。以下两例先按最近和次近接触的间隔锁定，再比较同一 k=8 的原 W1 与叠加 M 力的一步结果。")
    put(table('','原槽|一步前 Å|对照步后 Å|加力后 Å|虚拟原子受力|平移上界 Å|旋转上界 rad|等变最大误差',[
        [q['slot'],f(q['nearest_before'],5),f(q['control']['minimum'],5),f(q['protein']['minimum'],5),q['protein']['prot_dummy_force'],
         f(q['protein']['dT_bound_A'],6),f(q['protein']['dR_bound_rad'],6),f"{max(q['se3_errors']):.2e}"] for q in u['sign']]))
    put('## 2　固定修饰门槛的五组配对结果')
    put(f"Hybrid 用 C1b 选边、C0 选方向。17 步主轨和 9 步 W1 均保留冻结时间表。L={cfg['alpha']['L']:.8f}，M={cfg['alpha']['M']:.8f}，cap={cfg['cap']:.8f}。A4 按明确确认的 k=5…16 施力，k=5 的 t=0.35215974。所有组的配体内部排斥阶段不变。")
    put(table('','组|方案|蛋白主轨|蛋白精修|通过|Pass@3|严格通过|相对 Base 新增 / 丢失',[
        [short[a],a,ma,wa,form(a,'success'),f"{g[a]['pass3']}/30",form(a,'strict'),f"{g[a]['new_pass']} / {g[a]['lost_pass']}"]
        for a,ma,wa in zip(ARMS,['无']*4+['0.85 L'],['无','0.85 L','0.85 M','0.90 M','0.85 M'])]))
    put('通过要求跨片段单键长 1.10–2.00 Å、目标绝对误差 ≤0.35 Å、可判方向端点的余弦 ≥0.35、刚体及区域合格、单连通且化学合法。组装排除跨片段硬重叠 <1.10 Å、跨片段非键 <1.60 Å 和蛋白 <1.50 Å，最终检查所有重原子及除直接成键以外的全部原子对。新增键角 ≥85°。严格通过另要求至少一次新增修饰。每个口袋三次中至少一次通过即计入 Pass@3。')
    put(table('','组|连通|physical|裸核通过|触发 / 90|采用 / 触发|已过主轨改选|键长 MAE Å|方向余弦|秒 / 槽|相对耗时',[
        [short[a],count(a,'connected'),count(a,'physical'),count(a,'bare_success'),f"{count(a,'trigger')}/90",f"{count(a,'adopt')}/{count(a,'trigger')}",
         g[a]['successful_raw_refined'],show(a,'length_MAE'),show(a,'direction_cos'),show(a,'time_s'),f(g[a]['time_ratio']['point'],2)+'×'] for a in ARMS]))
    put('physical 检查连通、化学合法、绝对键长、碰撞及区域。键长 MAE 按终态实际连接边汇总，方向余弦按秩至少为 2 的可判端点汇总，包含未通过的终态。单槽耗时为实际主轨、精修、修饰与终态检查耗时之和。共享主轨及 Base 原精修计入历史实测耗时，A4 主轨和新精修计入本次实测。耗时比受两次运行环境影响，未含 Vina、提议及磁盘归档。')
    put('Base 原样使用旧触发和原 rescore.choose。A1 至 A4 仅对已连通主轨触发，条件为原来未通过或对应截断下 E>0。主轨已通过时只采纳完整、同样通过且 E 严格下降的精修。新分支使用冻结的固定连接 W1 入口，已验证其时刻表、噪声、来源和力增益与旧稀疏精修一致。')
    ndiv=sum(g[a]['both_failed_disagreements'] for a in ARMS[1:])
    put(f'旧代码在两条轨迹都失败时仅比较内部最小非键距离。新分支按任务给出的详细优先级，依次比较无蛋白硬碰撞、总碰撞项更少、内部最小非键距离更大。该分支与旧函数有 {ndiv} 槽决策不同，均未计为成功。通过的主轨被精修改成失败共 {sum(g[a]["protected_raw"] for a in ARMS)} 槽。')
    put(table('','组|平移最大 Å|旋转最大 rad|额外缩放步数|蛋白力最大|原子合力限幅次数|新增蛋白 / 内碰撞',[
        [short[a],f(g[a]['force_max']['dT_bound_A'],6),f(g[a]['force_max']['dR_bound_rad'],6),g[a]['force_sum']['scaled'],
         f(g[a]['force_max']['prot_max'],5),g[a]['force_sum']['atom_cap'],f"{g[a]['hard_clashes']['new_protein']} / {g[a]['hard_clashes']['new_intra']}"] for a in ARMS]))
    put('## 3　几何、原位与局部优化打分')
    put('软碰撞采用 0.75 倍 Bondi 半径和判据。下表分别在各自通过的裸核和完整分子上统计。新增软碰撞列计有新增原子进入软碰撞的完整分子，硬门控未放行任何新增硬碰撞。')
    put(table('','组|裸核软碰撞|完整软碰撞|新增软碰撞|裸核 E₀.₈₅|完整 E₀.₈₅|裸核最近距离中位 Å|完整最近距离中位 Å',[
        [short[a]]+[str(g[a]['clashing75_'+k])+' ('+pct(est(a,k+'_clash75'))+')' for k in ('bare','full')]+
        [g[a]['new_soft75'],show(a,'bare_E85'),show(a,'full_E85'),show(a,'bare_min_protein_A'),show(a,'full_min_protein_A')] for a in MODELS]))
    put('使用 Vina 1.2.5、Meeko 0.7.1，种子 642014，每进程 1 核。原蛋白重原子子集包围盒每边跨度加 12 Å，最小 24 Å。Score 直接打分，Min 局部优化 200 步。Top-1 为有分值口袋内最优值的等权均值，HA 为严格优于同口袋同口径原生配体的分子比例。')
    for k,name in [('bare','裸核'),('full','完整分子')]:
        rows=[]
        for a in ARMS:
            cells=[]
            for t in ['Score','Min']:
                prefix=k+'_'+t+'_'
                cells.extend([show(a,prefix+v) for v in ('mean','median','Top1')]+[pct(est(a,prefix+'HA'))])
            rows.append([short[a],m[a][k+'_Score_mean']['n'],m[a][k+'_Score_mean']['pockets']]+cells)
        put(table('### '+name,'组|分子|口袋|Score 均值|中位|Top-1|HA|Min 均值|中位|Top-1|HA',rows))
    put('选择规则在消融前写入 CONFIG。按各自通过集，先要求完整通过数不低于 Base 且完整 Min 均值不高于 Base，再最小化完整 Score 均值。Base 保留为可选项。合格组为 '+ '、'.join(short[a] for a in ARMS if sel['stage1'][a]['eligible'])+'，锁定 **'+winner+'**。')
    put(decision['selection'])
    put('A3 对 71 个槽执行精修并采纳 66 次，其中 47 次是对已通过主轨的改善，13 次是将原本未通过的裸核挽回，另 6 次仍失败。主轨已通过时，力的加入不会覆盖更优的原终态。')
    put('## 4　口袋整组配对差值')
    from chart6 import chart
    chart(d)
    put('![四组相对 Base 的通过率、软碰撞和 Vina 变化](PAIRED_EFFECTS.svg)')
    put('以 Base 为参照，差值取本组减 Base。用 NumPy PCG64 种子 642011 抽取 2,000 组，每组有放回抽 30 个口袋，所有种子和方法一起移动。括号给出百分位 95% 区间，率的差值用百分点。各自通过集使用两组各自的有效分母，共同槽只对同一口袋和种子都有分值的记录求配对差。')
    put(table('','组|完整通过率|Pass@3|严格通过率|完整软碰撞率',[[short[a]]+[ef(a,k,scale=100) for k in ['success','success_Pass3','strict','full_clash75']] for a in ARMS[1:]]))
    put(table('','组|Score 各自通过集|Min 各自通过集|共同槽 n|Score 共同槽|Min 共同槽',[
        [short[a],ef(a,'full_Score_mean'),ef(a,'full_Min_mean'),m[a]['full_Score_mean']['matched_n'],ef(a,'full_Score_mean',True),ef(a,'full_Min_mean',True)] for a in ARMS[1:]]))
    contrast=d['A2_vs_A1'][ARMS[2]]
    put(f"同截断、同触发、同起点的 A2 减 A1，完整 Score 共同槽差为 {effect(contrast['full_Score_mean'],True)}，完整 E₀.₈₅ 差为 {effect(contrast['full_E85'],True)}。Base 与其余分支同时改变了触发、施力和择优，不能把整组改善全部归于力的大小。见 [逐项配对表](PAIRED_CI.csv) 和 [逐步力场记录](FORCE_STEPS.csv.gz)。")
    put('## 5　修饰门槛的正交诊断')
    put(f"锁定 {winner} 的 90 个裸核槽位，复用同一次修饰头输出，D0 逐槽复验世界坐标、门控、立体和动作。D1 仅将新增原子到所有蛋白重原子的距离要求提高至 2.20 Å，D2 要求每一对至少达到 0.75 倍 Bondi 半径和。角度、内部非键、方向和类别回退顺序不变。未额外扩散。")
    put(table('','门槛|完整通过|严格通过|改变动作的槽|新增修饰数|Score|Min|修饰 ΔScore|修饰 ΔMin|相对 D0 的 Score 差',[
        [a,form(a,'success'),form(a,'strict'),g[a]['modified_actions'],actual(a),full(a,'Score'),full(a,'Min'),
        show(a,'delta_deco_Score'),show(a,'delta_deco_Min'),effect(d['relative_to_D0'][a]['full_Score_mean'])] for a in DECO]))
    put('修饰差值取完整分子减对应裸核，未新增修饰的通过分子也在分母内。仅限实际新增修饰的子集另见逐项表的 delta_deco_actual 行。')
    put(decision['decoration'])
    put('## 6　全局对接与物理复查')
    put('Vina Dock 使用未局部优化的原始 PDBQT，exhaustiveness=8，最多 9 个姿态取最优。仅对 Base、锁定裸核方案配 D0 的通过分子和原生配体运行。所有评分按受体和分子输入去重，逐任务还原统计权重。优化结果没有回填原始生成结果。')
    dockrows=[]
    for a in dict.fromkeys(['Base',w]):
        q=m[a]['full_Dock_mean'];dockrows.append([short[a],q['n'],show(a,'full_Dock_mean'),show(a,'full_Dock_median'),show(a,'full_Dock_Top1'),
            pct(est(a,'full_Dock_HA')),ef(a,'full_Dock_mean'),ef(a,'full_Dock_mean',True)])
    put(table('','方案|n|Dock 均值|中位|Top-1|HA|相对 Base|共同槽差',dockrows))
    put('开发集原生配体的 '+ '、'.join(k+' 均值 '+f(q['mean'])+' (n='+str(q['n'])+')' if q else k+' NA' for k,q in d['native'].items())+'。')
    put(table('','组|裸核优化后立体一致|裸核复查通过|完整优化后立体一致|完整复查通过|QED|SA|MW',[
        [short[a]]+[pct(est(a,k+'_'+check)) for k in ['bare','full'] for check in ['unchanged_stereo','optimized_valid']]+[show(a,'full_'+v) for v in ('QED','SA','MW')] for a in MODELS]))
    put('局部优化后检查完整原子几何、碰撞与立体一致性。将每个片段重新拟合到本身，按原端口复查跨片段长度、方向、区域及刚体误差 <0.002 Å。优化允许改变构象，原始刚体约束可能失效。表中复查通过要求几何和立体同时通过，药化均值按原始通过集统计。')
    put('原位或局部优化缺失记录 '+str(len(d['missing']))+' 条，全局对接缺失 '+str(len(d['docking_NA']))+' 条。缺失按 NA 处理，未用其他分值代替。')
    import math
    boxes=[]
    for i in range(30):
        root=BIG/'score1'/f'protein_{i:02}'
        target=read(root/'score_plan.json')
        result=read(root/'result.json')
        info={k:target[k] for k in ('protein','center','size')}
        info.update(status=result['status'],volume=math.prod(target['size']),versions={k:result[k] for k in ('vina','meeko','rdkit')},
            prepared_sha=sha(root/'receptor.pdbqt') if (root/'receptor.pdbqt').exists() else None,
            warning='Search space volume is greater than 27000' in (root/'worker.log').read_text())
        boxes.append(info)
    write('BOX_AUDIT.json',boxes)
    put(f"固定盒子的体积范围为 {min(v['volume'] for v in boxes):,.0f}–{max(v['volume'] for v in boxes):,.0f} Å³。Vina 对 {sum(v['warning'] for v in boxes)}/30 个盒子给出了超过 27,000 Å³ 的搜索空间提示。保留固定盒子和搜索预算，Dock 结论仅适用于这组条件。详见 [盒子记录](BOX_AUDIT.json)。")
    put(decision['docking'])
    put('## 7　失败归因与配对案例')
    put(table('','组|失败槽|修饰或终检失败|失败标签及次数（可重叠）',[
        [short[a],90-count(a,'success'),g[a]['loss_at_deco'],'，'.join(k+' '+str(v) for k,v in sorted(g[a]['failures'].items())) or '无'] for a in ARMS]))
    put('在同一口袋、同一种子、两边都有评分的通过结果中，按完整分子原位改善幅度降序，每个口袋只取一个，平局取较小槽号。案例仅展示局部现象。目录内同时提供前后裸核和完整分子的世界坐标 SDF，按原子索引核对元素、键、电荷、立体与坐标。')
    def case_row(x):
        v=[x['observations'][tag]['full'] for tag in ['Base',w]]
        pp=lambda key:' → '.join(str(t[key]) if key.startswith('pairs') else f(t[key]) for t in v)
        return [f"[{x['slot']}]({x['folder']}/)",x['pocket'][:12],x['seed'],pp('min_protein_A'),pp('pairs75'),pp('pairs85'),pp('Score'),f(x['difference'])]
    if case:
        put(table('','槽|口袋 SHA 前缀|种子|最近距离 Å|对数 0.75|对数 0.85|Score|ΔScore',map(case_row,case)))
        put(f"共导出 {len(case)} 组，最大逐原子 SDF 回读误差为 {max(q['sdf']['max_error_A'] for j in case for v in j['observations'].values() for q in v.values()):.7f} Å。")
    else:put('没有满足条件的配对改善案例。')
    put('## 8　结论边界与复现')
    put(decision['next'])
    put('这 30 个口袋曾用于 v6-4a 和 v6-4b R1 诊断，本轮使用同一组口袋挑选消融方案。区间没有校正选优偏差，不能视为独立外推证据。所有组使用固定的 90 个可行提议袋，未重新生成提议。')
    put('原定 GPU 3 在启动复核时由 1 MiB 升到 4,981 MiB。该预检在 CUDA 初始化前退出，记录位于 [incident_gpu3_busy](incident_gpu3_busy/)。实际运行只使用另行核验并获准的物理 GPU 7，同为 A100-SXM4-80GB。运行时已核对 UUID 和总线，只有 cuda:0 可见。FP32 确定性推理，关闭 AMP、TF32 和 cuDNN benchmark。坐标系往返及统计归约沿用高精度。')
    hist=sel['scoreable_differences_vs_archive']
    put('相对封存开发集的 Base 评分复核结果为 '+ '，'.join(k+' 共同样本 '+str(info['n'])+' 条，最大绝对差 '+f(info['max_abs'],6) for k,info in hist.items())+'。')
    put('首轮报告渲染时，修饰统计函数声明了一个多余的参数，导致表格生成中止。已在 [incident_report_signature](incident_report_signature/) 归档现场并修复函数签名，复核了修复前后的输入、任务、分选、评分、置信区间和案例索引摘要。无需重跑推理或打分。')
    put('复现需恢复锁定的本机环境、开发集外部轨迹、蛋白输入和权重，在尚无本轮输出的隔离工作副本从仓库根执行下列命令。运行目录的 STOP.json 会阻止后续执行。设备复核使用本次实际卡号，已归档结果请勿覆盖。')
    put('~~~bash\nbash runs/v6_6a_prot_soft_repulsion/code/run.sh\nbash runs/v6_6a_prot_soft_repulsion/code/cpu.sh\nbash runs/v6_6a_prot_soft_repulsion/code/report.sh\n~~~')
    put('主要证据包括 [配置](CONFIG.json)、[输入锁](INPUT_LOCK.json)、[软接触诊断](STAGE0_DIAGNOSIS.json)、[硬门控](UNIT_TESTS.json)、[分选依据](STAGE1_SELECTION.json)、[任务记录](TASKS.jsonl)、[统计](SCORING.json)、[逐分子评分与复查](SCORE_DETAILS.jsonl.gz) 和 [案例](CASE_INDEX.json)。分选后的结果解读与建议保存在 [INTERPRETATION.json](INTERPRETATION.json)，不参与任何采样或评分。')
    write(REPORT,'\n\n'.join(x.strip() for x in L)+'\n')
if __name__=='__main__':stop('3报告',report)
