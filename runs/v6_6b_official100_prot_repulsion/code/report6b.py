"""Generate the Chinese report and paired figure from the sealed summary and confidence intervals."""
from common6b import *
from plot6b import chart
from statistics import mean
PANELS={'all':'全体','missing23':'原缺库','strict':'训练双未见'}
LABELS={'Base':'Base',D0:'D0',D2:'D2'}
MODES=('score','min','dock')
PAIRS=[D0+' - Base',D2+' - Base',D2+' - '+D0]
def num(v,n=3):
    return f'{v:.{n}f}' if v is not None else 'NA'
def rate(v):return num(v*100,1)+'%' if v is not None else 'NA'
def frac(a,n):return f'{a}/{n} ({rate(a/n)})'
def render():
    cfg=read('CONFIG.json')
    f=read('FORCE_CHECK.json');reg=read('SCORE_REGRESSION.json')
    u=read('UNIT_TESTS.json');pre=read('STAGE0_BASE_DIAGNOSIS.json')
    sums=read('SCORING.json');panels=sums['groups']
    plan=read('SCORE_PLAN.json');done=read('SCORE_DONE.json')
    index=read('CASE_INDEX.json');dev=read('DEVICE.json')
    assert sums['ci_sha256']==sha(R/'PAIRED_CI.csv')
    with (R/'PAIRED_CI.csv').open() as ff:
        rows=list(csv.DictReader(ff))
    ci={(x['panel'],x['contrast'],x['scope'],x['metric'],x['estimate']):x for x in rows}
    assert len(ci)==len(rows)
    def effect(key,p='all',a=PAIRS[0],scope='own',scale=1,n=3,stat='mean'):
        r=ci[p,a,scope,key,stat]
        if not r['delta']:return 'NA'
        return ('{:+.'+str(n)+'f} [{:+.'+str(n)+'f}, {:+.'+str(n)+'f}]').format(*(float(r[k])*scale for k in ('delta','low','high')))
    chart(panels,ci)
    data=panels['all']['arms'];base,main,sec=(data[a] for a in ARMS)
    def v(s,k,field='mean'):return s['metrics'][k][field]
    def calc(a,k,field='mean'):return v(data[a],k,field)
    def each():
        for p,lab in PANELS.items():
            for a,s in panels[p]['arms'].items():
                yield p,a,s,lab+' · '+LABELS[a]
    def short(a):return a.replace('A3_','').replace(' - ',' − ')
    out=[];put=out.append
    def table(header,rows):
        put('| '+' | '.join(header)+' |')
        put('|:---|'+'---:|'*(len(header)-1))
        for r in rows:
            assert len(r)==len(header)
            put('| '+' | '.join(map(str,r))+' |')
        put('')
    def h(title):put('\n## '+title+'\n')
    put('# SigmaDesign v6-6b　官方 CrossDocked 100 蛋白软排斥配对验证\n')
    put(read('INTERPRETATION.json')['lead']+'\n')
    put('主方案为 **A3_D0**，表中简称 D0。A3_D2 简称 D2，仅诊断修饰门槛。Base 为 v6-5 封存的 R1_CD_Reg。三组各按 100 个官方 ID × 10 个种子记账，未重新提议、训练、调参或按口袋跨组挑选。评分越低越好，均为计算诊断。')
    put('\n![A3_D0 对 Base 的分层配对变化及逐口袋结果](PAIRED_EFFECTS.svg)\n')
    h('1　固定任务与通过率')
    put('前 3 个种子计算 Pass@3，全部 10 个种子计算 Pass@10。严格通过额外要求至少新增一个修饰。每槽至多记一次通过，包括无修饰的合法通过分子。\n')
    def gates():
        for p,a,z,name in each():
            c=z['counts'];n=z['slots'];g=z['pockets']
            yield [name,c['connected'],c['physical'],frac(c['success'],n),frac(c['pass3'],g),frac(c['pass10'],g),frac(c['strict'],n),frac(c['strict_pass10'],g)]
    table(['面板与组','连通','physical','完整通过','Pass@3','Pass@10','严格通过','严格 Pass@10'],gates())
    put('三层分母分别为 1,000、230、370 个槽位。缺库 23 个 ID 和训练双未见 37 个 ID 重叠 18 个。后者承袭 v6-5 的暴露审计，要求提议器训练并集、C0、C1b 与 Arm A 的已核验训练名单均未命中规范父体、InChIKey-14 或去手性 Murcko。SigmaDock 的历史训练、C0 完整选模名单及模板来源仍有未知项。官方面板已有历史评测，本次只检验从开发集锁定的 A3。\n')
    put('同一槽位的成功转移可区分主轨保护和旧精修救援。v6-5 成功集与本轮成功集并不完全相同。\n')
    def trans():
        for p,lab in PANELS.items():
            tr=panels[p]['transitions'][PAIRS[0]]['success']
            pr=panels[p]['arms'][D0]['protection']
            yield [lab,pr['main_success'],pr['protected_loss'],tr.get('11',0),tr.get('01',0),tr.get('10',0),tr.get('00',0)]
    table(['面板','原主轨通过','原主轨丢失','两个方案都通过','仅 D0 通过','仅 Base 通过','均失败'],trans())
    put('A3 的零退化保证只覆盖原本成功的 17 步主轨。全体中，旧 W1 和新精修分别从原失败轨救回 '+str(base['protection']['rescue_success'])+' 和 '+str(main['protection']['rescue_success'])+' 槽。旧版救回而 D0 未救回的情况保留为失败。')
    h('2　蛋白软碰撞与几何检查')
    put('逐一检查所有配体重原子与全部蛋白重原子，含实体 5 的物理 Cα。软碰撞率按至少一对距离低于 0.75 倍 Bondi 半径和的分子计。E₈₅ 与 E₉₀ 为相应截断下正重叠深度的平方和（Å²），表中给分子均值。最近距离取中位数。新增对数仅数修饰新原子与蛋白的软碰撞，裸核原有碰撞保留。\n')
    def geometry():
        for p,a,z,name in each():
            n=z['counts']['success'];q=z['soft']
            def pair(k,agg='mean'):return ' / '.join(num(v(z,kind+'.'+k,agg)) for kind in ('bare','full'))
            yield [name,frac(int(q['bare.clash75']),n),frac(int(q['full.clash75']),n),
                   int(q['new_soft_pairs75']),int(q['new_soft_molecules75']),pair('E85'),pair('E90'),pair('min_protein_A','median')]
    table(['面板与组','裸核软碰撞','完整软碰撞','新增对数','涉及分子','E₈₅ 裸/全','E₉₀ 裸/全','最近 Å 裸/全'],geometry())
    diff=panels['all']['transitions'][PAIRS[2]]['actions_changed']
    put(f'两种修饰规则使用同一次概率输出，D2 没有额外扩散。含失败组装在内共 {len(f["action_change_slots"])} 个槽位的修饰动作改变，共同通过集中改变 {diff} 个。D2 消除了新增原子的软碰撞，但裸核残留仍影响 {int(sec["soft"]["bare.clash75"])} 个通过分子。三组通过分子中新增蛋白与分子内硬碰撞均为 0 / 0。\n')
    put('几何检查沿用冻结口径。physical 要求裸核合法且连通、无碰撞和逃逸，跨片段键长 1.10–2.00 Å。裸核成功还要求刚体一致、目标键长偏差 ≤0.35 Å、秩至少为 2 的方向余弦 ≥0.35。修饰器清除输入手性并保护已占用连接端口。D0 要求新增原子至蛋白 ≥1.50 Å，D2 按元素要求 ≥0.75 倍 Bondi 半径和。两组都保留 ≥85° 新增键角和 ≥1.60 Å 分子内非键距离检查。全分子再核对连通、合法性与绝对碰撞，由三维坐标归一化立体信息。0.75 只代表本轮距离判据，未运行完整 PoseBusters 套件。')
    h('3　Vina 同受体配对评分')
    put(f'v6-5 的 99 个有效受体和原生配体分数原样复用。ID 24 因 Meeko 受体准备失败沿用 NA，保留其生成、几何与药化结果。10 个不同 ID 的 Base 裸核与完整分子共 20 项对照，Score 与 Min 的最大绝对差为 {reg["max_abs"]:.6f}。先按受体、未舍入世界坐标、元素、电荷、同位素、键与立体结构去重，复用相同 Base 后新增 {plan["new_local"]:,} 次原位及局部计算、{plan["unique_global"]} 次全局重对接，再按原槽位还原。\n')
    put('Vina 1.2.5、Meeko 0.7.1、单任务单线程、种子 642014。盒体取蛋白重原子包围盒中点，各轴跨度加 12 Å 且至少 24 Å，间距 0.375 Å。日志中的大盒体提示保留，未改盒。Score 为原位直接打分，Min 从同一姿态局部优化至多 200 步，Dock 从原始 PDBQT 在盒内全局对接，exhaustiveness 为 8。三者均以 kcal/mol 表示。HA 为严格优于同受体原生配体的比例，原生差为生成减原生。宏均值及宏中位基于各 ID 内均值，Top-1 取各 ID 最低分后等权汇总。\n')
    def dual(m,first='mean',second='median'):return num(m[first])+' / '+num(m[second])
    for p,lab in PANELS.items():
        put('### '+lab+' · '+str(len(panels[p]['ids']))+' 个 ID\n')
        rows=[]
        for k in MODES:
            native=panels[p]['native'][k]
            rows.append([k.title(),'原生',str(native['n'])+' / '+str(native['pockets']),dual(native),dual(native,'macro_mean','macro_median'),'—','—','—'])
            for a,z in panels[p]['arms'].items():
                v0=z['metrics'];m=v0[k];t=v0[k+'.top1'];ha=v0[k+'.HA']
                rows.append([k.title(),LABELS[a],str(m['n'])+' / '+str(m['pockets']),dual(m),dual(m,'macro_mean','macro_median'),dual(t),
                        rate(ha['mean'])+' / '+rate(ha['macro_mean']),num(v0[k+'.vs_native']['mean'])])
        table(['口径','组','有效分子 / ID','均值 / 中位','宏均值 / 中位','Top-1 均值 / 中位','HA 分子 / 宏','原生差'],rows)
    put('### 修饰前后与局部优化复查\n')
    put('修饰增量为完整分子减同槽裸核，负值表示打分降低。全量含未修饰的零差值。优化后重建虚拟方向，独立复查全分子几何、碰撞和立体一致性。复查仅作诊断，不回填原始成功，也不剔除已获分数。\n')
    def mod():
        for p,a,z,name in each():
            m=z['metrics']
            def gain(k):return num(m[k+'.delta']['mean'])+' / '+num(m[k+'.delta_added']['mean'])
            yield [name,num(v(z,'score.bare')),num(v(z,'min.bare')),m['score.delta_added']['n'],gain('score'),gain('min'),
                  rate(v(z,'full.optimized_check')),rate(v(z,'full.unchanged_stereo')),rate(v(z,'bare.optimized_valid'))+' / '+rate(v(z,'full.optimized_valid'))]
    table(['面板与组','裸核 Score','裸核 Min','打分严格 n','ΔScore 全/严格','ΔMin 全/严格','全分子 Min 几何通过','立体一致','联合通过 裸/全'],mod())
    put(read('INTERPRETATION.json')['scoring'])
    h('4　配对差与不确定性')
    put('固定种子 642011，在各面板内按 ID 整组有放回重抽 2,000 次。同一 ID 的十个种子和三组一起移动。以下为差值与百分位 95% 区间。通过率按固定分母。软碰撞与其他质量指标在各自通过集中比较，并复核两组都通过且该项打分有效的共同槽。median 表示两组中位数相减，median_of_differences 为共同槽差值的中位数。未校正多重比较，子集和 D2 作为诊断，不据此换主方案。\n')
    def comparisons():
        for p,lab in PANELS.items():
            for a in PAIRS:
                yield [lab,short(a)]+[effect(k,p,a,'own',100,2) for k in ('success','strict','full.clash75')]
    table(['面板','差值方向','完整通过（百分点）','严格通过（百分点）','完整软碰撞（百分点）'],comparisons())
    for p,lab in PANELS.items():
        rows=[]
        for a in PAIRS:
            for group,tag in [('own','各自'),('matched','共同')]:
                d=ci[p,a,group,'score','mean']
                rows.append([short(a),tag,d['n_left']+' / '+d['n_right']]+[effect(k,p,a,group) for k in MODES])
        table([lab+' 的分组差','分母','对照 / 待测 n','ΔScore','ΔMin','ΔDock'],rows)
    put('详见 [PAIRED_CI.csv](PAIRED_CI.csv)。每行提供两侧分子数或槽位数、ID 数、点估计和有效重抽次数。matched 对 Top-1 先取共同有效种子，再按 ID 选最低分。多样性在各自和共同槽分别重算，重复抽到的 ID 保留整组分子。通过率及 Pass@k 始终保留失败槽。')
    h('5　药化、新颖度与多样性')
    def chem():
        for p,a,z,name in each():
            def prop(k):return v(z,'full.'+k)
            div=z['diversity']
            yield [name,num(prop('QED')),num(prop('SA')),num(prop('SA_norm')),num(prop('MW'),1),num(prop('LogP'),2),rate(prop('Lipinski')),
                   rate(prop('molecule_novel')),rate(prop('scaffold_novel')),num(div['overall'])+' / '+num(div['within_macro'])]
    table(['面板与组','QED','SA','SA_norm','MW','LogP','Lipinski','新分子','新骨架','总体 / 口袋内多样性'],chem())
    put('只统计完整门控通过的分子。SA_norm = (10 − SA) / 9。Lipinski 要求 MW ≤500、LogP ≤5、HBD ≤5、HBA ≤10 同时成立。新分子按 InChIKey-14，新骨架按去手性 Murcko，与冻结 CD＋GEOM 训练并集比较，空骨架保留。多样性取 1 减两两 Morgan Tanimoto 均值，半径 2、2,048 位、忽略手性。口袋内至少两分子方可计入宏均值。')
    h('6　失败归因、力学边界与耗时')
    put('三组的未通过槽均停在组装层。下表按失败槽中的标签统计，一个槽可命中多项。D0 和 D2 共享组装结果。\n')
    labels={'disconnected':'断连','invalid_bare':'裸核非法','short':'键过短','long':'键过长','n_targets_bad':'目标键长','bad_direction':'方向','hard_overlaps':'硬重叠',
            'nonbond_clashes':'非键碰撞','pocket_clashes':'蛋白碰撞','escaped':'逃逸','excess':'过量运动','absolute_intra_clash':'全原子内部碰撞',
            'absolute_protein_clash':'全原子蛋白碰撞','severe_motion_guard':'运动保护'}
    keys=list(dict.fromkeys([*labels,*[k for p,a,z,n in each() for k in z['failure']['failed_labels']]]))
    failures=[]
    for key in ['total',*keys]:
        rec=['失败槽总数' if key=='total' else labels.get(key,key)]
        for p in PANELS:
            rec.append(' / '.join(str(z['slots']-z['counts']['success'] if key=='total' else z['failure']['failed_labels'].get(key,0)) for z in panels[p]['arms'].values()))
        failures.append(rec)
    table(['失败项','全体 Base / D0 / D2','原缺库 Base / D0 / D2','双未见 Base / D0 / D2'],failures)
    put('每槽先计算跨片段键长绝对误差与适用方向余弦均值，再对通过槽等权汇总。采纳率以触发槽作分母。\n')
    def cost():
        for p,a,z,name in each():
            t=z['timing'];c=z['counts']
            yield [name,num(v(z,'cross_MAE_A')),num(v(z,'direction_cosine')),frac(c['trigger'],z['slots']),frac(c['adopt'],c['trigger']),
                num(v(z,'main_s')),num(v(z,'refine_s')),num(t['mean_seconds']),num(t['ratio_to_Base'],2)+'×']
    table(['面板与组','键长 MAE Å','方向余弦','W1 触发','W1 采纳','主轨 s','精修 s','每槽 s','相对 Base'],cost())
    put('耗时按槽重建，Base 使用历史后端总时长，D0 为历史主轨加本轮实际精修、修饰与终检。D2 仅追加一次修饰放行与复核，平均另耗 '+num(sec['timing']['D2_increment_s']/1000,4)+' 秒。历史计时含原流程开销，跨次负载及 I/O 可能不同，倍数只用于预算估算。上述时间不含 Vina。')
    h('7　方案锁定与完整性')
    t=f['totals'];mx=f['maxima']
    put('固定种子按顺序为 14317、28109、46703、51971、63241、74507、85819、97127、108433、119747。主裸核库 2,183 个活跃条目，隔离 920。复用 R1_CD_Reg 温度 0.85、top-p 0.90 的封存提议和随机流。首次可行 979/1,000，至多 8 次后 1,000/1,000。全部 1,000 份 witness 重新独立检查，布局上限 250,000，搜索上限 25,000。冻结 SigmaDock、C1b 选边、C0 方向与 Deco_ArmA。评分、原生配体与 D2 均不参与触发和采纳。\n')
    put('M2_OPEN_BASE 的 17 步保持不变。先要求主轨连通，再判断主轨失败或 E₉₀ > 0，满足任一条件才精修 k=8…16。原 W1 配体力保留，蛋白截断为 0.90 倍 Bondi 半径和，α 为 0.38172023，单对上限 0.97854614，逐原子蛋白力上限为其两倍。原成功主轨须精修完整、成功且 E₉₀ 严降才采纳。原失败主轨优先采用成功救援，两者均失败时按无蛋白碰撞、碰撞数更低、最小非键距离更大依次判断。\n')
    put('统计阶段首次比较 Base 汇总表时，重试直方图的整数键与旧 JSON 字符串键不等，程序自动停下。逐槽记录一致。仅将直方图键转为相同的 JSON 表示后，三层 Base 与原生汇总逐字段相等。生成和评分均未重跑。见[原始中止记录](incident_stats_json_keys/INCIDENT.json)。\n')
    put(f'共触发 {t["triggered"]} 槽，运行 {t["steps"]:,} 步，采纳 {t["adopted"]} 槽。已成功主轨中有 {t["successful_main_improved"]} 槽严格降低 E₉₀。{t["scaled"]} 步缩放，退化方向 {t["degenerate"]} 次、原子限幅 {t["atom_caps"]} 次。蛋白力最大 {mx["prot_max"]:.6f}，虚拟原子受力最大 {mx["prot_dummy_force"]:.1f}。伪力附加平移和旋转上界的实测最大值为 {mx["dT_bound_A"]:.8f} Å 和 {mx["dR_bound_rad"]:.8f} rad，均低于 0.2 Å 和 0.12 rad。这些上界只约束伪力增量。\n')
    put('Stage 0 逐原子核验了 76 个 SQLite 口袋和 24 个按既有方法重建的 PDB 口袋。6 槽零回归覆盖两种来源及 W1 触发和未触发情形，槽号为 '+ '、'.join(str(x['slot']) for x in u['zero'])+'。原主轨、选定裸核及世界坐标的最大偏差均为 0.0 Å。两个官方主轨终态的初始最近接触均小于 2.2 Å，比较 k=8 走一步后有无蛋白力的结果。\n')
    table(['符号测试槽位','无蛋白力 Å','A3 蛋白力 Å','最近距离增加 Å','虚拟受力','等变最大误差'],
          [[x['slot'],num(x['control']['minimum'],6),num(x['protein']['minimum'],6),num(x['protein']['minimum']-x['control']['minimum'],6),x['protein']['prot_dummy_force'],format(max(x['se3_errors']),'.3e')] for x in u['sign']])
    put('v6-5 未单列外部主轨 .pt 的历史逐文件 SHA256。已对全部 1,000 份核验 ZIP CRC、在本次首次读取时登记字节摘要，结束后再次比对。另以封存 TASKS 的终态 T/R 摘要和图签名为锚，从刚体参数重建的裸核坐标逐位相同。外部文件的首次摘要只提供本轮前后未变证据。权重、v6-6a 受力逻辑及 v6-5 评分代码均按原清单核对。\n')
    put('物理 GPU 3 运行 ID 0–49，物理 GPU 4 运行 ID 50–99。两张 A100-SXM4-80GB 在 CUDA 初始化前各用 1 MiB、利用率均为 0%，UUID 和 PCI 一致。单进程仅见本卡，FP32 确定性运行，关闭 TF32、AMP 与 cuDNN benchmark。模型训练步数为 0。设备与冻结参数复核见 [DEVICE.json](DEVICE.json) 和 [FROZEN_AFTER.json](FROZEN_AFTER.json)。')
    h('8　世界坐标案例')
    put('以 Base 减 D0 原位 Score 的改善从大到小排序，相同改善按槽号排序。三组需全部通过且有分数。先保证覆盖训练双未见与原缺库，再按顺序补满 5 个不同 ID。案例仅展示差异较大的槽，不代表全体效果。\n')
    def cases():
        for r in index['groups']:
            labels=('双未见 ' if r['strict'] else '')+('原缺库' if r['missing'] else '')
            def item(a):return r['arms'][a]
            yield [f"[{r['id']}]({r['folder']}/metrics.json)",r['seed'],labels.strip() or '全体',
                 ' / '.join(num(item(a)['score']) for a in ARMS),num(r['delta_score']),
                 ' / '.join(str(item(a)['geometry']['pairs75']) for a in ARMS),
                 ' / '.join(num(item(a)['geometry']['min_protein_A']) for a in ARMS)]
    table(['ID 与文件','种子','分层','Score 基线/D0/D2','D0 减基线','软碰撞对 基线/D0/D2','最近 Å 基线/D0/D2'],cases())
    put(f'各目录包含 Base_full.sdf、A3_D0_full.sdf、A3_D2_full.sdf、native_ligand.sdf 与 metrics.json。20 份 SDF 按无人工原子映射规则回读，逐索引核验元素、电荷、同位素、无向键和归一化立体 SMILES。世界坐标最大逐原子读写误差 {index["max_error_A"]:.8f} Å，小于 0.0001 Å。此误差只衡量文件往返一致性。')
    h('9　结论边界与复核入口')
    put(read('INTERPRETATION.json')['decision']+'\n')
    put('在本机原始只读封存环境和只含本轮 code 目录、INTERPRETATION.json 的新输出目录中，依次从仓库根目录运行以下阶段。已有封存目录会阻止重跑。外部大缓存、原始权重与中间轨迹均不随报告发布。只核对结果可在本轮目录运行 sha256sum -c ARTIFACTS.sha256。\n')
    put('~~~bash')
    for f0 in ['run.sh','cpu.sh','finish.sh']:put('bash runs/'+R.name+'/code/'+f0)
    put('~~~\n')
    put('逐槽输入、终态、耗时和失败标签在 [TASKS.jsonl](TASKS.jsonl)。[FORCE_STEPS.csv.gz](FORCE_STEPS.csv.gz) 保留每步受力与缩放。[SCORING.json](SCORING.json) 与 [VINA_DETAILS.jsonl.gz](VINA_DETAILS.jsonl.gz) 保存汇总和分子级复查。[PER_POCKET.csv](PER_POCKET.csv) 与 [TABLES.csv](TABLES.csv) 可直接复核分母。世界坐标原始与 Min 结构分别收录于 GENERATED_WORLD.sdf.gz、VINA_MIN_WORLD.sdf.gz，前者包含两组通过的裸核与完整分子，后者只包含可评分的 A3 结构。')
    write('REPORT_V6_6B_OFFICIAL100_ZH.md','\n'.join(out)+'\n')
if __name__=='__main__':stop('报告',render)
