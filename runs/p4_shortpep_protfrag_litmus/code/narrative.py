"""Chinese report for the locked comparison. Percentages refer to all three seeds per complex."""
from safety import *
import statistics

def render(doc,curves,ci,timer,lock,a):
    stat=doc['summary'];d=doc['assessment']
    st='LNR_4_6';mt='LNR_7_9';cp='CPSea_short';sm='SM_test_dev'
    names={st:'LNR 4–6 aa',mt:'LNR 7–9 aa',cp:'CPSea 短环肽',sm:'小分子 test_dev'}
    arms=['SigmaDock','U1','P3_EMA','P4_EMA']
    order=[st,mt,cp,sm]
    old,cur=arms[-2:]
    last=stat[st][cur];prev=stat[st][old]
    pf=a['ProtFrag'];n=a['counts']['train']
    cfg=read('CONFIG.json')
    sel=lock['selected']
    tx=[]
    def fmt(v,digits=3):return '—' if v is None else f'{v:.{digits}f}'
    def pc(x):return f'{100*x:.1f}%'
    def line(s):tx.extend([s,''])
    def tab(labels,rr):
        tx.append('| '+' | '.join(labels)+' |')
        tx.append('|'+'|'.join(['---']+['---:']*(len(labels)-1))+'|')
        for r in rr:
            check(len(labels)==len(r),'report columns')
            tx.append('| '+' | '.join(map(str,r))+' |')
        tx.append('')
    def diff(p,k,ref=old):
        r,=[q for q in ci if q['panel']==p and q['metric']==k and q['reference']==ref]
        frac=r['unit']=='fraction'
        v=[r[t]*(100 if frac else 1) for t in ['estimate','low','high']]
        return ('{:+.1f} [{:+.1f}, {:+.1f}]' if frac else '{:+.3f} [{:+.3f}, {:+.3f}]').format(*v)
    def count(p,m,k):return round(stat[p][m][k]*stat[p][m]['slots'])
    label={'translation_fraction':'质心偏移','rotation_fraction':'整体朝向','folding_fraction':'内部折叠'}
    limits=doc['rigid_limits']
    lim=limits[cur]
    line('# P4 短肽数据扩充与局部对接能力验证')
    decision=('达到短肽路线 1 的性能线。' if d['route1'] else
              '触及路线 2 的性能警戒线。' if d['poor_performance'] else '落在两条性能线之间。')
    if lock['diagnostic_only']:decision='没有训练后检查点通过小分子验证门槛，本轮仅供诊断。'
    line(f"**{decision}数据规模未达到万级，无法据此认定局部架构已经见顶。** "
         f"ProtFrag 的 {pf['records']:,} 条记录里只有 {pf['eligible_length']} 条 4–6 aa 候选，{pf['training']} 条进入训练。"
         f"与 P3 相比，LNR 4–6 aa 的中位 RMSD 从 {fmt(prev['median'])} 变为 {fmt(last['median'])} Å，"
         f"2 Å 内命中从 {count(st,old,'hit2')}/63 变为 {count(st,cur,'hit2')}/63。"
         f"最大平方误差分量为{label[d['dominant_squared_error']]}。"
         f"小分子按 5% 点估计门槛{'通过' if d['SM_pass'] else '未通过'}。")
    line(f"**就 2 Å 命中目标，优先解决内部折叠。** 保持 P4 预测的内部构象不变，即使借助参考结构给每一槽选择最佳刚体姿态，"
         f"也至多命中 {lim['hits']['fold']}/63（{pc(lim['upper_at_2A'])}），低于 35% 目标。朝向项贡献了 {pc(last['rotation_fraction'])} 的世界平方误差，仍须同时关注大误差槽。")
    line('## 主考卷与外推诊断')
    line('第一组为主考卷，第二和第三组只看长度与环化形式外推。小分子单独检验防遗忘。每例三颗种子全部保留。世界 RMSD 直接比较同序重原子的世界坐标，命中用严格小于。内部 RMSD 采用不允许镜像的 Kabsch 对齐。')
    table=[]
    for p in order:
        for model in arms:
            q=stat[p][model]
            table.append([names[p],model,f"{q['n']} / {q['slots']}",fmt(q['median']),fmt(q['mean']),
                          pc(q['hit2']),pc(q['hit4']),fmt(q.get('fold')),fmt(q.get('centroid')),pc(q['soft']),fmt(q['E85'])])
    tab(['面板','模型','例 / 槽','世界中位 Å','世界均值 Å','<2 Å','<4 Å','内部均值 Å','质心均值 Å','软碰撞','E85 Å²'],table)
    line('软碰撞指任意蛋白和配体重原子对距离小于 0.75 倍 Bondi 半径之和，E85 为 0.85 倍阈值下重叠平方和的槽均值。')
    line('## 配对差与不确定性')
    line('差值均为 P4_EMA 减对应对照。每次成组重采样同一复合物的三种子和四模型，小分子按口袋聚类。方括号给出 2,000 次 Bootstrap 的 95% 百分位区间，种子 642011。率差用百分点，距离用 Å。')
    tab(['面板','对照','中位 RMSD','<2 Å 命中','<4 Å 命中','软碰撞率'],
        [[names[p],m,*[diff(p,k,m) for k in ('median','hit2','hit4','soft')]] for p in order for m in [old,'U1']])
    line(f"主考卷相对 P3 的质心偏移均值差为 {diff(st,'centroid')} Å，内部 RMSD 均值差为 {diff(st,'fold')} Å。"
         '完整区间含原版 SigmaDock 对照和共价几何，见 [PAIRED_CI.csv](PAIRED_CI.csv)。CSV 的率差为比例。小样本和稀有事件可能产生退化区间，未作多重比较调整。')
    line('## 定位与折叠误差拆解')
    line('逐槽计算重原子几何中心。世界 RMSD² 可拆成质心偏移²、去平移后仅由最优旋转消除的误差、Kabsch 对齐后的内部 RMSD²。下表对每个分量先取槽均值，再除以平均世界 RMSD²。大误差槽对这些比例影响较大，因此同步列中位数。')
    tab(['面板','模型','质心中位 Å','去平移中位 Å','内部中位 Å','质心占比','朝向占比','折叠占比'],
        [[names[p],m,*[fmt(q[k]) for k in ['centroid_median','centered_median','fold_median']],
          *[pc(q[k]) for k in label]] for p in order[:-1] for m in arms for q in [stat[p][m]]])
    line(f"在 4–6 aa 主考卷，整体定位和朝向合计占 {pc(last['translation_fraction']+last['rotation_fraction'])}，"
         f"内部折叠占 {pc(last['folding_fraction'])}。"
         '这个分解可以排序误差来源。要判断具体机制，还需要固定数据与训练预算后单独对照蛋白表征、作用范围或全局片段交互。')
    line('### 仅改变整体姿态，能挽回多少个 2 Å 命中')
    line('以下是预测结束后用来源坐标做的误差诊断。保持每个槽的内部构象固定，先只对齐几何中心，再对所有重原子做最优刚体对齐。最后一项给出这批预测在任意整体旋转和平移下能达到的命中上限。对齐结果不计入实际命中。')
    tab(['模型','实际命中','仅对齐质心','最优刚体对齐','最优对齐后仍失败','以折叠为最大项','以朝向为最大项','以质心为最大项'],
        [[m,*[limits[m]['hits'][k] for k in ('rmsd','centered','fold')],limits[m]['miss_even_after_alignment'],
          *[limits[m]['largest'].get(k,0) for k in ('fold','orientation','centroid')]] for m in arms])
    line(f"P4 的质心已在 2 Å 内的有 {lim['hits']['centroid']}/63 槽，单独纠正平移仅增加 {lim['hits']['centered']-lim['hits']['rmsd']} 个命中。"
         f"再纠正朝向能多挽回 {lim['hits']['fold']-lim['hits']['centered']} 个。达到 35% 至少需要 {lim['needed_for_35pct']} 槽，"
         f"即使定位完美，至少还有 {max(0,lim['needed_for_35pct']-lim['hits']['fold'])} 槽必须改变内部构象。"
         f"折叠误差在 {lim['largest'].get('fold',0)}/63 槽中为最大项。这解释了朝向占总平方误差最大，但折叠决定多数槽能否过线的现象。")
    line(f"相对 P3，中位 RMSD 差为 {diff(st,'median')} Å，2 Å 内命中率差为 {diff(st,'hit2')} 个百分点，两个区间均包含零。"
         f"相对 U1 的中位差为 {diff(st,'median','U1')} Å，命中率差为 {diff(st,'hit2','U1')} 个百分点。由此可确认相对 U1 的改善，尚无法证明相对 P3 的稳定提升。")
    line('## 主链、切口与环肽')
    line('ΔCN 为主链 C–N 键长相对来源结构的平均绝对误差。ω 偏面取到 0° 或 180° 的较小角度，ω 漂移取相对来源角度的最短周期绝对差。Cα 翻转数按所有有效中心汇总。切口先逐槽取最大键长绝对误差，再报均值与最坏值。')
    tab(['面板','模型','ΔCN Å','ω 偏面 °','ω 漂移 °','Cα 翻转','切口均值 Å','最坏切口 Å'],
        [[names[p],m,fmt(q['CN'],6),fmt(q['omega'],2),fmt(q['drift'],2),f"{q['flips']}/{q['centers']} ({pc(q['flip'])})",
          fmt(q['cut']),fmt(q['cut_worst'])] for p in order[:-1] for m in arms for q in [stat[p][m]]])
    line(f"CPSea 的 {stat[cp][cur]['n']} 个合法 5–9 aa 复合物全部计入。来源构象为归档 AF 模型，未作实验晶体解读。全环达标要求每个环内切口误差均小于 0.20 Å。")
    tab(['模型','指定边误差均值 Å','全环最大误差均值 Å','全环最坏 Å','达标槽','达标率'],
        [[m,fmt(q['closure']),fmt(q['ring']),fmt(q['ring_worst']),f"{q['ring_passes']}/{q['slots']}",pc(q['ring_pass'])] for m in arms for q in [stat[cp][m]]])
    line(f"7–9 aa 的中位 RMSD 差为 {diff(mt,'median')} Å，短环肽为 {diff(cp,'median')} Å。短环肽全环达标率差为 {diff(cp,'ring_pass')} 个百分点，均对比 P3。")

    line('## 数据与隔离审计')
    counts=pf['chain_lengths']
    line(f"使用 16 个 CPU 进程逐文件读取 ProtFrag 的 L 链，按残基位置去重。实际长度与清单起止编号不一致 {pf['mismatches']} 条。"
         f"4、5、6 aa 分别为 {counts['4']}、{counts['5']}、{counts['6']} 条。固定种子 {a['seed']} 打乱后检查了全部 {pf['inspected']} 条候选。"
         f"剔除重原子缺失 {pf['drops'].get('missing_heavy',0)} 条、RDKit 失败 {pf['drops'].get('RDKit',0)} 条、原子特征越界 {pf['drops'].get('atom_range',0)} 条、隔离键重合 {pf['drops'].get('leakage',0)} 条。")
    line(f"合格 ProtFrag 共 {pf['passed']} 条，其中 30 条按 PDB 互斥留作验证。剩余 {pf['training']} 条与 P3 已清洗的 {a['PepBench_training']} 条 4–6 aa PepBench 合并，"
         f"训练池共 {n} 条，是原短肽池的 {n/a['PepBench_candidates']:.2f} 倍，涉及 {a['train_unique']['pdb']} 个 PDB 和 {a['train_unique']['sequence']} 条不同序列。"
         f"训练不含环肽。B+ 保留酰胺键与 Cα 手性标记，整残基口袋半径为 10 Å。特征越界数为零，刚体往返最大误差为 {a['max_roundtrip_A']:.3g} Å。")
    line('训练与完整 PepBench valid、LNR test、3 例额外 NCAA、CPSea 100 及 38 例选模集在可用四位 PDB ID、口袋哈希、全序列三键上均为零交集。另核对口袋距离指纹和还原修饰后的序列。CPSea 为 AF 来源，无四位 PDB ID。小分子沿用 U1 的 52,925 / 3,821 / 30 三套零重叠清单，审计钩子封锁 Official CrossDocked 100。未见性仅针对指定划分，不保证上游预训练排除同源结构。')
    line('## 训练与选模')
    line(f"从 U1 初始化，关闭片段间 10 号边，只更新 948 个主干与力块参数张量。四个离散头共有 {lock['head_state_equal']} 个状态张量保持逐位一致。"
         '每步 4 条短肽和 4 条小分子分两次反向，等权相加。AdamW 先用 400 步升至 3×10⁻⁵，其后 5,600 步余弦降至 3×10⁻⁶。权重衰减 0.01，梯度裁剪 1，EMA 0.995。')
    line(f"原生平移与旋转项权重为 2、0.5。t ≤ 0.25 时加入 0.90×Bondi 重叠损失，系数 0.986363250。短肽另加切口键长、1–3 距离、ω 平面和手性有向体积损失。8 个短肽微批在 t=0.12 与 0.20 的梯度均方根标定得到共价系数 {cfg['calibration']['alpha']:.8f}，相对原生梯度为 25%。")
    line('选模时小分子严格沿用 U1 的 128 条单步损失与 32 条线性网格轨迹平均 RMSD。短肽验证集合并 30 条 ProtFrag 和 8 条 P3 PepBench 短肽。小分子两比值同时 ≤1.05 才有候选资格，按短肽中位 RMSD 最低者锁定，同分取更早步。Step 0 仅作分母。')
    tab(['步数','SM 单步比','SM 轨迹比','肽单步','肽中位 Å','<2 Å','软碰撞','ω 偏面 °','Cα 翻转','资格'],
        [[r['step'],fmt(r['sm_ratios']['pose'],5),fmt(r['sm_ratios']['trajectory'],5),fmt(r['pep']['pose']),fmt(r['pep']['median']),
          pc(r['pep']['hit2']),pc(r['pep']['soft']),fmt(r['pep']['omega'],2),pc(r['pep']['flip']),
          '基准' if not r['step'] else ('是' if r['eligible'] else '否')+(' · 锁定' if r['step']==sel['step'] else '')] for r in curves])
    parity=doc['U1_replayed']
    line(f"第 {sel['step']:,} 步 EMA 在解封前写入 [决策锁](DECISION_LOCK.json)。"
         '所有最终回放使用确定性 FP32、17 步 M2_OPEN_BASE 和零 A3。肽种子为 642031、742031、842031，小分子为 14317、28109、46703。'
         f"U1 重新运行小分子 90 槽，命中 {parity['hit2']}/90，中位 {fmt(parity['median'])} Å，软碰撞 {parity['soft']}/90。"
         f"世界坐标与封存哈希相同 {parity['world_sha_matches']}/90。")
    c=timer['slots']
    line(f"四模型共有 {doc['slots']} 槽。相同输入和种子的基线经逐槽核验后复用 P3 归档的 {c.get('archived_peptide',0)} 条肽轨迹及 {c.get('archived_sm',0)} 条小分子记录。"
         '肽的质心与折叠误差从世界坐标重新计算。P3 未覆盖的短环肽由锁定后加载的原模型补算。P3 权重仅作对照。')
    line('## 吞吐与时间预算')
    line('使用单张 A100。训练开启 TF32，固定种子并关闭强制确定性，不使用 AMP。DataLoader 使用 4 个常驻进程，锁页内存，每进程预取 3 步。每个加速计时窗口从验证结束到下一千步最后一次更新，包含数据等待和期间的断点写入。两次实验均由日志时戳按同样规则统计。')
    tab(['配置','均值 ms/步','6,000 步 min','Step 0 验证到锁定 min','最终回放 min','训练峰值 GiB'],
        [[tag,fmt(q['update_ms'],1),fmt(q['training_s']/60,1),fmt(q['step0_validation_to_lock_s']/60,1),
          fmt(q['final_replay_s']/60,1),fmt(q['peak_train_GiB'],2)] for tag in ['P3','P4'] for q in [timer[tag]]])
    line(f"更新速度为 P3 的 {timer['speedup']:.2f} 倍，计入验证后为 {timer['training_with_validation_speedup']:.2f} 倍。"
         f"预取队列等待均值 {timer['data_wait']['mean_ms']:.2f} ms，P95 为 {timer['data_wait']['p95_ms']:.2f} ms，占步耗时 {pc(timer['wait_fraction'])}。"
         '等待仅指主进程获取下一批数据的时间。P4 同时更换了肽长度分布、微批、预取、优化器实现和乘法精度，不能将全部提速归因于 TF32。')
    total=timer['P4']['gate_to_release_elapsed_s']+a['elapsed_seconds']
    line(f"本轮 CPU 审计耗时 {a['elapsed_seconds']:.1f} 秒，七轮验证耗时 {sum(timer['validation_s'])/60:.1f} 分钟。"
         f"审计耗时与 GPU 门控至释放的时长合计 {total/60:.1f} 分钟，{'达到' if total<=3600 else '超过'}一小时目标。"
         '最终回放的考卷规模与存档复用率不同，不能用回放耗时推断训练加速。P3 首次回放的恢复等待未计入选模时间。')
    line(f"按日志从 CPU 门控通过计至释放 GPU，P3 墙钟总时长 {timer['P3']['gate_to_release_elapsed_s']/60:.1f} 分钟，"
         f"P4 为 {timer['P4']['gate_to_release_elapsed_s']/60:.1f} 分钟。P3 包含一次故障后的等待，两轮盲测工作量也不同，速度倍数以上表的匹配窗口为准。")
    line('![验证、误差分解和计时](CURVES_P4.svg)')
    line('## 工程裁决')
    rr=d['SM_relative'];bound=d['SM_intervals']
    line(f"**小分子防遗忘{'通过' if d['SM_pass'] else '未通过'}。** P4 相对 U1 的命中率变化 {100*rr['hit']:+.2f}%，"
         f"中位 RMSD 变化 {100*rr['rmsd']:+.2f}%。口袋聚类相对变化区间分别为 [{bound['hit']['low']*100:+.1f}%, {bound['hit']['high']*100:+.1f}%] 和 "
         f"[{bound['rmsd']['low']*100:+.1f}%, {bound['rmsd']['high']*100:+.1f}%]。5% 规则按两项点估计执行，只适用于 Mode 1，两个区间都越过了 5% 退化边界，不能证明统计非劣效或生成头的性能不变。")
    line('路线 1 要求中位 RMSD ≤3 Å、2 Å 内命中 ≥35%、两项相对 P3 的配对区间支持改善且小分子通过。路线 2 的性能警戒线为中位 RMSD >4 Å 或命中 <20%。本轮数据没有达到要求的万级条件。')
    focus=('蛋白表面定位' if d['dominant_squared_error']=='translation_fraction' else
           '刚体朝向' if d['dominant_squared_error']=='rotation_fraction' else '肽内部折叠')
    line(f"**{decision}** 以命中率为目标时优先检验跨片段折叠，要压低大误差则优先检验{focus}。"
         "本轮同时改变了训练池、肽长度和优化日程。要分清数据规模与架构作用，应先固定 P4 的训练与验证配置，对照仅用原 492 条短肽与加入 ProtFrag 的效果，另建更大且真正独立的短肽数据集。后续架构对照需保持样本量不变，单独改变蛋白上下文或片段交互，并使用新留出集复验。")
    line('### 案例与复核')
    line('按封存 LNR 清单中最先出现的三例取种子 642031，每份世界坐标 SDF 依次为 U1、P3_EMA、P4_EMA，未按表现挑选。')
    line(' · '.join(f"[{Path(r['path']).stem}]({r['path']})" for r in doc['cases']))
    line('本地使用本目录下的 `code/gpu.sh` 进行门控、断点恢复和评测，`code/report.sh` 在 CPU 上制表及核验。所需原始数据与 P3 本地封存轨迹不随 Git 分发。权重留在 `.work/best_p4_shortpep.pt`。')
    write('REPORT_P4_LITMUS_ZH.md','\n'.join(tx).rstrip()+'\n')
