from metrics import GROUPS, METHODS
KEY=['7KQU_YOF','8HO0_3ZI','8DP2_UMA','8AUH_L9I','7EPV_FDA']
def render(data,summary,ci,gate,checks):
    tab={(r['mode'],r['method'],r['bin']):r for r in summary}
    ind={(r['mode'],r['method'],r['id']):r for r in data}
    pairs={(r['mode'],r['method'],r['reference_mode'],r['reference']):r for r in ci if r['metric']=='joint'}
    def count(m,mode='raw'):return tab[mode,m,'all']['joint']
    def delta(a,b):return f"{count(a)-count(b):+d}"
    def row(p):
        return f"{p['gain']}/{p['loss']}，{p['delta_pp']:+.1f} [{p['ci95_low_pp']:+.1f}, {p['ci95_high_pp']:+.1f}]，{p['mcnemar_exact_two_sided']:.3g}"
    def stats(mode,methods):
        lines=['|方法|联合 /30|1–3|4–6|7+|合规 /30|命中 /30|Oracle 联合|中位 RMSD (Å)|回退|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for m in methods:
            q=tab[mode,m,'all']
            bins='|'.join(str(tab[mode,m,b]['joint']) for b in GROUPS[1:])
            lines.append(f"|{m}|{q['joint']}|{bins}|{q['valid_27']}|{q['hit']}|{q['oracle_joint']}|{q['median_rmsd_A']:.3f}|{q['fallback']}|")
        return lines
    def keys(mode):
        lines=['|复合物|Arm0|PB7_only|Arm1|Arm2_pure|Arm2|Base_N40|Arm3_pure|Arm3|','|---|---|---|---|---|---|---|---|---|']
        for k in KEY:
            cells=[]
            for m in METHODS:
                q=ind[mode,m,k]
                if q['joint']:symbol='✓'
                elif not q['valid_27'] and not q['hit']:symbol='双失'
                else:symbol='超距' if not q['hit'] else '不合规'
                cells.append(f"{q['seed']}{'*' if q['fallback'] else ''} / {q['rmsd_A']:.2f} / {symbol}")
            lines.append('|'+k+'|'+'|'.join(cells)+'|')
        return lines
    def changed(a,b,mode='raw'):
        gains,losses=[],[]
        for k in gate['ids']:
            x,y=ind[mode,a,k],ind[mode,b,k]
            if x['joint']>y['joint']:gains.append(k)
            if x['joint']<y['joint']:losses.append(k)
        return '新增 '+('、'.join(gains) or '0 例')+'，损失 '+('、'.join(losses) or '0 例')
    def detail(mode,method,bmode,base):
        q=pairs[mode,method,bmode,base]
        return f"{q['net']:+d} 例，{q['delta_pp']:+.1f} 个百分点，95% CI [{q['ci95_low_pp']:+.1f}, {q['ci95_high_pp']:+.1f}]，p={q['mcnemar_exact_two_sided']:.3g}"
    hist=gate['baseline_replay']
    missed=[k for k in gate['ids'] if ind['raw','Arm3',k]['oracle_joint'] and not ind['raw','Arm3',k]['joint']]
    recovered=[k for k in gate['ids'] if ind['min','Arm3',k]['joint'] and not ind['raw','Arm3',k]['joint']]
    sign=[k for k in gate['ids'] if ind['raw','PB7_only',k]['seed']!=ind['raw','Arm1',k]['seed']]
    lines=['# M33b｜30 例晶体盲对接消融','',
        f"**未松弛联合通过数**　B-1 原排序 {count('Arm0')}/30，单调 PB7 {count('Arm1')}/30，20 种子排斥加保护 {count('Arm2')}/30，40 种子排斥加保护 {count('Arm3')}/30。单纯扩充无外力池至 40 个种子得到 {count('Base_N40')}/30。",
        '',
        f"**N20 排斥臂的观察值最高。** 相对 Arm0，{changed('Arm2','Arm0')}。其中 7KQU_YOF 和 8HO0_3ZI 的基线失败项是有机辅因子距离，8DP2_UMA 是无机辅因子距离。7LMO_NYO 则在合规的情况下超过了 2 Å。配对区间包含零，样本不足以确认总体改善。",
        '',
        f"**扩池后仍有漏选。** 从 Arm2 到 Arm3，Oracle 联合从 {tab['raw','Arm2','all']['oracle_joint']} 增至 {tab['raw','Arm3','all']['oracle_joint']}，盲选却少通过 1 例。Arm3 在 {'、'.join(missed)} 的池中有合格构象但未选中。",
        '', '## 未松弛主表','',
        '联合通过要求完整 redock 的 27 项全部为真，且对称感知 RMSD 严格小于 2 Å。缺值计失败。三层各 10 例，片段数取 seed 0。Oracle 联合指所用池中至少有一个联合通过的构象。','',
        *stats('raw',['Orig5']+METHODS),'',
        f"- **排序**　PB7_only 仅将 PB5 换为 PB7，保留原符号公式。600 个基线构象中有 {hist['nonnegative']} 个 E≥0。加两项检查改变 {hist['change_PB7']} 例选择，联合 {delta('PB7_only','Arm0')} 例。再修正符号改变 {hist['change_sign']} 例选择（{'、'.join(sign)}），联合 {delta('Arm1','PB7_only')} 例。",
        f"- **N20 排斥**　Arm2_pure 对 Arm1 为 {detail('raw','Arm2_pure','raw','Arm1')}。保护回退 {tab['raw','Arm2','all']['fallback']} 例，联合净变化 {delta('Arm2','Arm2_pure')} 例。N20 和 N40 均仅回退 7PT3_3KK，排斥池最大 p7 为 5/7，基线池为 6/7，回退后仍未联合通过。",
        f"- **采样增量**　Base_N40 对 Arm1 为 {detail('raw','Base_N40','raw','Arm1')}。排斥池从 20 增至 40，纯排斥的联合通过数变化 {delta('Arm3_pure','Arm2_pure')} 例。",
        f"- **固定 N40 的排斥增量**　Arm3_pure 对 Base_N40 为 {detail('raw','Arm3_pure','raw','Base_N40')}。加保护后 Arm3 对 Base_N40 为 {detail('raw','Arm3','raw','Base_N40')}。{changed('Arm3','Base_N40')}。",
        f"- **对基线**　Arm3 对 Arm0，{changed('Arm3','Arm0')}。对 Orig5，{changed('Arm3','Orig5')}。两条基线均为 19/30，应分别按 ID 比较。",
        '', '## 未松弛配对统计','',
        '每格依次为新增/损失例数、联合通过率差（百分点）和 95% 区间、双侧精确 McNemar p 值。按锁定顺序对 30 个复合物有放回整组抽样 2,000 次，种子 642011，取百分位区间。多重比较未校正。','',
        '|方法|相对 Arm0|相对 Orig5|','|---|---|---|']
    for m in METHODS:
        lines.append(f"|{m}|{row(pairs['raw',m,'raw','Arm0']) if m!='Arm0' else '自身'}|{row(pairs['raw',m,'raw','Orig5'])}|")
    lines+=['','## 关键复合物（未松弛）','',
            '单元格为种子 / RMSD（Å）/ 结果。✓ 表示联合通过，超距表示仅 RMSD 失败，双失表示两项均失败。星号表示回退。逐项失败见 PER_COMPLEX_M33B.csv。','',
            *keys('raw'),'','## 局部松弛诊断分表','',
            '独立重排两个松弛池，每臂与未松弛结果分别记账。锁定的 Vina 23d1252-mod 不支持请求中的 --minimize。实际运行 --local_only --autobox --out，单线程、种子 1，随后以松弛后的 PDBQT 重新运行 Vinardo --score_only。此处报告该二进制的局部搜索结果。','',
            *stats('min',METHODS),'',
            f"Arm3 松弛并重排后多通过 {'、'.join(recovered)}，共 {count('Arm3','min')}/30。该变化同时包含局部优化和重新排序的作用，不能单独归因于坐标松弛。",
            '',
            '|相对各自未松弛臂|新增/损失、百分点差与区间、p 值|','|---|---|']
    for m in METHODS:lines.append(f"|{m}|{row(pairs['min',m,'raw',m])}|")
    lines+=['','### 关键复合物（局部松弛后）','',*keys('min'),'',
        '## 盲法与校验','',
        '- 实验只使用 m28 task1a 锁定的 30 个 ID。准备时预览混合校验清单首行，显示了一个面板外 ID 和摘要，未打开该 ID 的结构或结果。受体 SHA256 对齐 m27、m28、m29 及 m32 预处理所用 m26 seed 0 输入摘要。未读 m32 结果表。目标配体重原子为零。7C8Q_DSG 原 PDB 有两个标为 DSG 的孤立氢，盲算副本排除它们及 PDBQT 的 4 条对应氢记录。30 例均无 Xe/Mo/B 兼容删除。终评始终使用未经删减的原始受体。',
        f"- B-1 EMA 5000 固定，零训练、零重选模，单张 80GB A100，确定性 FP32。G2 10 Å 固定受体图，40 步 EDM，ρ=3、t_min=0.005、噪声 0。600 个基线先验逐一匹配，30 个 PB5 选中种子与 m29 一致。零增益与原生三例全轨迹最大绝对误差 {gate['equivalence']['max_trajectory_error_A']:.3g} Å。",
        f"- 种子 20–39 从清空构象的拓扑重新嵌入。图生成结束后，隔离进程只核验初始 RMSD，全部 1,200 个输入最小值 {gate['initial']['min_initial_rmsd_A']:.3f} Å。每例盲选先锁定，随后独立终评。5 Å 对照使用 m28 记录的 Orig5 选中种子和 m27 的原始 20 个构象，重新评测 600 个候选。未加载其他模型。",
        '- PB7 在无构象模板手性、键长、键角、分子内碰撞和蛋白距离之外，加入两个非水辅因子距离检查。按受体 HETATM 残基分组，金属及单个重原子的离子用 0.75 倍共价半径和，其余多原子配基用 0.75 倍范德华半径和。终评保留 PoseBusters 0.6.5 自身的分类、水与体积检查。',
        '- Arm0 用 −E·p5⁴，PB7_only 用 −E·p7⁴。其余臂 E<0 用 −E·p7⁴，E≥0 用 −E−1000·(1−p7⁴)，同分取最小种子。仅当排斥池最大 p7 严格较低才回退。N40 对照也取 40 个无外力候选，松弛分表的回退只在松弛池间进行。纯排斥行供独立评估，池间差异不使用参考答案决策。',
        f"- t≤0.35 时平滑开启。有机阈值 0.88 倍范德华半径和，无机阈值 min(1.95 Å, 1.05 × 硬阈值)，两者增益 0.32。Zn–O 和 Mg–O 在 1.95 和 2.00 Å 均通过且受力为零。跨刚体 hop=3、≥4 分别使用 0.76/0.18、0.85/0.32（阈值系数/增益）。按真实重原子质量作刚体投影并补偿原生坐标原点偏移。最大质心步长 {checks['delta_COM_A']:.7f} Å，转角 {checks['omega_rad']:.7f} rad。",
        f"- 共 {checks['permutations']} 个候选在松弛前锁定重原子一对一置换，最大欧氏匹配误差 {checks['max_perm_error_A']:.8f} Å。只向 RDKit 原分子副本写回坐标，逐一核验 InChIKey。没有用 Open Babel 从 PDBQT 反建拓扑。原始和松弛候选各 2,400 个，另加 600 个 Orig5，共 5,400 次终评。",
        '- 在本机 v6 根目录依次执行实验目录下的 code/gpu.sh、code/cpu.sh、code/finish.sh（用 bash 启动）。本次 CPU 阶段按已完成的复合物并行处理。单独复核配对统计可在实验目录执行 `python code/metrics.py` 和 `sha256sum -c ARTIFACTS.sha256`。','']
    return '\n'.join(lines)
