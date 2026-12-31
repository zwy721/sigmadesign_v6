from safety import *
def render(doc):
    def rows(name):
        with (R/(name+'_M34.csv')).open() as f:return list(csv.DictReader(f))
    cd=rows('SUMMARY_CD100')
    pb=rows('SUMMARY_PB308')
    aci=rows('PAIRED_CI_CD100')
    bci=rows('PAIRED_CI_PB308')
    a,b=doc['part_a'],doc['part_b']
    def result(m,mode='raw'):
        return next(r for r in pb if r['scope']=='all' and r['band']=='all' and r['mode']==mode and r['method']==m)
    def contrast(m,r,mode='raw',refmode='raw'):
        z=next(q for q in bci if q['scope']=='all' and q['band']=='all' and q['metric']=='joint' and q['method']==m
               and q['reference']==r and q['mode']==mode and q['ref_mode']==refmode)
        return f"{int(z['net']):+d} 例（{float(z['delta_pp']):+.1f} 个百分点，95% CI [{float(z['lo_pp']):+.1f}, {float(z['hi_pp']):+.1f}]，p={float(z['mcnemar_exact']):.3g}）"
    out=['# '+TITLE,'','## M34 后封箱零训练推理力学消融','',
        'M32（3c6e077）保持为 V2 预注册盲测主账。本次使用已经看过结果的面板，属于探索性后封箱分析。training_steps = 0，tuning = 0，reselection = 0。仅使用原装 B-1 EMA 5000，确定性 FP32，关闭 TF32 与 autocast。','',
        '## 主要结果','',
        '- CD100 内部通过数维持 B 841、C 851。相对 m32，端到端 PB22 分别增加 27 和 32 槽。对 m25 两项区间均包含零。B 的 strict 从 646 降至 631，要求保留修饰的联合通过数增加 11 槽，区间包含零。C 的 strict 从 613 变为 616，保留修饰的联合通过数增加 28 槽（95% CI +1.1 至 +4.6 个百分点）。',
        f"- PB308 未松弛结果中，历史 B-1 为 189/307，Orig 5 Å 为 228/307。Arm1a、Arm1b、Arm2、Arm3 的联合通过数分别为 {result('Arm1a')['joint']}、{result('Arm1b')['joint']}、{result('Arm2')['joint']}、{result('Arm3')['joint']}。未松弛 Arm3 相对 B-1 新增 32 例、损失 13 例。相对 Orig 5 Å 仍低 20 例，双侧精确 p=0.0519，未达到 0.05。所有后封箱臂并列呈现，不用结果重新选模。",
        f"- 同为 PB10 无外力，N40 对 N20 的未松弛净变化为 {contrast('Base_N40_PB10','Arm1b')}。固定 40 个种子，纯排斥相对无外力为 {contrast('Arm3_pure','Base_N40_PB10')}。Arm3 相对原始 B-1 为 {contrast('Arm3','B1_G2','raw','archive')}。",
        '', '## 表 A　Official CrossDocked 100','',
        '每个口袋 10 槽。端到端要求内部成功且未松弛世界坐标 dock 22 项全部有值且为真。药化、Vina 和逐项 PB 以内部成功且相关指标可用的槽为准。ID 24 沿用原受体缺失口径。','',
        '|分层|方法|内部|strict|端到端 PB22|条件 PB22|QED|SA|Score / Min / Dock|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):return f'{float(x):.3f}' if x else 'NA'
    for x in cd:
        out.append('|'+ '|'.join([x['scope'],x['arm'],x['internal_pass'],x['strict_pass'],x['joint_n']+'/'+x['n'],fmt(x['PB22_mean']),fmt(x['QED_mean']),fmt(x['SA_mean']),' / '.join(fmt(x[k+'_mean']) for k in ['score','min','dock'])])+'|')
    bycheck=rows('PB22_PER_CHECK_CD100')
    out+=['','以下每格为内部成功槽中的失败数 / 缺项数。不同检查可在同一槽失败。分子内碰撞减少的同时，B 和 C 的蛋白最小距离失败分别增加 3 和 5 槽。','',
          '|方法|分子内碰撞|蛋白距离|非芳香环非平面性|内部能量|','|---|---:|---:|---:|---:|']
    for name in ['B_B1_A3_D2','B_B1_M33','C_B1_A3_D2','C_B1_M33']:
        t={x['check']:x for x in bycheck if x['arm']==name and x['scope']=='all'}
        out.append('|'+name+'|'+'|'.join(t[k]['failed']+' / '+t[k]['missing'] for k in ['internal_steric_clash','minimum_distance_to_protein','non-aromatic_ring_non-flatness','internal_energy'])+'|')
    out+=['','按口袋整组抽样 2,000 次，种子 642011。下表列出端到端差与百分位 95% 区间，单位为百分点。','',
          '|分层|方法|基线|新增 / 损失|差 [95% CI]|','|---|---|---|---:|---:|']
    for x in aci:
        if x['metric']=='PB22_e2e':out.append(f"|{x['scope']}|{x['arm']}|{x['reference']}|{x['gain']} / {x['loss']}|{float(x['delta']):+.2f} [{float(x['lo']):+.2f}, {float(x['hi']):+.2f}]|")
    out+=['',f"新增原子碰撞剩余 {a['remaining_added_clash_slots']} 槽，单步平移、旋转上界最大值为 {a['dT_bound_A']:.6f} Å、{a['dR_bound_rad']:.6f} rad，分子内力和最大残差 {a['residual']:.3g}。PB22 缺项复核 {a.get('pb22_missing_rechecks',0)} 槽，缺项一律不通过。",'',
          '## 表 B　PB308 晶体盲对接','',
          'Arm0 保留 m32 PB5 原符号，另列单调 PB5。Arm1a、1b 分别用 PB7、PB10。Arm2 与 Arm3 各取 20、40 个种子，默认 PB10，另列 PB7。pure 仅使用排斥池，保护臂仅在最大合规率严格下降时回退至同规模 base。每个复合物的两轨选择先密封，再读参考配体。','']
    out+=['未松弛主表中，PB10 相对 PB7 在同池同规模下没有改变任何一例的联合通过状态。Arm3 的有机辅因子失败由 Arm0 的 28 例降至 7 例，无机失败由 3 例降至 0 例。Arm3 的回退改变了 3 例选择，联合通过数不变。','',
          '有效为 27 项都通过，命中为对称 RMSD 严格低于 2 Å，联合要求两者同时成立。辅因子失败指相应距离或体积检查至少一项未通过。两类失败可重叠。严格子集排除 U1 重叠，原受体子集排除 4 例 Vinardo 兼容处理。','']
    for mode,title in [('raw','B1　未松弛 Raw 主表'),('min','B2　Vinardo --local_only 局域松弛诊断')]:
        out+=['### '+title,'','|方法|联合 /307|严格 /291|原受体 /303|原受体严格 /287|1–3 / 4–6 / 7+|有效|命中|中位 RMSD|有机 / 无机失败|Oracle 命中 / 联合|回退|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for x in pb:
            if x['scope']!='all' or x['band']!='all' or x['mode'] not in ([mode,'archive'] if mode=='raw' else [mode]):continue
            m=x['method']
            def count(scope='all',band='all'):
                return next(r['joint'] for r in pb if (r['method'],r['mode'],r['band'],r['scope'])==(m,x['mode'],band,scope))
            out.append('|'+ '|'.join([m,x['joint'],count('strict_no_U1'),count('unmodified_rec'),count('unmodified_rec_strict'),
                   ' / '.join(count(band=t) for t in ['1-3','4-6','7+']),x['valid_27'],x['hit'],fmt(x['median_rmsd_A']),
                   x['organic_fail']+' / '+x['inorganic_fail'],x['oracle_hit']+' / '+x['oracle_joint'],x['fallback']])+'|')
        out+=['',f"该轨内 Arm2 对 Arm1b 为 {contrast('Arm2','Arm1b',mode,mode)}。Arm3 对 Arm2 为 {contrast('Arm3','Arm2',mode,mode)}。Arm3 的 Oracle 联合上限与盲选相差 {int(result('Arm3',mode)['oracle_joint'])-int(result('Arm3',mode)['joint'])} 例。"]
        if mode=='min':out+=['',f"相对自身未松弛臂，Arm3 的局部松弛与重排合计变化为 {contrast('Arm3','Arm3','min','raw')}。"]
        out+=['','|方法|相对 m32 B-1 的百分点差 [95% CI]，p|相对 Orig 5 Å 的百分点差 [95% CI]，p|','|---|---:|---:|']
        for m in dict.fromkeys(x['method'] for x in pb if x['mode']==mode):
            cells=[m]
            for refname in ['B1_G2','Orig_G1']:
                x=next(z for z in bci if (z['mode'],z['method'],z['scope'],z['band'],z['metric'],z['reference'])==(mode,m,'all','all','joint',refname))
                cells.append(f"{float(x['delta_pp']):+.1f} [{float(x['lo_pp']):+.1f}, {float(x['hi_pp']):+.1f}]，{float(x['mcnemar_exact']):.3g}")
            out.append('|'+'|'.join(cells)+'|')
        out.append('')
    out+=[f"原始和松弛各 24,560 个候选均计算对称 RMSD。所有 Top-1 和 RMSD < 2 Å 的候选覆盖完整 27 项。基线复用 6,140 条已校验记录。非命中候选不可能联合通过，故此剪枝不改变两个 Oracle。终评任务累计 {b['evaluation_job_seconds']:.1f} 进程秒，首个密封至最后终评 {b['wall_seconds_seal_to_last_eval']:.1f} 秒。",'',
          f"四例受体仅在 Vinardo 格式剔除不支持原子。PB 始终使用未删减受体。24,560 个重原子双射最大误差 {b['max_perm_error']:.8f} Å，InChIKey 全部一致。局部优化发生网格越界后仅对受影响候选追加 --force_even_voxels 重试，共 {b['autobox_even_voxel_retries']} 个。基线沿用 m32 锁定 PDBQT，避免重复加氢导致分数漂移。",'',
          '各子集分层和完整逐项表见 CSV。按复合物配对抽样 2,000 次，种子 642011，p 值为双侧精确 McNemar 检验，未做多重比较校正。区间含零或检验未显著时不主张有稳定增益。松弛后重新盲选，诊断数字不并入主表。','']
    out.extend(['## 续跑与数值复核','',
        f"两种 CD 模式各独立回放 10 个 MAIN 终态，另复算 10 例晶体对接。盲进程通过 Linux Landlock 读取拦截测试。密封后在独立进程核验全部配对先验，输入构象的最小世界坐标 RMSD 为 {b['min_initial_A']:.4f} Å。实际 t=1 随机先验 RMSD 中位数为 {b['stationary']['median_A']:.4f} Å，最低 {b['stationary']['minimum_A']:.4f} Å，其中 {b['stationary']['below_2A']}/12,280 低于 2 Å。全部高于 0.1 Å 的非复制检查线，不能声称每个先验都在 2 Å 以外。快速对称 RMSD 使用与完整 redock 相同的单构象读取和 check_radicals 分子清理，并与 6,140 条历史记录、所有新跑完整评测的候选核对。",'',
        f"CD 新分子采用 m32 对应的训练身份与骨架并集。固定袋和自提袋使用 m33c 的单次后缀路由。A 部分只有一个额外的 Meeko 电荷失败，另有 20 条因 ID 24 无受体而缺失 Vina。PB 的 40 步中有 25 步进入排斥窗，最大质心步长 {b['delta_COM_A']:.7f} Å、转角 {b['omega_rad']:.7f} rad，批内分子内力和最大 FP32 残差 {b['intra_residual']:.3g}，沿用 m33b 的 1e-4 检查。",'',
        f"CUDA 对个别 3×3 惯量矩阵求特征值未收敛。仅对报错矩阵用 CPU FP32、相同 Hermitian 伪逆和 rtol=1e-5 重算，共 {b['fp32_pinv_fallback']['affected_matrices']} 次。其他矩阵保留原批次位置。未改增益、模型和限幅。",'',
        f"局部搜索后完整 InChIKey 不一致时，若原始三位小数 PDBQT 已使立体识别改变，则局部搜索输入恢复原 SDF 的坐标精度。否则在保留原子记录和活动键的前提下改用立体中心作为扭转树根并核对原位分数。两类恢复均重新验证双射和写回后的完整 InChIKey。原位主表不变。共 {b.get('identity_recovery',0)} 条采用此恢复，详情见 FINAL_CHECKS.json。未使用 RMSD、参考配体或终评分数决定重试。网格或身份恢复候选中有 {b['recovered_top1']} 条被选为松弛 Top-1。",''])
    out.extend(['## 复核入口','',
        '在具有本机锁定缓存的全新工作目录中，使用 bash code/reproduce.sh 复现。仅核对公开结果时，运行 sha256sum -c ARTIFACTS.sha256 和 python code/statistics34.py。SLOTS_CD100_M34.csv 含 2,000 个新槽与 5,000 条历史对照。PER_COMPLEX_PB308_M34.csv 以 mode 区分 archive、raw 和 min。',''])
    return '\n'.join(out)
