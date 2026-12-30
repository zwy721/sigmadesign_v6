"""Generate the public Chinese summary from the audited ledgers."""
from tables_c import FOCUS,PAIRS,ENERGY

def render(tables,rows,gate,checks):
    s=tables['SUMMARY_M33C']
    ci={(v['comparison'],v['metric']):v for v in tables['PAIRED_CI_M33C']}
    def stat(a,b,key='e2e_PB22'):return ci[f'C{a} vs C{b}',key]
    def interval(a,b,key='e2e_PB22',digits=1):
        v=stat(a,b,key)
        if v['delta'] is None:return 'NA'
        return f"{v['delta']:+.{digits}f} [{v['ci95_low']:+.{digits}f}, {v['ci95_high']:+.{digits}f}]"
    def counts(a,b):
        v=stat(a,b)
        return f"新增 {v['gain_slots']}、损失 {v['loss_slots']}，净 {v['net_slots']:+d} 槽"
    def pct(x):return f'{100*x:.1f}%' if x is not None else 'NA'
    def cell(x,key):return f"{x[key+'_failed_success']} / {x[key+'_missing_success']}"
    def energies(x):return ' / '.join(f"{x[k+'_mean']:.3f}" for k in ENERGY)
    def energy_change(a,b):return ' / '.join(f"{stat(a,b,k+'_common')['delta']:+.3f}" for k in ENERGY)
    def decision(a,b):
        v=stat(a,b)
        if v['ci95_low']<=0<=v['ci95_high']:return '区间含零'
        return '区间高于零' if v['delta']>0 else '区间低于零'
    best=max(q['e2e_PB22'] for q in s[2:])
    names='、'.join(q['arm'] for q in s[2:] if q['e2e_PB22']==best)
    def size_pass(a,lo,hi):
        part=[r for r in rows if r['arm']==f'C{a}' and lo<=r['k']<=hi]
        return f"{sum(r['success'] for r in part)}/{len(part)}"
    common=stat(3,2,FOCUS[2]+'_fail_common')
    lines=['# M33c｜自提袋、单次 W 与编辑回滚消融','',
        f"**在这 30 个开发口袋上，优先保留 C2。** 三个防撞臂中，{names} 的端到端 PB22 通过数最高（{best}/90）。C2 只需一套 B-1 权重。相对原生 C1，端到端{counts(2,1)}，通过率差为 {interval(2,1)} 个百分点，95% 区间含零。这次消融只能支持小幅改善的观察，不能确认稳定增益。",
        '',
        f"- **防撞机制。** C2 与 C1 共用初始袋和主轨。新增原子触发几何碰撞的槽数从 {s[1]['added_conflict']} 降到 {s[2]['added_conflict']}，内部成功槽的分子内碰撞失败从 {s[1][FOCUS[0]+'_failed_success']} 降到 {s[2][FOCUS[0]+'_failed_success']}。strict 且 PB22 净变化为 {stat(2,1,'strict_PB22')['net_slots']:+d} 槽。两臂非芳香环检查的失败数相同。",
        f"- **C3 的代价在组装阶段。** 相对 C2，C3 内部通过少 {s[2]['internal_pass']-s[3]['internal_pass']} 槽，端到端{counts(3,2)}，差值 {interval(3,2)} 个百分点。条件 PB22 虽升至 {pct(s[3]['cond_PB22'])}，分母却从 {s[2]['internal_pass']} 缩至 {s[3]['internal_pass']}。方向失败从 {s[2]['bad_direction']} 升至 {s[3]['bad_direction']}，逃逸从 {s[2]['escaped']} 升至 {s[3]['escaped']}，两项可重叠。",
        f"- **换头未恢复 SA。** C3 的 SA 均值为 {s[3]['SA_mean']:.3f}，C0 为 {s[0]['SA_mean']:.3f}，C2 为 {s[2]['SA_mean']:.3f}。C3 对 C2 的条件均值差为 {interval(3,2,'SA',3)}，未见明确改善。非芳香环检查失败率下降，差值 {interval(3,2,FOCUS[2]+'_fail_cond')} 个百分点。只看双方共同成功的 {common['n_common']} 槽，差值为 {interval(3,2,FOCUS[2]+'_fail_common')} 个百分点，区间触及零。检查通过也可能源于没有需要检查的环。",
        f"- **同一个 BagHead 对主干表征敏感。** C3 与 C4 的 M2.5 BagHead 逐比特相同，90 个初始袋中完全相同的有 {s[3]['same_bag_C0']} 个。平均片段数为 {s[3]['mean_k']:.2f} 和 {s[4]['mean_k']:.2f}。C4 对 C3 的端到端结果为{counts(4,3)}，差值 {interval(4,3)} 个百分点，{decision(4,3)}。仅换回 BagHead 无法复现 M2.5 的提袋行为。",
        f"- **C4 的取舍。** 相对 C2，C4 的端到端结果为{counts(4,2)}，差值 {interval(4,2)} 个百分点。共同成功的 {stat(4,2,'SA_common')['n_common']} 槽上，C4 的 QED 变化为 {interval(4,2,'QED_common',3)}，SA 变化为 {interval(4,2,'SA_common',3)}。C4 的骨架新颖率较高，但需要两套主干，未观察到端到端优势。以上区间均未做多重比较校正。",
        '', '## 通过数与修饰','',
        '每臂 90 槽。C0 为 M2.5，C1 为 B-1，均用原生 A3 与 D2。C2 为原装 B-1 加防撞，C3 只换回 M2.5 BagHead，C4 使用 C0 的袋和 B-1 的后续链路。后三臂共享单次 W 路由、DecorIntra 和编辑回滚保护。','',
        '|臂|提袋成功|平均 k|k≥7|内部通过|strict|均增重原子|条件 PB22|端到端 PB22|strict 且 PB22|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for q in s:
        lines.append(f"|{q['arm']}|{q['proposal_success']}|{q['mean_k']:.3f}|{q['k_7_10']}|{q['internal_pass']}|{q['strict_pass']}|{q['mean_added']:.3f}|{pct(q['cond_PB22'])}|{q['e2e_PB22']} ({pct(q['e2e_PB22_rate'])})|{q['strict_PB22']}|")
    lines+=['','strict 要求内部通过且至少挂一个修饰重原子。条件 PB22 的分母是内部通过槽数，端到端和 strict 且 PB22 均以 90 为分母。平均新增数使用全部槽。','',
        '### 按初始袋片段数查看组装','',
        '各格为内部通过槽数 / 对应片段数的总槽数。片段数由各臂自行提出，不同臂同一列的口袋组成也会变化，分层仅用于诊断。','',
        '|臂|2–3|4–6|7–10|','|---|---:|---:|---:|',
        *[f"|C{a}|{size_pass(a,2,3)}|{size_pass(a,4,6)}|{size_pass(a,7,10)}|" for a in range(5)],'',
        '## 物理检查与编辑','',
        '下列 PB 项仅统计内部通过槽，单元格为失败 / 缺值。未生成分子与已生成但缺项在逐项表中分别列出。','',
        '|臂|分子内碰撞|蛋白最小距离|非芳香环非平面性|内部能量|escaped|bad_direction|新增原子碰撞槽|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in s:
        lines.append(f"|{q['arm']}|"+'|'.join(cell(q,k) for k in FOCUS)+f"|{q['escaped']}|{q['bad_direction']}|{q['added_conflict']}|")
    lines+=['','|臂|主生成 W 原生 / 分级|主生成 W 救回|风险达阈值|实际替换|编辑接受|编辑救回|碰撞否决|回放 W 原生 / 分级|回放不连通|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for q in s:
        lines.append(f"|{q['arm']}|{q['common_native_W']} / {q['common_split_W']}|{q['common_W_rescued']}|{q['editor_trigger']}|{q['editor_attempt']}|{q['editor_accepted']}|{q['editor_rescued']}|{q['rollback_clash_veto']}|{q['edit_native_W']} / {q['edit_split_W']}|{q['edit_ineligible']}|")
    lines+=['','编辑风险达到 0.79 触发候选搜索，有可行且概率更高的片段才替换重跑。编辑救回指替换前失败、接受后成功。碰撞否决只统计原生回滚会接受而新增硬碰撞保护拒绝的替换。C2 第 72 槽的替换前后均内部通过，但裸核硬碰撞对从 2 升至 3，因此保留原分子。','',
            '## 药化与亲和力','',
            '均值和新颖率按内部通过且指标有值的槽计算。SA 越低越好，SA_norm = (10 − SA)/9。Vina 单位为 kcal/mol。汇总 CSV 同时给出各项样本量和全体可评测分子的均值。','',
            '|臂|SA|SA_norm|QED|重原子数|Score / Min / Dock|分子新颖率|骨架新颖率|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for q in s:
        lines.append(f"|{q['arm']}|{q['SA_mean']:.3f}|{q['SA_norm_mean']:.3f}|{q['QED_mean']:.3f}|{q['heavy_mean']:.2f}|{energies(q)}|{pct(q['novel_mean'])}|{pct(q['scaffold_novel_mean'])}|")
    lines+=['','## 配对变化与不确定性','',
            '按口袋哈希排序，抽取 30 个口袋区组，每组保留全部种子和各臂，重复 2,000 次，种子 642011。区间为配对差分布的 2.5% 和 97.5% 分位数。通过率差用百分点，内部与 strict 差用槽数。下表 SA、Vina 差限定双方内部通过且均有值的配对槽，对应 CSV 中的 _common。','',
            '|前者减后者|端到端 得 / 失|净槽|端到端差 [95% CI]|内部 Δ|strict Δ|共同成功 n|SA Δ [95% CI]|Score / Min / Dock Δ|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,b in PAIRS:
        z=stat(a,b)
        lines.append(f"|C{a}−C{b}|{z['gain_slots']} / {z['loss_slots']}|{z['net_slots']:+d}|{interval(a,b)}|{stat(a,b,'internal_pass')['net_slots']:+d}|{stat(a,b,'strict_pass')['net_slots']:+d}|{stat(a,b,'SA_common')['n_common']}|{interval(a,b,'SA_common',3)}|{energy_change(a,b)}|")
    lines+=['','## 复核口径','',
            f"- D1 做整文件哈希校验，仅解析 slot、pocket、seed。未解码固定袋或使用参考配体。C0 的 90 个提袋、初终态及分子输出与 m28 对应的 m25 历史记录一致。C2 共享 {checks['C2_main_reused']} 条 C1 主轨。C4 全部复用 C0 的初始袋，其中 {checks['C4_unchanged_full_branch_reuse']} 槽与 C2 或 C3 袋相同，复用同权重、同协议的后续分支。",
            f"- C3 的 B-1 主干有 {gate['models']['3']['backbone_parameters']:,} 个参数，含全部头共 {gate['models']['3']['parameters']:,} 个参数。替换 {gate['models']['3']['bag_tensors']} 个 BagHead 张量后，其他 {gate['models']['3']['non_bag_tensors']:,} 个状态张量逐比特一致，已导出至本机 .work/C3_B1_M25BagHead.pt 并通过严格重载。依照指定行为在 B-1 主干前向钩子中将 is_anchor 清零，未访问 m32 目录。无训练、无重选模，单张 80GB A100 确定性 FP32，关闭 TF32 和 autocast，6 项拦截测试通过。",
            '- D2 第 30 槽单独从先验起跑，MAIN 失败后一次原生 W 救回，未访问旧轨迹。五臂统计不含此槽。主生成 17 步，编辑从第 6 步重跑。可进入 W 的失败裸核用原生 A3，成功裸核在有软重叠或编辑重跑时用分级 W，二者只选一条。按成功、硬碰撞对数、软能量依次择优。原生 W 要求连通才能锁边，不连通的编辑直接判失败并回滚。本次所有实际替换均完成 11 步主轨和 9 步 W。',
            f"- 按口袋与世界坐标分子哈希去重，共 {checks['unique_pocket_world']} 个结构键。原始未松弛坐标按 m33 的 SDF 协议送入 PoseBusters 0.6.5 dock，22 项全部有值且为真才通过。Vina 1.2.5、Meeko 0.7.1，种子 642014，使用 m28 锁定受体及盒子。新颖度相对 m25 锁定训练库的 52,925 条记录，连接层 InChIKey 前 14 位共 5,116 种，去立体 Murcko 骨架共 3,987 种。空骨架按一种计算。结果仅适用于该开发面板及该参照库。",
            '- 第 220 槽的 C0 与 C4 都缺内部能量值。保留原单线程结果并用 24 个 RDKit 线程独立复核，输入 SDF 哈希和 22 项结果全部一致。C4 第 228 槽同样缺内部能量值，三条记录都按 PB22 未通过处理。',
            '- 在具备本机依赖的 v6 根目录依次用 bash 执行实验目录的 code/gpu.sh、code/score.sh、code/finish.sh。本次在 Gate-0 通过后并行运行 CPU 评分。复现生成时使用空的 .work 目录并保留原有结果备份。公开表可在实验目录用 `python code/tables_c.py` 和 `sha256sum -c ARTIFACTS.sha256` 复核。','']
    return '\n'.join(lines)
