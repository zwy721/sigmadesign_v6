"""Release commentary bound to the measured trajectories; no model selection or evaluation changes."""
from safety import TRAIN
def findings(o):
    arms=o['arms']
    cov=arms['C_Cov']
    p=cov['per_complex']
    main=cov['overall']
    m12=o['paired_comparisons']['matched_1200']
    def delta(f,key):return f['metrics'][key]['mean_delta']
    def sentence(f):
        return (f"配对 RMSD 变化 {delta(f,'rmsd_A'):+.3f} Å，ω 偏面变化 {delta(f,'omega_plane_deg'):+.2f}°，"
                f"平均逐例 Cα 翻转率变化 {100*delta(f,'flip_rate'):+.2f} 个百分点")
    def paired_details():
        a=m12['cov_at_C']
        b=m12['C_under_cov']
        return (f"固定 C 切分后加入共价项，{sentence(a)}。两臂软碰撞各 {main['soft_n']}/24，RMSD ≤2 Å 各 {main['slot_pass']}/24，"
           f"全环误差 <0.20 Å 均为 {main['ring_ok_020']}/6。固定共价项改用 C，{sentence(b)}。"
           "极小样本的平均差是描述性结果，不能解释为统计显著。")
    def diagnosis():
        six=p[TRAIN[2]]; cp=p['CP02']
        seeds=[v['rmsd_A'] for v in cov['rows'] if v['id']==TRAIN[2]]
        worst=cp['worst_ring_cut']
        positions='、'.join(f'{v:.2f}' for v in seeds)
        return (f"- **长肽折叠仍受限。** 6wmq 的三次世界 RMSD 分别为 {positions} Å。去掉整体位姿后内部中位误差仍为 {six['internal_median_A']:.2f} Å，"
          f"质心偏移中位数 {six['shift_median_A']:.2f} Å。该例贡献了主臂的 {six['flips']}/{main['flips']} 次翻转。\n"
          f"- **闭环边会漏报断口。** CP01 三次均全环达标。CP02 的指定边最差误差 {cp['closure_max_A']:.3f} Å，"
          f"全环最差 {cp['ring_max_A']:.3f} Å，位于 {' – '.join(worst['pair'])}。其最优 RMSD 为 {cp['rmsd_best_A']:.2f} Å，"
          "该种子仍有环切口超过 0.20 Å。\n"
          "- **局部手性尚未锁定。** Cα 和 Cβ 同属一个刚体时，N、羰基 C 往往仍分属相邻刚体。两端重排仍能使真实有向体积变号。局部模板无损和主链 C–N 近零漂移都不能保证手性或 ω 合格。\n"
          f"- **5gr9 对采样敏感。** 其主臂最优与中位 RMSD 分别为 {p['5gr9']['rmsd_best_A']:.2f}、{p['5gr9']['rmsd_med_A']:.2f} Å。"
          "三臂保留相同源电荷，也没有改变截断半径或扩散网格，不能据此把偏差归因于这些因素。")
    def exposure():
        fractions=[f"{100*v['clip_fraction']:.1f}%" for v in arms.values()]
        return (f"主臂的低噪样本占 {cov['low_t_examples']}/2,400。按 B_Cov、C_NoCov、C_Cov 排列，梯度裁剪触发比例分别为"
                +'、'.join(fractions)+"。裁剪等比缩放合成梯度，标定的 25% 是第 0 步低噪微批上的范数比，不能解读为每步都有四分之一的更新来自共价损失。"
                "固定噪声下，C 的四项共价损失在加入约束后均低于无约束对照。完整轨迹的翻转与闭环结果说明，这种改善没有稳定延续到扩散终点。")
    return dict(headline=headline(arms),factorial=factorial(o),paired=paired_details()+'\n\n'+exposure(),
                diagnosis=diagnosis(),conclusion=conclusion(arms))

def factorial(o):
    arms=o['arms']
    t=o['paired_comparisons']['factorial_600']
    def rms(k):return t[k]['metrics']['rmsd_A']['mean_delta']
    vals=[o['p0_summary']['after'],*[arms[k]['paired_summary_600'] for k in ('B_Cov','C_NoCov','C_Cov')]]
    counts=[a['flips'] for a in vals]
    return (f"与同为 600 步的 P0 相比，单加共价项的配对平均 RMSD 变化为 {rms('cov_at_B'):+.3f} Å，"
      f"单换 C 为 {rms('C_no_cov'):+.3f} Å，合用为 {rms('combined'):+.3f} Å。交互项 {rms('interaction'):+.3f} Å，"
      "合用时的降幅小于两个单独降幅之和。主要的均值改善出现在改变切分时。\n\n"
      f"按 B 无共价、B 加共价、C 无共价、C 加共价的顺序，78 个可判 Cα 的翻转数为 {counts[0]}、{counts[1]}、{counts[2]}、{counts[3]}。"
      "C 的手性代价在两个损失条件下都可见。四组均只有 1/2 个环肽满足所有切口 <0.20 Å。")

def headline(arms):
    t=arms['C_Cov']
    q=t['overall']
    p=t['per_complex']
    b=arms['B_Cov']['overall']
    n=arms['C_NoCov']['overall']
    qualified=[key for key,v in arms.items() if all(v['acceptance'].values())]
    verdict='三臂均未通过折叠与物理联合验收' if not qualified else '通过联合验收的臂为'+'、'.join(qualified)
    return (f"**策略 C 明显减少了单碳碎片。{verdict}。** "
            f"主臂 C_Cov 的 8 例中位 RMSD 为 **{q['median_of_medians_A']:.2f} Å**，"
            f"仅 {q['median_pass']}/8 例的三种子中位数 ≤2 Å。15 aa 的 6wmq 为 "
            f"{p[TRAIN[2]]['rmsd_med_A']:.2f} Å，14 aa 的 CP02 为 {p['CP02']['rmsd_med_A']:.2f} Å。"
            f"在 C 切分下加入共价损失后，平均 ω 偏面由 {n['omega_plane_deg']:.2f}° 降至 {q['omega_plane_deg']:.2f}°，"
            f"Cα 翻转从 {n['flips']} 次变为 {q['flips']} 次，同样使用共价损失的 B 为 {b['flips']} 次。"
            f"固定共价项从 B 改为 C 后，软碰撞从 {b['soft_n']}/24 减至 {q['soft_n']}/24。"
            "两条 C 臂都只能稳定闭合 CP01。")

def conclusion(arms):
    main=arms['C_Cov']
    a=main['overall']
    b=arms['B_Cov']['overall']
    return (f"- **切分工程绿灯。** C 通过 30 例的几何往返检查，把孤立单碳占比从 46.84% 压到 4.74%。"
            "代价是 16 个环内 Cα–Cβ 扭转并入刚体，现有词表的覆盖率下降，需要单列主链和侧链缺项。\n"
            f"- **共价项黄灯。** 在 C 上观察到 ω 改善，但没有增加全环达标数。主臂平均 ω 偏面仍为 {a['omega_plane_deg']:.2f}°，"
            f"超过 5°，手性翻转率为 {a['flip_rate']:.1%}。B_Cov 的翻转率为 {b['flip_rate']:.1%}。"
            "不能用接近零的 ΔCN 推断主链平面和手性都守恒。\n"
            "- **长肽与全环折叠红灯。** 当前证据限于训练集回放。建议保留 B 作为手性对照，"
            "优先检查相邻刚体上的 N、C 和 Cα–Cβ 的相对方向，并持续以每个环的最差断口验收。"
            "后续若要区分延长训练和改变损失的作用，应补齐 1,200 步的 B_NoCov，并重复独立训练。")
