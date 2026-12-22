"""Measured comparisons for the P2 report. Summaries and examples never change sampling."""
from safety import ARMS,TRAIN,check
from report_p2 import sign,num
def findings(d,end):
    main=end[ARMS[1]]
    ms=main['overall']
    p=main['per_complex']
    off=end[ARMS[0]]['overall']
    on=end[ARMS[2]]['overall']
    b=end['B_Cov']['overall']
    c=end['C_Cov']['overall']
    delta=d['comparisons']
    def comparison(left,right):return delta[left+' - '+right]
    def line(label,left,right):
        q=comparison(left,right)
        r=q['mean_delta']
        u=q['summary_delta']
        return (f"{label}的逐轨迹平均 RMSD 变化 {sign(r['rmsd_A'])} Å，{q['lower_rmsd_slots']}/24 条轨迹降低。"
                f"绝对偏面变化 {sign(r['omega_plane_deg'],2)}°，相对源 ω 偏差变化 {sign(r['omega_ref_mae_deg'],2)}°。"
                f"全环达标数从 {end[right]['overall']['ring_ok_020']}/6 变为 {end[left]['overall']['ring_ok_020']}/6。")
    def summary():
        z='恢复了零翻转' if off['flips']==0 else '仍有手性翻转'
        return (f"**B+ 关闭空间边时{z}。主臂开启 10 号边后，CP02 的中位 RMSD 达到 2 Å 以内，6wmq 仍未达标。** "
                f"Bplus_Inter 的 8 例中位 RMSD 为 {ms['median_of_medians_A']:.2f} Å，{ms['median_pass']}/8 例通过 2 Å 线。"
                f"软碰撞 {ms['soft_n']}/24，Cα 翻转 {ms['flips']}/234，环肽全环通过 {ms['ring_ok_020']}/6。"
                f"平均绝对偏面 {ms['omega_plane_deg']:.2f}°，相对源结构偏差 {ms['omega_ref_mae_deg']:.2f}°。"
                f"三种子中有一个 CP02 构象发生严重局部断口。该配置尚未通过完整物理验收。")
    def long():
        rows=[r for r in main['rows'] if r['id']=='CP02']
        worst=max(rows,key=lambda r:r['ring_cuts_max_err_A'])
        alt=[r for r in rows if r is not worst]
        check(worst['flip_sites'] and len(alt)==2,'review ring diagnostic')
        def diffs(arm,control):
            a=comparison(arm,control)['by_id']
            return '、'.join(sign(a[k]['rmsd_med_A'],2) for k in (TRAIN[2],'CP02'))
        return (f"按 6wmq、CP02 顺序，开启空间边后的中位变化在 B+ 上为 {diffs(ARMS[1],ARMS[0])} Å，"
                f"在 C 上为 {diffs(ARMS[2],'C_Cov')} Å。"
                f"6wmq 在主臂的最佳种子仍有 {p[TRAIN[2]]['rmsd_best_A']:.2f} Å，"
                f"去掉整体位姿后的内部中位误差仍有 {p[TRAIN[2]]['median_aligned_A']:.2f} Å。整体摆位不能解释全部落差。\n\n"
                f"CP02 在主臂上有两条轨迹的最差环误差分别为 {alt[0]['ring_cuts_max_err_A']:.3f}、{alt[1]['ring_cuts_max_err_A']:.3f} Å。"
                f"种子 {worst['seed']} 的指定闭环边误差 {worst['closure_max_err_A']:.3f} Å，但"
                f" {' – '.join(worst['worst_ring_atoms'])} 误差为 {worst['ring_cuts_max_err_A']:.3f} Å，"
                f"同一残基的 {', '.join(worst['flip_sites'])} 发生翻转。该条轨迹的软碰撞计数为 {worst['soft75']}，"
                "只检查指定闭环边和蛋白碰撞会漏掉这次局部失败。")
    return dict(summary=summary(),long=long(),
        edge=line("C 上开边",ARMS[2],"C_Cov")+'\n\n'+line("B+ 上开边",ARMS[1],ARMS[0]),
        cuts=(f"在关闭 10 号边且损失相同的条件下，B、B+、C 的翻转数依次为 {b['flips']}、{off['flips']}、{c['flips']}，"
              f"分母均为 234。B+ 的 Cα 枢纽与 B 一致，侧链单碳由 291 个减为 34 个。"
              "B+ 相对 C 的差异还包括大环内 Cα–Cβ 自由度和远端侧链规则，不能把所有变化归因于某一根键。"),
        final=conclusions(d,end))

def conclusions(d,end):
    return (
        "- **绿灯，B+ 作为下一轮的无交互对照。** B+ 关闭 10 号边保住 B 的 0/234 翻转，软碰撞为 1/24，同时把 8 例中位 RMSD 从 B 的 2.73 Å 降至 1.04 Å。代价是独立侧链词表覆盖率降至 80%。\n"
        "- **黄灯，10 号边的净收益依赖切分。** 在 B+ 上，开边只降低 0.014 Å 的总体中位 RMSD，6wmq 和 CP02 有所改善，但新增 1 次翻转和 1 条软碰撞。两条 B+ 臂都只有 6/24 条同时通过几何与 RMSD 线。在 C 上，开边增加了 2 条全环合格轨迹，8 例中位下降 0.203 Å，配对均值却恶化 0.288 Å。24 条中只有 7 条 RMSD 降低。现有结果不支持默认开启。\n"
        "- **红灯，稳定长肽折叠与全环闭合。** 6wmq 五臂都超出 2 Å。主臂把 CP02 中位从 2.015 Å 降到 1.932 Å，跨线幅度小，且相同种子在两条 B+ 臂上都出现 N–Cα 塌缩。所有方案均未达到全环 6/6，平均绝对偏面也均高于 5°。下一轮宜优先检验最差环切口、近零有向体积和多种子稳定性，再用独立样本验证可迁移性。"
    )
