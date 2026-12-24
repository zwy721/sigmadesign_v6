"""Read the locked, scored rows only. Render all denominators and paired estimates."""
from blind_data import *
from curves import plot
import csv

def p(x):return '—' if x is None else f'{x*100:.1f}%'
def f(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def main():
    dec=locked()
    d=read('SUMMARY_M25.json')
    g=read('GATE0_M25.json')
    b=read('VAL_BAG.json')
    v=readrows(MONITOR)
    plot(v,dec,b)
    ci={(r['panel'],r['contrast'],r['metric']):r for r in csv.DictReader((R/'PAIRED_CI.csv').open())}
    def diff(panel,contrast,k,pp=False):
        r=ci[panel,contrast,k]
        a=100 if pp else 1
        return '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(float(r[m])*a for m in ['delta','lo95','hi95']))
    out=[]
    def say(t):out.append(t)
    def table(cols,rows):
        head=cols.split()
        check(all(len(line)==len(head) for line in rows),'report schema '+cols)
        say('\n'.join('| '+' | '.join(map(str,line))+' |' for line in [head,['---']*len(head),*rows]))
    sm=d['small'];iv=d['inverse']['LNR'];prev=d['M2_inverse']
    shots=d['generation']['LNR']
    ii=shots['II_NN'];best=shots['Best3_IINN']
    sm_now=sm['A3']['M25']
    chosen=dec['winner']['pep']
    n=ci['1C_A3','M25-M1','Score']['slots']
    a=sm['A']
    say('# M2.5 冻结底座双模态验证')
    say(f"**小分子**　固定 Arm2 第 14,000 步底座，选入 {b['chosen']['tag']}。纯对接命中 {round(a['M25']['hit']*90)}/90，U1 和 M1 分别为 70/90 和 62/90。A3+D2 通过 {p(sm_now['success'])}，平均 {f(sm_now['heavy'])} 个重原子，Score / Dock 为 {f(sm_now['Score'])} / {f(sm_now['Dock'])} kcal/mol。")
    say(f"**逆折叠**　LNR 贪心 AAR 从 M2 的 {p(prev['greedy'])} 变为 {p(iv['greedy'])}，配对差 {diff('2B_LNR','M25-M2','fraction/greedy:n',True)} 个百分点。困惑度从 {f(prev['perplexity'])} 变为 {f(iv['perplexity'])}，本轮关闭温度校准时为 {f(iv['raw_perplexity'])}。")
    say(f"**短肽从头生成**　II_NN 的几何口袋通过率为 {p(ii['success'])}，严格零软碰为 {p(ii['strict'])}，Score 为 {f(ii['Score'])}，IMP-Score 为 {p(ii['IMPScore'])}。无参照三选一通过 {best['passes']}/21，严格零软碰 {p(best['strict'])}，Score 为 {f(best['Score'])}，IMP-Score 为 {p(best['IMPScore'])}。原生肽 Score 为 {f(ii['NativeScore'])} kcal/mol。")
    say('两条 II_NN 口径的几何通过和零软碰通过均未刷新 M2 纪录。M2 单次为 56/63 和 53/63，按相同规则回算的 M2 三选一为 21/21 和 20/21。本轮单次为 53/63 和 49/63，三选一为 19/21 和 17/21。')
    say(f"II_NN 三选一有 10/21 个口袋的 Score 优于原生，M2 同口径回算为 7/21。两者 IMP-Score 相差 {diff('3_LNR','Best3_IINN-M2selected','IMPScore',True)} 个百分点。本轮三选一的平均 Score 和 Min 都没有胜过原生肽。")
    say('**封箱判断**　工程核验通过，建议保留为候选，暂缓以“全面追平”为由启动正式封箱。小分子纯对接 67/90，仍少于 U1 的 70/90。检验差异的区间含零也不构成等效证明。本轮未预设等效界值，30 个开发口袋和 21 个短肽口袋也已用于多轮历史比较。Official CrossDocked 100 全程保持封闭。')
    say(f"小分子 A3+D2 的配对 Score 与 Dock 相对 M1 分别变化 {diff('1C_A3','M25-M1','Score')} 和 {diff('1C_A3','M25-M1','Dock')} kcal/mol。相对 U1 分别变化 {diff('1C_A3','M25-U1','Score')} 和 {diff('1C_A3','M25-U1','Dock')} kcal/mol。能量越低越好。")
    say(f"相同生成预算下，II_NN 与 Best3_IINN 的 Score 相对 M2 变化分别为 {diff('3_LNR','II_NN-M2','Score')}、{diff('3_LNR','Best3_IINN-M2selected','Score')} kcal/mol。")
    say('## 1　选择与审计')
    say('初始化仅用 M2 的 Arm2_Balanced 第 14,000 步 EMA。B_recal 仅从 U1 热启 BagHead。编辑头重新随机初始化。冻结主干 948 个参数张量及小分子连接、编辑、修饰和短肽提议头。主干不启用 10 号边。对每个冻结模块按张量名汇总字节哈希，训练前、三卡训练后、BagHead 训练后及最终模型一致，最大差为 0。')
    say(f"小分子划分为 52,925 / 3,821 / 30，短肽训练 27,848，验证 38。复核交集为零。组装后 6 例各 3 次变换，力误差最大 {g['assembled']['max_force']:.3g}，六头最大差 {g['assembled']['max_head']:.3g}。同骨架 G/W/F 的全遮盖图、89 维几何输入、交叉注意力输入与首步输出逐位一致。")
    say('编辑头训练时，先构造统一桩再给 Mode 1 的蛋白及桩坐标加噪。σ 均匀取 0–0.30 Å。平滑 0.10，Dropout 0.25，权重衰减 0.03。5 步共 120 例内两来源等量，三档长度占 40% / 40% / 20%。3 卡 DDP 跑完 6,000 步，每 500 步比较一次 EMA，按两域等权 NLL 保留最佳点。')
    say('![验证曲线](CURVES_M25.svg)')
    table('步数 等权NLL PB-NLL PF-NLL PB贪心 PF贪心 PB采样 PF采样 PB-AUC PF-AUC PB-F1 PF-F1',
          [[r['step'],f(r['balanced'],4),*[p(r[t][k]) if k in ('sampled','greedy') else f(r[t][k],3)
              for k in ('nll','greedy','sampled','auroc','f1') for t in ('pepbench','ProtFrag')]] for r in v])
    say(f"PB 为 8 例 PepBench，PF 为 30 例 ProtFrag。保留第 {dec['step']:,} 步。先在 N→C 贪心前缀上拟合单一温度，再用同一温度比较两个顺序，按等权 NLL 择低，平局取全体贪心 AAR 较高者。锁定 {chosen['order']}，T = {chosen['T']:.4f}，突变阈值 {chosen['threshold']:.2f}。")
    table('验证解码 T 等权NLL 贪心AAR 采样AAR AUROC F1',
        [[r['order'],f(r['T'],4),f(r['balanced'],4),p(r['all38']['greedy']),p(r['all38']['sampled']),
          f(r['all38']['auroc'],3),f(r['all38']['f1'],3)] for r in [dec['before_calibration'],*dec['options']]])
    table('候选 NLL 首提可行 最终可行 首提重原子 可行袋重原子 真实重原子 绝对偏差',
           [[r['tag'],f(r['nll'],4),p(r['first_ok']),p(r['feasible']),f(r['first']),f(r['generated']),
             f(r['target']),f(r['abs_delta'])] for r in (b['native'],b['recal'])])
    say('val_select 前 128 个不同口袋，每例种子 14317。NLL 为真实袋与终止符的逐例平均交叉熵。首提可行率 ≥90% 且 NLL 不超过原配 +0.03 才可选。可行袋取最多 8 次提议中首个可行结果，优先减小平均重原子数偏差，平局取较低 NLL。')
    say('两个候选均满足约束，但没有一个同时在两项排序指标上胜出。B_recal 的 NLL 较低，却把平均可行裸核进一步缩小，绝对偏差从 2.26 增至 3.00。因此采用训练前登记的体量优先规则，保留原配头。完整分子的变化不能归因于 B_recal。')
    say('## 2　小分子 test_dev')
    table('模型 命中<2Å 中位Å 均值Å 软碰撞 E85 Score',
          [[k,p(r['hit']),f(r['median'],3),f(r['RMSD']),p(r['soft75']),f(r['E85'],3),f(r['Score'])] for k,r in a.items()])
    table('D2 模型 通过 严格 P@3 软碰撞 E85 Score Min Dock 重原子 Dock/重原子 QED SA 新颖 同袋多样性',
          [[arm,k,p(r['success']),p(r['strict']),p(r['pass3']),p(r['soft75']),f(r['E85'],3),
            *[f(r[j]) for j in ('Score','Min','Dock','heavy')],f(r['DockPerHeavy'],3),f(r['QED']),f(r['SA']),p(r['novel']),
            f(r['same_pocket_diversity'])] for arm in ('NN','A3') for k,r in sm[arm].items()])
    say('每行 90 槽，严格通过另需实际新增修饰。小分子性质和能量仅统计成功槽。重原子数从完整分子的 SMILES 复核，配体效率按逐分子 Dock 除以重原子数后取平均，越低越好。')
    table('相对基线 纯对接命中差pp A3通过差pp 配对数 A3重原子差 A3-Score差 A3-Dock差',
          [[k,diff('1A','M25-'+k,'hit',True),diff('1C_A3','M25-'+k,'success',True),ci['1C_A3','M25-'+k,'Score']['slots'],
            *[diff('1C_A3','M25-'+k,j) for j in ('heavy','Score','Dock')]] for k in ('U1','M1','M2')])
    say(f"A3+D2 通过 79/90 槽，M1 为 78/90，U1 为 75/90。M2.5 与 M1 共同通过 {n} 槽。上表能量差只用共同通过槽，可能与各模型所有成功槽均值的差不同。")
    say('## 3　短肽与环肽原生对接、全遮盖逆折叠')
    table('集合 模型 槽数 中位Å 均值Å <2Å <4Å 质心Å 朝向占比 内折Å ω° 翻转 切口Å 软碰撞 全环达标',
        [[group,k,r['n'],f(r['median']),f(r['rmsd']),p(r['hit2']),p(r['hit4']),f(r['centroid']),p(r['rotation_fraction']),
          f(r['fold']),f(r['omega']),p(r['flip']),f(r['cut']),p(r['soft']),p(r['ring_pass'])]
         for group,models in d['docking'].items() for k in ('U1','P4','P5-A','P5-B','M1','M2','M25') for r in [models[k]]])
    say('LNR 4–6 aa 和 CPSea 5–9 aa，每例 3 种子，17 步 M2_OPEN_BASE，零外力。朝向占比为去质心后扣除最优刚体对齐内部误差的均方误差份额。全环要求环上每个切口误差 <0.20 Å。冻结底座决定纯对接输出，差异不能归功于两个新头。')
    table('模型 贪心AAR 采样AAR 困惑度 位置0-NLL 其余位NLL AUROC F1',
          [[label,p(r['greedy']),p(r['sampled']),f(r['perplexity']),f(z['first']['mean_nll']),f(z['rest']['mean_nll']),f(r['auroc'],3),f(r['f1'],3)]
           for label,r in [('M1',d['M1_inverse']),('M2',prev),('M25',iv)] for z in [iv['positions'][label]]])
    say(f"LNR 共 {iv['n']} 个位置。位置 0 指 N 端；按实际解码先后，首步与后续位 NLL 为 {f(iv['rollout_first_nll'])} 和 {f(iv['rollout_rest_nll'])}。困惑度基于模型自行生成的贪心前缀，未校准对照固定顺序与前缀，仅还原 logits 尺度。相对 M2 的困惑度差为 {diff('2B_LNR','M25-M2','perplexity')}。")

    say(f"与 M2 相比，贪心恢复多 5/104 个位置，区间含零。采样恢复率下降，不能概括为所有解码策略均有改善。AUROC 变化 {diff('2B_LNR','M25-M2','auroc')}，F1 变化 {diff('2B_LNR','M25-M2','f1')}。困惑度的大部分降幅在温度缩放前已经出现。本轮同时更换了底座检查点、训练策略和推理顺序，不能将差异单独归因于某一项正则。")
    say('LNR 命中 14/63，略高于 M2 的 13/63，但中位 RMSD 从 3.80 Å 变为 3.83 Å。CPSea 的 57 槽均未命中 2 Å。底座通过了 M2 验证门槛，在这些盲测上并非所有指标同时最优。')
    say('## 4　21 个 LNR 口袋的从头生成')
    lines=[(label,k,r) for label,sub in [('M1',d['generation']['M1']),('M2',d['generation']['M2']),('M25',shots)] for k,r in sub.items()]
    table('模型 流程 n 主通过 严格 P@3 拼合 ω° 翻转 Rama 蛋白硬碰 内部硬碰 软碰撞',
        [[label,k,r['n'],*[p(r[j]) for j in ('success','strict','pass3','assembled')],f(r['omega']),
          *[p(r[j]) for j in ('flip','rama','hard_prot','hard_intra','soft')]] for label,k,r in lines])
    say('主通过 Pass_GeomPocket 要求化学有效、单连通、所有切口误差 <0.20 Å、无 Cα 翻转、无蛋白 <1.50 Å 或分子内非键 <1.60 Å 硬碰撞，并回收 ≥50% 的原生 4.5 Å 接触残基。Pass_Strict0Soft 另要求零 0.75×Bondi 蛋白软碰撞。这里使用优化前的原始坐标。P@3 表示同一口袋三次尝试至少一次通过。')
    table('模型 流程 AAR 多样性 新颖 接触回收 Score Min ΔScore ΔMin IMP-Score IMP-Min',
         [[label,k,*[p(r[j]) for j in ('aar','diversity','novel','coverage')],*[f(r[j]) for j in ('Score','Min','deltaScore','deltaMin')],p(r['IMPScore']),p(r['IMPMin'])] for label,k,r in lines])
    say(f"原生肽 Score / Min 为 {f(ii['NativeScore'])} / {f(ii['NativeMin'])} kcal/mol。差值为生成减原生，IMP 为生成能量低于原生的比例，能量均值包括几何失败但可评分的槽。Vina 1.2.5、Meeko 0.7.1，同口袋同盒子，种子 642014，Min 最多 200 步，小分子 Dock 搜索强度 8。计算代理无法证明实际结合活性。")
    say('I 先提序列，II 先扩散 Poly-Ala 再用三维逆折叠头自回归设计，NN 不加手写外力。M1 的 A3Pep 行指历史 A3，沿用原始坐标重新计算统一主口径。生成 AAR 按槽等权，序列新颖度按历史同一 28,211 条母库计算，JSON 另含本轮 27,848 条训练集口径。')
    say('两个 Best3 分别从各自三颗种子筛选，按无参照口袋命中、几何合格、最大风险、E85、切口和种子排序，选择时不可见 Vina 和参考接触。M2 的 Best3_IINN 以相同字段事后复算。三选一有额外预算，不能直接等同于单次生成。')
    table('流程 对照 通过差pp 零软碰严格差pp Score差 IMP-Score差pp',
        [[k,base,diff('3_LNR',c,'success',True),diff('3_LNR',c,'strict',True),diff('3_LNR',c,'Score'),diff('3_LNR',c,'IMPScore',True)]
         for k,base in [('II_NN','M1'),('II_NN','M2'),('II_A3Pep','M2'),('Best3_IINN','M2selected'),('Best3_IIA3Pep','M2selected')] for c in [k+'-'+base]])
    say(f"相对原生肽的配对 Score 差，II_NN 为 {diff('3_LNR','II_NN-native','Score')}，Best3_IINN 为 {diff('3_LNR','Best3_IINN-native','Score')} kcal/mol。")
    prevbest=d['generation']['M2']['Best3_IINN']
    say(f"与 M2 对应预算相比，II_NN 主通过率从 {p(d['generation']['M2']['II_NN']['success'])} 变为 {p(ii['success'])}，Best3_IINN 从 {p(prevbest['success'])} 变为 {p(best['success'])}。Best3_IINN 的平均 Score {'低于' if best['Score']<ii['NativeScore'] else '未低于'}原生肽，Min {'低于' if best['Min']<ii['NativeMin'] else '未低于'}原生肽。P@3 衡量三次内至少一次成功，三选一衡量模型实际选中的结果。")
    say('## 5　同口袋跨模态展示')
    table('口袋 模态 n 通过 软碰撞 接触回收 受体覆盖 Score Min',
        [[group,k,30,p(z['pass_rate'] if k=='SM' else z['success']),p(z['soft']),p(z['coverage']),p(z['receptor_fraction']),f(z['Score']),f(z['Min'])]
        for group,t in d['cross'].items() for k in ('SM','PEP') for z in [t[k]]])
    say('按预先固定的 10 个 LNR 和 10 个小分子口袋生成 60 对。SM 使用 C_A3_D2，PEP 使用 II_NN。小分子来源口袋无原生肽参照，三种子固定 4、5、6 aa，要求至少一半配体重原子到蛋白 <4.5 Å。接触回收按原生配体计算。两模态的通过条件不同，小分子理化指标只统计通过槽。案例按固定顺序取每组最先有两套坐标的三个不同口袋。')
    say('\n'.join(f"- [{r['file']}]({r['file']}) · [蛋白口袋]({r['protein']}) · 种子 {r['seed']}" for r in d['case_files']))
    say('## 6　复核材料')
    say('差值的方括号为整口袋聚类 Bootstrap 95% 区间，2,000 次，种子 642011。条件指标取双方均有数值的配对槽。多指标未校正，区间含零时不据此确认优劣。详见 [配对差](PAIRED_CI.csv)、[槽位](SLOTS_M25.jsonl)、[选模](DECISION_LOCK.json)、[验收](VALIDATION.json) 和 [恢复记录](RECOVERY.json)。')
    say(f"唯一推理权重为本地 `.work/best_m25_unified.pt`，SHA256 为 `{dec['sha256']}`。")
    write('REPORT_M25_POLISH_ZH.md','\n\n'.join(out).replace('；','，').replace('M25 |','M2.5 |')+'\n')
if __name__=='__main__':guard(main)
