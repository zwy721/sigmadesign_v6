"""Render the Chinese report from the frozen summary, with matched CIs."""
import safety as s
from safety import *
import csv
from curves import plot
from blind_data import locked

def f(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def p(x):return '—' if x is None else f'{x*100:.1f}%'
def main():
    lock=locked()
    d=read('SUMMARY_M1.json')
    c=read('CONFIG.json')
    gate=read('GATE0_M1.json')
    curves=[json.loads(x) for x in MONITOR.read_text().splitlines()]
    plot()
    ci={(r['panel'],r['contrast'],r['metric']):r for r in csv.DictReader((R/'PAIRED_CI.csv').open())}
    def diff(panel,kind,k,pp=False):
        r=ci.get((panel,kind,k))
        if not r:return '—'
        a=100 if pp else 1
        v=f(float(r['delta'])*a,2 if pp else 3)
        if not r['lo95']:return v
        return v+' ['+f(a*float(r['lo95']))+', '+f(a*float(r['hi95']))+']'
    text=[]
    def say(x=''):text.append(x+'\n')
    def table(header,rows):
        say('| '+' | '.join(header.split())+' |')
        say('|'+'---|'*len(header.split()))
        for vals in rows:
            check(len(vals)==len(header.split()),'table fields '+header)
            say('| '+' | '.join(map(str,vals))+' |')
        say()
    sm=d['small']
    dock=d['docking']
    a=sm['A']['M1'];b=sm['A']['U1']
    m=sm['A3']['M1'];u=sm['A3']['U1']
    r=dock['LNR']['M1'];i=d['inverse']['LNR']
    w=lock['winner']
    say('# M1 单权重跨模态盲测')
    say()
    if d['SM_fallback']:say('**未通过小分子防遗忘门槛。** 全部联合训练 EMA 均未同时达标，下文采用满足手性上限的最小超限点作降级诊断。')
    else:say(f"**小分子通过三项验证门槛。** 入选的是联合训练第 {w['joint_step']:,} 步 EMA。")
    say(f"在 30 个未参与选模的小分子口袋上，U1 到 M1 的 2 Å 命中率由 {p(b['hit'])} 变为 {p(a['hit'])}，中位 RMSD 由 {f(b['median'],3)} 变为 {f(a['median'],3)} Å。A3+D2 从头生成通过率由 {p(u['success'])} 变为 {p(m['success'])}，严格通过率由 {p(u['strict'])} 变为 {p(m['strict'])}。通过率差为 {diff('1C_A3','M1-U1','success',True)} 个百分点。")
    say()
    say(f"**小分子生成通过率保持，纯对接命中率下降。** 同口袋配对后，2 Å 命中率差为 {diff('1A','M1-U1','hit',True)} 个百分点。区间整体低于零，不能据验证门槛或中位 RMSD 接近就认定零遗忘。A3+D2 生成通过率差的区间包含零，尚无明确增益。")
    say()
    say(f"**未见短肽。** LNR 的 21 个复合物共 63 槽，世界 RMSD 中位数为 {f(r['median'])} Å，2 Å 命中 {p(r['hit2'])}。全遮盖晶体骨架逆折叠的贪心 AAR 为 {p(i['greedy'])}，采样 AAR 为 {p(i['sampled'])}，困惑度 {f(i['perplexity'])}。")
    say()
    say(f"相对 U1 的 LNR 配对中位数差为 {diff('2A_LNR','M1-U1','median/rmsd')} Å，P5-B 的中位数为 {f(dock['LNR']['P5-B']['median'])} Å。M1 有一定短肽迁移能力。相对肽专用 P5-B 的中位数差为 {diff('2A_LNR','M1-P5-B','median/rmsd')} Å，点估计较差，区间含零。")
    say()
    say('**短肽从头生成。** 表中汇总 LNR 的 A3 分支。拼合要求全部切口误差小于 0.20 Å。IMP 按生成值严格低于同盒原生值计算。')
    table('路线 原始通过 拼合 AAR 软碰撞 Score Min IMP-Score IMP-Min',
          [[k,p(v['success']),p(v['assembled']),p(v['aar']),p(v['soft']),f(v['Score']),f(v['Min']),p(v['IMPScore']),p(v['IMPMin'])]
           for k,v in d['generation']['LNR'].items() if k.endswith('_A3')])
    say('两条流水线都能输出可解析的序列和结构，但 LNR 的 A3 分支每条路线 63 槽中只有 5–6 槽满足全部原始几何和留存条件。P-II 的切口拼合率较高，蛋白软碰撞较少，仍有内部硬碰撞。单凭可解析性或低碰撞率无法判断生成成功。')
    say()
    say('通过率受 4 Å 留存条件影响最大。两条 A3 路线只有 15.9% 和 19.0% 的槽满足该条件，但均能回收约 84% 的原生接触残基。该指标使用截取口袋的全部蛋白重原子均值作为中心，浅表口袋中它可能偏离结合位置。低留存不能单独证明肽脱离口袋。两条路线的平均 Score、Min 均弱于原生肽。')
    say()
    say('Vina 是计算代理。局部优化可大幅改变能量，低 Min 无法证明原始几何合格或实验结合。两条流水线使用同一权重、同口袋、同种子和相同目标长度。')
    say()
    say('## 1　隔离与选模')
    say()
    say('U1 的训练、验证和开发集分别有 52,925、3,821 和 30 个条目。复核了 GEOM 白名单及小分子五项标识。全程拦截 Official 100。P5 库的 28,211 条中有 30 条 P4 短肽验证样本，另有 333 条较长 ProtFrag 样本与验证集共享 PDB ID。按隔离约束排除这 363 条，三档实际训练数为 1,176、12,332、14,340，合计 27,848。PDB ID、10 Å 口袋哈希、原序列及母体序列均与外部清单及验证集零交集。CPSea 使用 AF 标识，缺少四位 PDB ID。序列新颖度同时核对 28,211 条原库和实际训练池。')
    say()
    say(f"Step‑0 对 U1 复现误差为 {max(max(t['step0'].values()) for t in gate['transforms'][:3]):.2g}。18 次刚体变换的最大力误差 {gate['max_force']:.3g}，六头最大误差 {gate['max_head']:.3g}。全遮盖 Gly、Trp、Phe 输入逐位一致。5 条正式考卷外的 LNR 序列配训练口袋完成全流程冒烟。最重肽图与最大片段数小分子压力测试峰值 {f(gate['stress']['peak_GiB'])} GiB。共价损失系数 {f(c['calibration']['alpha'],6)}，相对原生位姿梯度 RMS 比 25%。")
    say()
    say('GPU 3 训练在总步数 11,250 附近中断，从第 11,200 步完整断点恢复优化器与 EMA，重算末尾约 50 步。训练采用非确定性 TF32，重放不保证逐位相同。盲测按槽位拆成三份，主批使用 GPU 0、3、4。补跑仅处理未完成的槽。')
    say()
    say('前 3,000 步仅训练两个短肽头。后 10,000 步每步各模态 12 例，主干与六个头解冻，提议头输入截断梯度。训练开启 TF32，验证和测试用确定性 FP32。短肽姿态用 P2 B+ 切分，禁用第 10 号空间边。')
    say()
    table('总步数 位姿比 轨迹比 三头比 肽中位Å 逆折叠CE Cα翻转 分数 合格',
        [[z['step'],*[f(z['ratios'][k],4) for k in ['pose','trajectory','heads']],f(z['pep']['median'],3),
          f(z['pep']['inv_ce'],3),p(z['pep']['flip']),f(z['score'],4) if z['joint_step'] else '—',
          '入选' if z['step']==w['step'] else '是' if z['eligible'] else '否' if z['joint_step'] else '基线'] for z in curves])
    say('小分子 128 例 pose、32 轨迹、连接/编辑/修饰相对损失均值各须 ≤1.05，短肽 38 例 Cα 翻转须 ≤1%。综合分等权平均相对初始的肽中位 RMSD 与相对热身末的全遮盖交叉熵，越低越好。')
    say()
    say('![验证曲线](CURVES_M1.svg)')
    say()
    say('## 2　小分子 test_dev')
    say()
    table('模型 槽数 2Å命中 中位Å 平均Å 软碰撞 E85 Score',
        [[k,90,p(q['hit']),f(q['median'],3),f(q['RMSD']),p(q['soft75']),f(q['E85'],3),f(q['Score'])] for k,q in sm['A'].items()])
    say('1A 采用 17 步纯对接。M1 − U1 的配对 95% 区间如下。')
    say()
    table('2Å命中差（百分点） 中位RMSD差（Å） 软碰撞差（百分点）',
        [[diff('1A','M1-U1','hit',True),diff('1A','M1-U1','median/RMSD'),diff('1A','M1-U1','soft75',True)]])
    table('D2分支 模型 通过 严格 P@3 软碰撞 E85 Score Min Dock QED SA 新颖度 多样性 同口袋多样性',
        [[k,t,*[p(q[z]) for z in ['success','strict','pass3','soft75']],*[f(q[z]) for z in ['E85','Score','Min','Dock','QED','SA']],
          p(q['novel']),f(q['diversity'],3),f(q['same_pocket_diversity'],3)] for k in ['NN','A3'] for t,q in sm[k].items()])
    say('1C 每臂 90 槽均计入分母。严格通过要求至少一个新增取代基。性状、碰撞和能量在通过槽计算。新颖度按训练集 InChIKey14，多样性为 Morgan 半径 2、2048 位指纹的平均 Tanimoto 距离。U1 复用哈希校验的逐槽归档。')
    say()
    say('## 3　原生肽对接与晶体骨架逆折叠')
    say()
    table('集合 模型 槽数 中位Å 均值Å <2Å <4Å 质心Å 朝向占比 内折Å ω° Δω° 翻转 切口Å 软碰撞 全环通过',
        [[g,k,v['n'],f(v['median']),f(v['rmsd']),p(v['hit2']),p(v['hit4']),f(v['centroid']),p(v['rotation_fraction']),
          f(v['fold']),f(v['omega']),f(v['drift']),p(v['flip']),f(v['cut']),p(v['soft']),p(v['ring_pass'])]
         for g,sub in dock.items() for k in ['U1','P4','P5-A','P5-B','M1'] if (v:=sub[k])['n']])
    say('每例 3 颗固定种子。朝向占比为中心化误差平方减去 Kabsch 内折误差平方后的均值，占世界均方误差的比例。ω 为绝对偏面，Δω 为到来源角度的圆周差，切口为逐槽最大误差的均值。CPSea 5–9 aa 全环通过要求所有环内切口误差 <0.20 Å。P4 与 P5 对照沿用 P5 同种子归档。')
    say()
    table('全遮盖 残基数 贪心AAR 采样AAR 均匀随机 训练词频采样 最高频常数 困惑度 AUROC F1',
        [[g,q['n'],p(q['greedy']),p(q['sampled']),p(q['random']),p(q['freq']),q['top']+' '+p(q['most']),
           f(q['perplexity']),f(q['auroc'],3),f(q['f1'],3)] for g,q in d['inverse'].items()])
    say(f"采样温度 0.7、top-p 0.90。坏突变检测将定点突变及带噪真肽共同纳入，阈值 {f(i['threshold'])} 来自验证集 F1。PepBench 留出 4–6 aa 共 {dock['PepBench']['M1']['n']//3} 例，单例结果仅作描述。")
    say()
    say('## 4　空白口袋生成短肽')
    say()
    say('P-I 从受体图提议序列，再扩散 17 步。最高风险位点超过阈值且存在更高概率替换时，从第 6 步回拨 11 步，仅接受有效且物理指标与风险不退化、有改善的候选。P-II 先扩散等长 Poly-Ala 骨架，再设计序列、嫁接侧链并回拨。NN 全程无外力，肽 A3 在最后 9 步加入 0.90×Bondi 蛋白排斥，沿用 v6-6a M 档强度与力上限。')
    say()
    allrows=[(g,k,v) for g,t in d['generation'].items() for k,v in t.items()]
    table('数据 路线 槽数 有效 单连通 切口Å 拼合 ω° 翻转 Rama 蛋白硬碰 内部硬碰 软碰撞 E85 原始通过 编辑接受/尝试',
        [[g,k,v['n'],p(v['valid']),p(v['connected']),f(v['cut'],3),p(v['assembled']),f(v['omega']),p(v['flip']),p(v['rama']),
          p(v['hard_prot']),p(v['hard_intra']),p(v['soft']),f(v['E85']),p(v['success']),
          str(v['accepted'])+'/'+str(v['attempted']) if k.startswith('I_') else '—'] for g,k,v in allrows])
    say('原始坐标在任何 Vina 松弛前封存。ETKDG/MMFF 仅用于起始局部模板。共价误差相对独立理想模板，内部硬碰为拓扑距离至少 3 键且距离 <1.60 Å，蛋白硬碰 <1.50 Å，软碰为任一对 <0.75×Bondi。Rama 统计 mmtbx 残基分类下内部位点的允许及偏好区。综合原始通过要求化学有效、单连通、全切口 <0.20 Å、零硬碰撞、零 Cα 翻转且距口袋中心 <4 Å。')
    say()
    table('数据 路线 质心距Å 留存 接触回收 AAR 多样性 全库新颖 训练池新颖',
        [[g,k,f(v['center']),*[p(v[h]) for h in ('inside','coverage','aar','diversity','novel','train_novel')]] for g,k,v in allrows])
    say(f"在 LNR 的 A3 分支，P-II 减 P-I 的原始通过率差为 {diff('3_LNR','II_A3-I_A3','success',True)} 个百分点，完整拼合率差为 {diff('3_LNR','II_A3-I_A3','assembled',True)} 个百分点。")
    say()
    say('口袋中心为受体口袋重原子均值。接触回收按 4.5 Å 的原生接触残基集合计算。AAR 为同长度逐位一致率的槽均值，同口袋多样性为 1 减两两序列一致率。')
    say()
    table('数据 路线 配对数 Score 原生Score ΔScore IMP-Score Min 原生Min ΔMin IMP-Min',
        [[g,k,v['available'],f(v['Score']),f(v['NativeScore']),f(v['deltaScore']),p(v['IMPScore']),
          f(v['Min']),f(v['NativeMin']),f(v['deltaMin']),p(v['IMPMin'])] for g,k,v in allrows])
    say('Meeko 0.7.1 与 Vina 1.2.5 共用同口袋盒子及受体，种子 642014，间距 0.375 Å，Min 最多 200 步，小分子 Dock 搜索强度 8。肽口袋使用边长 42 Å 立方盒，小分子沿用 U1 的受体及盒子。能量单位 kcal/mol。差值取生成减原生，IMP 分别按 Score 与 Min 的可配对槽计算，失败槽不填零。')
    say()
    say('1tj9 的受体截取后 Cys91 缺两侧主链邻居，Meeko 自动模板匹配失败。两枚硫原子的距离为 2.041 Å，显式将 A:61 和 A:91 指定为 CYX。两枚硫的原始坐标均保留，原生肽与生成肽使用同一受体。')
    say()
    say('## 5　同口袋双模态展示')
    say()
    say(f"按面板 3 两个集合合计的 A3 原始通过数、较少软碰撞对数、较低最大切口误差均值依次排序，选择 P-{d['chosen_for_cross']}。同一批 LNR 口袋有重用，这里只展示跨模态结果。小分子口袋三颗种子依次指定 4、5、6 aa。")
    say()
    table('口袋 模态 槽数 通过 软碰撞 参考接触回收 受体覆盖 Score Min',
        [[g,k,30,p(v['pass_rate'] if k=='SM' else v['success']),p(v['soft']),p(v['coverage']),p(v['receptor_fraction']),f(v['Score']),f(v['Min'])]
            for g,t in d['cross'].items() for k in ['SM','PEP'] for v in [t[k]]])
    say('小分子按 U1 生成通过定义，在通过分子上统计性质。肽按上述原始几何组合定义，在所有生成物上统计性质。两类通过率的物理含义不同。SM 口袋参考接触由原生裸核定义。两者均有坐标的同槽比较见 SUMMARY_M1.json。')
    say()
    say('有 3 个小分子口袋的封存 Vina 受体预处理 PDB 比模型口袋图少 5 个不完整残基，共 29 个原子。已逐原子核对 PDB 中保留原子的序号和坐标。两种模态按完整输入图统计接触，未收录于 PDB 的残基按连续原子编号和唯一 Cα 归组。评分沿用封存受体及盒子，案例 PDB 展示评分用结构。')
    say()
    say('按口袋及种子顺序取各前三个有成对坐标的不同口袋，不使用能量挑选。每个 SDF 含两种模态的原始世界坐标，配套同名口袋 PDB。')
    say()
    for a0 in d['case_files']:say(f"- [{a0['file']}]({a0['file']})　[{a0['pocket']}]({a0['protein']})")
    say()
    say('## 6　复核')
    say()
    say(f"CPU 评分使用 {d['scoring']['worker_limit']} 个并行工作进程，每个进程单核。共 {d['scoring']['tasks']} 项评分任务。短肽与小分子缺失 Min 的记录数分别为 {d['scoring']['peptide_score_missing']}、{d['scoring']['SM_missing']}。")
    say()
    say('逐槽数据见 [SLOTS_M1.jsonl](SLOTS_M1.jsonl)，配对差见 [PAIRED_CI.csv](PAIRED_CI.csv)。以复合物或口袋为单位，三种子成组重采样 2,000 次，种子 642011，取百分位 95% 区间。比例以 0–1 表示。性质差使用两侧均有记录的配对槽。单口袋不估计群体区间。')
    say()
    say(f"唯一推理文件为本机 .work/best_m1_unified.pt，SHA256 为 {d['weight']}。训练入口为 code/gpu.sh，锁定后运行 code/evaluate.sh，CPU 评分与汇总见 code/report.sh。历史目录及源数据均保持只读，推送只含轻量文件。")
    write('REPORT_M1_CROSSMODAL_GEN_ZH.md',''.join(text))
if __name__=='__main__':guard(main)
