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
    d=read('SUMMARY_M2.json')
    c=read('CONFIG.json')
    gate=read('GATE0_M2.json')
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
    w=lock['winner']
    sm=d['small']
    inv=d['inverse']['LNR']
    dock=d['docking']
    cur=d['generation']['LNR']
    old=d['generation']['M1']
    t=cur['II_A3Pep'];q=old['II_A3Pep']
    say('# M2 单权重跨模态生成盲测')
    say()
    say(f"**选模结果**　{w['arm']} 联合训练第 {w['joint_step']:,} 步。共有 {len(lock['eligible'])}/21 个 EMA 点通过全部硬门槛。")
    if lock['SM_fallback']:say('**全部超限，以下为手性合格点中的最小超限诊断，未通过防遗忘验收。**')
    say()
    h=sm['A']['M2']['hit']
    state='达到或超过 U1' if h>=sm['A']['U1']['hit'] else ('较 M1 回升但仍低于 U1' if h>sm['A']['M1']['hit'] else '未超过 M1')
    say(f"**小分子**　90 槽纯对接 2 Å 命中率 {p(h)}，{state}。A3+D2 从头生成通过率 {p(sm['A3']['M2']['success'])}，相对 M1 变化 {diff('1C_A3','M2-M1','success',True)} 个百分点，相对 U1 变化 {diff('1C_A3','M2-U1','success',True)} 个百分点。零外力生成 {p(sm['NN']['M2']['success'])}，低于 M1 的 {p(sm['NN']['M1']['success'])} 与 U1 的 {p(sm['NN']['U1']['success'])}。")
    say()
    say(f"在 A3+D2 两个模型均通过的 {ci['1C_A3','M2-M1','Score']['slots']} 槽，M2 相对 M1 的原位 Score 变化 {diff('1C_A3','M2-M1','Score')} kcal/mol，Dock 变化 {diff('1C_A3','M2-M1','Dock')} kcal/mol。两项能量都升高，不能据通过率接近就认定小分子生成质量已全面保持。")
    say()
    say(f"**短肽**　LNR 全遮盖贪心 AAR 从 {p(d['M1_inverse']['greedy'])} 变为 {p(inv['greedy'])}，配对变化 {diff('2B_LNR','M2-M1','fraction/greedy:n',True)} 个百分点。原生短肽对接中位 RMSD 为 {f(dock['LNR']['M2']['median'])} Å。贪心前缀下的困惑度从 {f(d['M1_inverse']['perplexity'])} 升至 {f(inv['perplexity'])}，逆折叠未显示预期提升。")
    say()
    say(f"**P-II+ 双排斥**　按同一接触回收口径，M1 到 M2 的原始几何口袋通过率从 {p(q['success'])} 变为 {p(t['success'])}，内部硬碰撞从 {p(q['hard_intra'])} 变为 {p(t['hard_intra'])}。平均 Score 从 {f(q['Score'])} 变为 {f(t['Score'])}，原生为 {f(t['NativeScore'])} kcal/mol。IMP-Score 从 {p(q['IMPScore'])} 变为 {p(t['IMPScore'])}。")
    say()
    say(f"按 63 个配对槽计算，II_A3Pep 相对 M1 的 Score 差为 {diff('3_LNR','II_A3Pep-M1','Score')} kcal/mol，相对原生的 Min 差为 {diff('3_LNR','II_A3Pep-native','Min')} kcal/mol。能量越低越好。所有区间按口袋聚类。若差值区间包含零，本轮结果不足以确认优势。多指标比较未校正，区间仅作单项描述。")
    say()
    nn=cur['II_NN']
    say(f"**生成分支**　P-II+ 无外力分支通过 {nn['passes']}/63，严格零软碰通过 {p(nn['strict'])}，在四路中最高。加双排斥后通过 {t['passes']}/63。两路各有 4 槽内部硬碰撞，完整拼合从 {nn['assembled_count']}/63 降至 {t['assembled_count']}/63，面板 4 因而选用 II_NN。")
    say()
    say(f"相对 M1 同样不加外力的 P-II，II_NN 的主通过率提高 {diff('3_LNR','II_NN-M1','success',True)} 个百分点，Score 变化 {diff('3_LNR','II_NN-M1','Score')} kcal/mol。两个 P-II+ 分支的平均 Score 和 Min 均未超过原生肽。")
    say()
    say('## 训练和选择')
    say()
    say('复算 M1 划分及图摘要，交集全为零。训练肽 27,848 条，三档 1,176、12,332、14,340。短肽验证 38 例。小分子训练、验证、开发分别为 52,925、3,821、30。数据审计钩子封锁 Official 100。仅加载 U1 初始化，主干 948 个张量共享，10 号边关闭。')
    say()
    say(f"三卡 TF32 训练，验证和盲测采用确定性 FP32。Gate-0 最大力误差 {gate['max_force']:.3g}，六头最大差 {gate['max_head']:.3g}，全遮盖同骨架 G/W/F 逐位一致。5 条非考卷 LNR 序列在训练口袋跑通冒烟。三卡同步两步复核后重新初始化，DDP 热身 4,000 步。每臂从同一热启独立更新 14,000 步，EMA 0.998。共价项梯度比 25%，系数 {f(c['calibration']['alpha'],5)}。")
    say()
    table('臂 联合步 位姿比 轨迹比 命中/32 三头比 肽中位Å AR-CE 翻转 综合分 合格',
        [[name,r['joint_step'],f(r['ratios']['pose'],4),f(r['ratios']['trajectory'],4),r['sm']['hits'],f(r['ratios']['heads'],4),f(r['pep']['median']),f(r['pep']['inv_ce'],3),p(r['pep']['flip']),f(r['score'],4),'是' if r['eligible'] else '否'] for name,r in lock['best_by_arm'].items() if r])
    for name,r in lock['best_by_arm'].items():
        if not r:say(f"{name} 无手性合格点。")
    say(f"三项比值均须 ≤1.05，命中须 ≥{curves[0]['sm']['hits']-1}/32，Cα 翻转须 ≤1%。合格点以短肽中位 RMSD 相对初始比与 AR 交叉熵相对热身比等权择低。三臂同时改变学习率、锚定、样本数及模态权重，差异不能归因于单一机制。")
    say()
    say(f"Arm3 的 8,000 步候选命中 4/32，满足命中条数下限，但轨迹均值比为 1.050508，超过 1.05，故未入选。U1 的选模轨迹采用原有 17 步线性验证网格，初始只命中 {curves[0]['sm']['hits']}/32。盲测用 17 步 M2_OPEN_BASE，且口袋不同。选模门槛只能约束该验证集的漂移，不能承诺 90 个盲测槽也只掉一条。")
    say()
    say('![训练期验证](CURVES_M2.svg)')
    say()
    say('## 1　小分子 test_dev')
    say()
    table('模型 命中<2Å 中位Å 均值Å 软碰撞 E85 Score',
        [[k,p(v['hit']),f(v['median'],3),f(v['RMSD']),p(v['soft75']),f(v['E85'],3),f(v['Score'])] for k,v in sm['A'].items()])
    for k in ['M1','U1']:
        say(f"相对 {k}，命中差为 {diff('1A','M2-'+k,'hit',True)} 个百分点，中位 RMSD 差为 {diff('1A','M2-'+k,'median/RMSD')} Å。")
    say()
    table('D2 模型 通过 严格 P@3 软碰撞 E85 Score Min Dock QED SA 新颖 同口袋多样性',
        [[a,b,*[p(v[j]) for j in ('success','strict','pass3','soft75')],*[f(v[j]) for j in ('E85','Score','Min','Dock','QED','SA')],p(v['novel']),f(v['same_pocket_diversity'])] for a in ['NN','A3'] for b,v in sm[a].items()])
    say('每臂 90 槽。严格通过要求成功且有新增取代基，分子性质及能量仅统计通过槽。槽 76、80、124 没有环上修饰位点，以零挂接保留原化学和碰撞检查，均未计入严格通过。对接和两档生成分母均含全部 90 槽。')
    say()
    say(f"零外力生成通过率相对 M1 变化 {diff('1C_NN','M2-M1','success',True)} 个百分点，相对 U1 变化 {diff('1C_NN','M2-U1','success',True)} 个百分点。")
    say()
    say('## 2　短肽和环肽对接与逆折叠')
    say()
    table('集合 模型 槽数 中位Å 均值Å <2Å <4Å 质心Å 朝向占比 内折Å ω° 翻转 切口Å 软碰撞 环通过',
        [[g,k,v['n'],f(v['median']),f(v['rmsd']),p(v['hit2']),p(v['hit4']),f(v['centroid']),p(v['rotation_fraction']),f(v['fold']),f(v['omega']),p(v['flip']),f(v['cut']),p(v['soft']),p(v['ring_pass'])]
        for g,group in dock.items() for k in ['U1','P4','P5-A','P5-B','M1','M2'] if (v:=group[k])['n']])
    say('三种子，17 步，零外力。朝向占比按中心化误差平方扣除 Kabsch 内折误差平方后占世界均方误差计算。全环达标要求所有环切口误差小于 0.20 Å。')
    say()
    say(f"相对 M1，M2 在 LNR 短肽上的中位 RMSD 差为 {diff('2A_LNR','M2-M1','median/rmsd')} Å，2 Å 命中差为 {diff('2A_LNR','M2-M1','hit2',True)} 个百分点，命中率仍落后纯肽 P5-A/B。短环肽 57 槽没有一次命中 2 Å，结果不支持将此模型视为精确环肽对接器。")
    say()
    table('模型 贪心AAR 采样AAR 困惑度 AUROC F1',
         [[name,p(r['greedy']),p(r['sampled']),f(r['perplexity']),f(r['auroc'],3),f(r['f1'],3)] for name,r in [('M1',d['M1_inverse']),('M2',inv)]])
    say(f"全链统一丙氨酸桩，Gly 构建同一手性 Cβ，AR 推理按 N 到 C 逐位生成。交叉熵和困惑度使用贪心生成前缀，衡量实际解码误差累积。突变判定用验证阈值 {f(inv['threshold'])}。")
    say()
    say(f"上述 AAR 按 {inv['n']} 个残基汇总。坏突变判别共 {inv['mutation_N']} 个位置，含 {inv['positives']} 个正例。相对 M1，困惑度变化 {diff('2B_LNR','M2-M1','perplexity')}，AUROC 变化 {diff('2B_LNR','M2-M1','auroc')}。")
    say()
    pos=inv['positions']
    table('模型 首位正确 首位均值NLL 后续位正确 后续位均值NLL',
        [[label,f"{v['first']['correct']}/{v['first']['count']}",f(v['first']['mean_nll']),
                f"{v['rest']['correct']}/{v['rest']['count']}",f(v['rest']['mean_nll'])] for label,v in pos.items()])
    say('按位置拆分只作事后诊断。首位尚无已生成前缀，M2 首位真值的平均负对数概率已经高于 M1。因此，不能单凭困惑度上升就把差距全部归因于自回归误差累积。')
    say()
    say('## 3　LNR 空白口袋从头生成')
    say()
    say('P-I+ 先提议序列，P-II+ 先扩散 Poly-Ala 后 AR 设计并初选三档 χ1。NN 无外力，A3Pep 的末 9 步施加蛋白及分子内排斥，并对超过 0.15 Å 的切口拉伸施加半强度回复力。纠错只在风险、碰撞与几何约束允许时接受。原始指标在任何 Vina 局部优化前记录。')
    say()
    rows=[(n,k,r) for n,sub in [('M1',old),('M2',cur)] for k,r in sub.items()]
    table('模型 流程 槽数 几何口袋 严格零软碰 P@3 旧中心 拼合 ω° 翻转 Rama 蛋白硬碰 内部硬碰 软碰撞',
        [[n,k,r['n'],*[p(r[j]) for j in ('success','strict','pass3','old_center','assembled')],f(r['omega']),*[p(r[j]) for j in ('flip','rama','hard_prot','hard_intra','soft')]] for n,k,r in rows])
    say('M1 行的 A3Pep 对应历史 A3，沿用历史坐标并按新规则重算。主口径要求化学有效、单连通、全部切口 <0.20 Å、零手性翻转、无蛋白 <1.50 Å 或非键内部 <1.60 Å 硬碰撞，且回收 ≥50% 的原生 4.5 Å 接触残基。严格项再排除 0.75×Bondi 软碰撞。旧中心项将接触条件换为距受体重原子均值 <4 Å。')
    say()
    table('模型 流程 AAR 多样性 新颖度 接触回收 Score Min ΔScore ΔMin IMP-Score IMP-Min',
        [[n,k,*[p(r[j]) for j in ('aar','diversity','novel','coverage')],*[f(r[j]) for j in ('Score','Min','deltaScore','deltaMin')],p(r['IMPScore']),p(r['IMPMin'])] for n,k,r in rows])
    say(f"M1 的 II_A3 原始坐标保持不变，仅更换口袋命中判据，通过率就从 {p(q['old_center'])} 变为 {p(q['success'])}。这一部分由评测口径带来，比较模型应以两者同用接触回收条件为准。")
    say()
    say('每个分支 21 口袋 × 3 种子。Best3 在每个口袋仅保留一槽，先检查无参照几何和口袋原子覆盖，再按最大风险、E85、切口误差和种子依次择低，在参考和评分前锁定。P@3 表示三次尝试至少一条通过，不能当作模型自行选中。新颖度按 M1 原库 28,211 条统计，实际训练池另列于 JSON。')
    say()
    say(f"II_A3Pep 相对 M1，主通过率变化 {diff('3_LNR','II_A3Pep-M1','success',True)} 个百分点，内部硬碰变化 {diff('3_LNR','II_A3Pep-M1','hard_intra',True)} 个百分点。相对原生肽，Score 变化 {diff('3_LNR','II_A3Pep-native','Score')} kcal/mol。")
    say()
    say(f"II_A3Pep 的 {t['n']} 槽中，{t['geometry_only']} 槽通过全部纯几何与化学检查，叠加接触回收后剩 {t['passes']} 槽。相对旧中心判据，新判据多接受 {t['newly_passing']} 槽，另排除 {t['lost_on_contacts']} 槽。单点纠错尝试 {t['attempted']} 次，接受 {t['accepted']} 次。")
    say()
    say(f"与 M2 的 II_NN 配对，II_A3Pep 的主通过率变化 {diff('3_LNR','II_A3Pep-II_NN','success',True)} 个百分点，内部硬碰撞变化 {diff('3_LNR','II_A3Pep-II_NN','hard_intra',True)} 个百分点。A3Pep 分支还允许一次纠错，两分支的差异包含该步骤。完整拼合的配对差为 {diff('3_LNR','II_A3Pep-II_NN','assembled',True)} 个百分点。M1 到 M2 的内部硬碰下降，无法单独归功于新增排斥力。")
    say()
    say('Meeko 0.7.1 和 Vina 1.2.5 使用同一受体及盒子，seed 642014，Min 上限 200 步，小分子 Dock 搜索强度 8。1tj9 的 61 和 91 位使用 M1 同款 CYX 模板。Δ 为生成减原生，IMP 为生成值更低的比例。能量仅为计算代理，不代表实验亲和力。')
    say()
    say(f"评测用到的 21 个 LNR 口袋和 10 个小分子口袋逐一比对 M1 的受体哈希和盒子。LNR 参考肽平均原位 Score 为 {f(t['NativeScore'])}，Min 为 {f(t['NativeMin'])} kcal/mol。Score、Min 及 IMP 均按全量可评分槽统计，包含几何不通过的构象。")
    say()
    say(f"无参照三选一仅在 II_A3Pep 上执行，最终选中 {cur['Best3']['passes']}/21 个通过槽，严格零软碰通过率 {p(cur['Best3']['strict'])}。它与每次只生成一个候选的计算预算不同。")
    say()
    say('## 4　同口袋跨模态展示')
    say()
    say(f"主通过率最高的流水线为 {d['chosen_for_cross']}，同分优先 P-II+。复用部分 LNR 口袋，仅作展示。小分子口袋三颗种子固定生成 4、5、6 aa，用 ≥50% 配体重原子落在受体 4.5 Å 内代替肽原生参照命中。")
    say()
    table('口袋 模态 槽数 通过 软碰撞 接触回收 受体覆盖 Score Min',
        [[g,k,30,p(v['pass_rate'] if k=='SM' else v['success']),p(v['soft']),p(v['coverage']),p(v['receptor_fraction']),f(v['Score']),f(v['Min'])]
        for g,t0 in d['cross'].items() for k in ['SM','PEP'] for v in [t0[k]]])
    say('SM 与肽通过定义不同，SM 仅在成功槽统计性质。跨模态的接触回收以同一来源的参考配体为准，不参与无原生肽参照时的通过判定。3 个小分子口袋的评分 PDB 缺 5 个不完整残基，按 M1 在完整图上计算接触。案例按口袋和种子顺序取前三个有成对世界坐标的不同口袋。')
    say()
    table('口袋 可配对槽 肽−SM的Score差 肽−SM的Min差',
        [[g,r['paired_available'],diff('4_'+g,'peptide-SM','Score'),diff('4_'+g,'peptide-SM','Min')] for g,r in d['cross'].items()])
    say('分子大小、自由度和化学组成不同，跨模态原始能量差仅作描述。')
    say()
    for x in d['case_files']:say(f"- [{x['file']}]({x['file']})　[{x['pocket']}]({x['protein']})")
    say()
    say('配对差见 [PAIRED_CI.csv](PAIRED_CI.csv)。按复合物整组抽取 2,000 次，种子 642011，方括号为百分位 95% 区间。条件指标仅用双方都有记录的配对槽。')
    say()
    say(f"唯一推理模型为本地 `.work/best_m2_unified.pt`，SHA256 为 `{d['weight']}`。")
    write('REPORT_M2_CROSSMODAL_ZH.md',''.join(text))
if __name__=='__main__':guard(main)
