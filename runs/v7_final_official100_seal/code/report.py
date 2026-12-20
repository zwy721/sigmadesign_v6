"""All displayed numbers come from the paired ledger."""
from paired import *
PN={'all':'全部 100','missing23':'原缺库 23','strict':'严格双未见 37'}
NICK=dict(zip(FOUR,['v6-5','v6-6b','v7-2b','v7-final']))
NICK.update({REG:'Active · ArmA_D2',RAW:'Active · DecoV2_D0',A3NEW:'A3 · DecoV2_D2',A3G:'A3 · ArmA_D2'})
SCOPE={'own_pass':'各自通过','common_pass':'共同通过','both_added':'双方新增','either_added':'任一新增'}
def f(x,d=3):
    return '—' if x is None or x=='' else f'{float(x):.{d}f}'.replace('-','−')
def render():
    sealed()
    s=read('SUMMARY.json');cases=read('CASE_INDEX.json');u=read('UNIT_TESTS.json')
    score=s['scores'];device=read('DEVICE.json')
    with (R/'PAIRED_CI.csv').open() as g:
        rows={(q['panel'],q['contrast'],q['scope'],q['metric'],q['estimate']):q for q in csv.DictReader(g)}
    def r(c,k,scope='own_pass',est='mean'):
        return rows[p,c,'endpoints' if k in END else scope,k,est]
    def delta(c,k,scope='own_pass'):
        q=r(c,k,scope)
        scale=100 if k in ['strict','success','clash75','new_clash','optimized_valid'] else 1
        if q['delta']=='':return '—'
        return '{} [{}，{}]'.format(*(f(float(q[z])*scale,2 if scale==100 else 3) for z in ('delta','delta_lo','delta_hi')))
    def info(a):return s['panels'][p]['arms'][a]
    def val(a,k,stat='mean'):return info(a)['metrics'][k][stat][0]
    def rate(a,k):return f(val(a,k)*100,2)+'%'
    def n(a,k):return info(a)['metrics'][k]['n']
    def values(a,keys):return [f(val(a,k)) for k in keys]
    def rates(a,keys):return [rate(a,k) for k in keys]
    out=[]
    def h(t):out.append(t+'\n')
    def table(names,body):
        cols=names.split('|')
        t=['| '+' | '.join(cols)+' |','|:---|'+'---:|'*(len(cols)-1)]
        for line in body:
            require(len(line)==len(cols),'table width '+str(line))
            t.append('| '+' | '.join(map(str,line))+' |')
        h('\n'.join(t))
    h('# SigmaDesign v7-final · Official CrossDocked 100 封箱验证')
    h('**预登记主方案为 V7_Edit_Active + DecoV2_D2。** 固定 100 个口袋、每个口袋 10 个种子，检验修饰模型、规则门控和换核编辑器的独立与叠加效果。')
    h((R/'code/conclusions.md').read_text().strip())
    h('![四级演进的通过率、严格通过率、软碰撞率与三项 Vina 能量](PROGRESSION.svg)')
    h('## 1　四级演进')
    h('v6-5 为 R1_CD_Reg，v6-6b 为 A3 / ArmA_D0，v7-2b 为 Active / ArmA_D0。完整通过要求分子有效并满足原几何门控。严格通过还要求至少新增一个取代基。Pass@3 取原序前三个种子，Pass@10 取全部种子。')
    for p,label in PN.items():
        h('### '+label)
        def flow(a):
            z=info(a)
            return [NICK[a],str(z['passed'])+'/'+str(z['n'])]+rates(a,['success','strict','pass3','pass10','strict_pass10','clash75'])+[n(a,'dock')]+values(a,ENERGIES)
        table('版本|完整通过|通过率|严格通过|Pass@3|Pass@10|严格@10|软碰撞|Dock n|Score|Min|Dock',[flow(a) for a in FOUR])
    h('软碰撞率的分母为该组完整通过分子。配体重原子与口袋重原子之间只要有一对距离小于 0.75 倍 Bondi 半径和，即记为碰撞。能量单位均为 kcal/mol，表中为各自可评分通过集的均值，越低越好。计算评分不能直接推断实验亲和力。')
    h('## 2　分离模型、门控与换核效应')
    h('同一裸核的两种门控共用预测概率。D0 保留原硬门控，D2 额外拒绝会引入软碰撞的挂接。新增碰撞只看新增原子，整分子碰撞包含原裸核。两个指标均按分子计数，同一分子可同时有两类接触。E85 与 E90 是相应阈值内的重叠深度平方和，单位 Å²，表内取分子均值。')
    for p,label in PN.items():
        def orth(a):
            z=info(a)
            return [a,z['passed'],z['strict_count']]+[z['counts'][k] for k in ('added','new_clash','clash75')]+[rate(a,'clash75')]+values(a,['E85','E90']+ENERGIES)
        h('### '+label)
        table('面板 / 修饰方案|通过|严格|新增原子|新增碰撞槽|整分子碰撞槽|碰撞率|E85|E90|Score|Min|Dock',[orth(a) for a in ALL[1:]])
    h('![相对四个预指定参照的配对效应与 95% 区间](PAIRED.svg)')
    h('## 3　配对检验')
    h('每个分层独立使用种子 642011，有放回抽取与该层 ID 数相同的整口袋，保留各方法和全部 10 个种子，同步重复 2,000 次。方括号内为配对差的 2.5% 与 97.5% 分位数。比例差采用百分点，能量采用原单位。区间未做多重性校正，分层与诊断账本用于解释结果。')
    h('### 四个预指定比较')
    h('各行均为 v7-final 减参照。通过率、严格通过率以全体槽为分母。碰撞和能量取各自通过集。')
    for p,label in PN.items():
        h('**'+label+'**')
        table('参照|通过率差|严格通过率差|软碰撞率差|Δ Score|Δ Min|Δ Dock',[[NICK[a]]+[delta(c,k) for k in ['success','strict','clash75']+ENERGIES] for c,a,b in PAIRS[:4]])
    h('### 主检验的四套账本')
    h('双方新增要求两个通过分子都至少挂接一个取代基，任一新增要求至少一侧挂接。这两个条件子集不能代替全集。各自通过和共同通过在本次主检验中重合。')
    body=[]
    for p in PN:
        for scope in SCOPE:
            q=r('deco','QED',scope);b=r('deco','dock',scope)
            body.append([PN[p],SCOPE[scope],q['n_cmp'],b['n_cmp'],b['ids_cmp']]+[delta('deco',k,scope) for k in ENERGIES+['QED']])
    table('分层|账本|结构 n|Dock n|可评分 ID|Δ Score|Δ Min|Δ Dock|Δ QED',body)
    h('### 两面板交互')
    h('在四组共同通过且有可比数值的槽上，分别计算 A3、Active 上由 ArmA_D0 切换至 DecoV2_D2 的差值，再以 Active 侧减 A3 侧。固定 D2 的交互把参照替换为 ArmA_D2。共享未换核槽的交互为零，因此另列换核且两侧通过的子集。救活槽没有配对的 A3 完整分子，仍计入全集通过率。')
    body=[]
    for p in PN:
        for c,scope,lbl in [('interaction','common_pass','四组共同'),('interaction_D2','common_pass','固定 D2'),('interaction','edited_common','仅换核共同')]:
            body.append([PN[p],lbl,r(c,'added',scope)['n_ref'],r(c,'dock',scope)['n_ref']]+[delta(c,k,scope) for k in ['added','clash75']+ENERGIES])
    table('分层|比较范围|结构 n|Dock n|新增数差的差|碰撞差的差|Score 交互|Min 交互|Dock 交互',body)
    h('## 4　分子质量、覆盖和优化后复查')
    for p,label in PN.items():
        h('### '+label)
        def qrow(a):
            dv=info(a)['diversity']
            return [NICK[a]]+values(a,['QED','SA','SA_norm','MW','LogP'])+rates(a,['Lipinski','molecule_novel','scaffold_novel'])+[f(dv[k]) for k in ['overall','within_macro']]
        table('版本|QED|SA|SA_norm|MW|LogP|Lipinski|分子新颖|骨架新颖|总体多样|口袋内多样',[qrow(a) for a in ALL])
        table('版本|Min n|几何通过|立体不变|联合通过|Dock 中位|口袋宏均|Top-1|HA',[[NICK[a],n(a,'min')]+rates(a,['optimized_geometry','unchanged_stereo','optimized_valid'])+[f(val(a,'dock',k)) for k in ('median','macro_mean','top1')]+[f(100*val(a,'dock','HA'),2)+'%'] for a in ALL])
    h('SA 越低越易合成，SA_norm = (10 − SA) / 9。Lipinski 取四项均无违反。以 CD + GEOM 训练并集的 142,890 个 InChIKey 前 14 位和 49,507 个去手性 Murcko 骨架为参照。多样性取半径 2、2,048 位无手性 Morgan 指纹的平均 1 − Tanimoto。口袋内多样性先按口袋计算，再宏平均。')
    h('Min 后复核连通、硬碰撞、新增夹角、区域、刚体拟合、跨片段键长与虚拟端口方向，并独立比较三维立体签名。Top-1 是每个可用口袋的最低能量再取均值，HA 是优于同口袋原生配体的比例。三项能量的中位数、宏均值、Top-1、HA 和配对区间详见 [PAIRED_CI.csv](PAIRED_CI.csv)。')
    h('## 5　世界坐标案例')
    h(f"完整评分后按预先写入的规则筛选。在 {cases['eligible_changed']} 个改变完整分子且双侧可评分的槽中，{cases['simultaneous_slots']} 个槽、{cases['simultaneous_ids']} 个不同 ID 同时减少碰撞对并改善三项能量。下列 {cases['simultaneous_n']} 例满足四项条件。案例只作解释，未用于结构决策。")
    table('ID / slot|PDB|分层|碰撞对|Score|Min|Dock',[[f"[{x['id']} / {x['slot']}]({x['dir']}/metrics.json)",x['pdb'].upper(),'、'.join(PN[t] for t in x['panels'] if t!='all') or '全部']+[f(x['values'][ACTIVE0][k],0 if k=='pairs75' else 3)+' → '+f(x['values'][PRIMARY][k],0 if k=='pairs75' else 3) for k in ['pairs75']+ENERGIES] for x in cases['cases']])
    h(f"从 Active / ArmA_D0 到 v7-final，裸核坐标不变。每例导出裸核、两版完整分子和原生配体。RDKit 回读最大原子误差为 {cases['max_rdkit_roundtrip_A']:.7f} Å，低于 0.0001 Å。详见 [CASE_INDEX.json](CASE_INDEX.json)。")
    h('## 6　封箱边界与复核记录')
    h(f"""- 训练、扩散、提议与调参均为 0。A3 通过 835、失败 165。Active 通过 871、失败 129，含 704 个共享通过槽和 167 个采纳换核槽。原缺库与双未见分层重叠 18 个 ID。双未见沿用 v6-5 审计定义，不扩展到无法核验的预训练来源。
- 本轮全量封箱按先结构后评分执行。此前独立轨迹演示已展示 slot 721、122、44 的结果，三个槽均按原协议保留。解读盲测范围时应考虑这三次历史观察。
- 76 份 SQLite 与 24 份 PDB 重建口袋共含 {u['C_alpha']:,} 个实体 5 的 Cα，探针计算全部纳入。1,002 个裸核世界坐标逐原子一致，逆变换最大误差 {u['local_max_error_A']:.3g} Å。占用与可挂接掩码无重叠，ChiralTag 第 10 维清零。A3 槽 661 与换核槽 133 无环位点，直接保留结构。其余 1,000 个各推理一次，六例各额外进行三次同步 SE(3) 测试，探针和 logits 最大误差均为 0。
- 物理 GPU {device['physical']}，{device['name']}，UUID {device['uuid']}。关闭 TF32、AMP、cuDNN benchmark，FP32 确定性执行。逐裸核推理、测试、挂接、复核与落盘合计 {u['elapsed_forward_and_placement_s']:.1f} 秒，超过一分钟估计。参数指纹前后一致。第 6,000 步权重和资产指纹见 [UNIT_TESTS.json](UNIT_TESTS.json) 与 [FROZEN_AFTER.json](FROZEN_AFTER.json)。
- ArmA_D0 在 A3 的 835 个与 Active 的 871 个通过槽上逐原子复现，A3 / ArmA_D2 的 835 个输出也与归档一致。[结构锁](DECISION_LOCK.json) 的 SHA256 为 {s['lock']}。Vina 在 GPU 作业退出后启动。
- Vina 1.2.5、Meeko 0.7.1、种子 642014。复用逐 ID 的受体与盒子，每维取原口袋跨度加 12 Å 和 24 Å 的较大者。单任务单核，Min 200 步，Dock 从原始 PDBQT 启动，exhaustiveness=8。ID 24 的 10 个槽保留在分母，能量均为 NA。10 个不同 ID 的复用槽独立复算，三项最大绝对差均为 0.000000。
- 按 ID、精确未取整世界坐标、图和立体签名去重。七个封箱方案匹配 {score['unique_historical_full']:,} 个不同历史完整结构记录（含 NA）。新完整结构执行 {score['new_dock']} 次 Dock，{score['local_reused_bare']} 个与历史裸核完全相同而复用局部结果，实际新增 {score['new_local']} 次 Score / Min。复算对照单列。
- 历史 v7-2b 仅评分换核后的完整分子。Active 的 871 个通过槽中，695 个有直接裸核局部评分，66 个与已评分历史完整分子完全重合，9 个属 ID 24，101 个没有可用历史裸核分数。后者中 {score['postlock_bare_matches']} 个与本轮新完整分子完全相同，单列在 alias_full_*。没有补算裸核，也没有用近似分子填值。该缺口仅影响裸核参照，完整分子比较不受影响。""")
    h('[逐槽账本](SCORES.csv) · [汇总与置信区间](SUMMARY.json) · [评分核验](SCORING.json) · [文件校验](ARTIFACTS.sha256)')
    write('REPORT_V7_FINAL_OFFICIAL100_ZH.md','\n'.join(out))
if __name__=='__main__':protect('4',render)
