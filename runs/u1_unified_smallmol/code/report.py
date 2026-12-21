"""Chinese U1 report, explicit denominators and pairing."""
from safety import R,TMP,read,write,check,sha,status
from score import rows
from statistics_u1 import U,C,V7,build
from outputs import plot,extract_logs,collect,cases
from panel_check import verify
import json,sys,math

REPORT='REPORT_U1_UNIFIED_SMALLMOL_ZH.md'
def num(x,n=3):
    return 'NA' if x is None else f'{x:.{n}f}'

def pct(x):
    return 'NA' if x is None else f'{x*100:.1f}%'

def table(header,content):
    return '\n'.join(['| '+' | '.join(map(str,header))+' |','|'+'|'.join(['---']*len(header))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in content])

def render(s,ci,curves,examples):
    g=s['groups']
    a,b=g['A_SigmaDock'],g['A_U1']
    d,f,c=g[U],g[V7],g[C]
    baseline=g['B_Frozen_A3_D2']
    nn=g['C_U1_NN_D2']
    panel=read('PANEL_TESTS.json')
    identical=all(panel[k]['distinct_D0_D2']==0 for k in ('B/U1','B/Frozen','C/U1'))
    gate_effect=('本次 U1 和冻结消融各分支的 D0 与 D2 的最终文件摘要逐槽相同，新增原子的 D2 门槛没有改变本轮结果。'
                 if identical else 'D0 与 D2 存在不同终态，差异数量见 PANEL_TESTS.json。')
    lock=s['decision']
    best=lock['best']['joint']
    ratios=best['ratios']
    cfg=read('CONFIG.json')
    gates=read('UNIT_TESTS.json')
    recovery=read('RECOVERY.json')
    audit=read('SPLIT_AUDIT.json')
    bench=read('SCORING.json')
    scores=read('EVAL_CONFIG.json')
    val='通过' if best['eligible'] else '未通过'
    verdict=('**未找到两项对接比值均 ≤1.05 的 EMA，已按最小退化规则降级选模。** ' if lock['fallback'] else '')
    contact='下降' if b['soft75']<a['soft75'] else ('持平' if b['soft75']==a['soft75'] else '上升')
    hits='增加' if b['hits']>a['hits'] else ('持平' if b['hits']==a['hits'] else '减少')
    outcome=('这组开发集点估计支持保住对接精度' if best['eligible'] and b['hits']>=a['hits'] and b['median_RMSD']<=a['median_RMSD']
             else '现有结果不足以确认完整保住对接精度')
    def interval(x,y,k,rate=False):
        r=next(i for i in ci if i['reference']==x and i['comparison']==y and i['metric']==k)
        if r['delta'] is None or r['lo95'] is None:return f"NA（配对 {r['n']}）"
        factor=100 if rate else 1
        unit=' pp' if rate else ''
        return f"{r['delta']*factor:+.2f}{unit} [{r['lo95']*factor:+.2f}, {r['hi95']*factor:+.2f}]，n={r['n']}"
    def side(x,y):
        return f"{x} → {y}"
    def pair(ref,alt):
        return [ref,alt,interval(ref,alt,'success',True),interval(ref,alt,'soft75',True),
                interval(ref,alt,'Score'),interval(ref,alt,'Min'),interval(ref,alt,'Dock')]
    def gen_lines(keys):
        return table(['方案','通过 /90','Pass@3 /30','严格 /90','软碰撞率','E85','E90','Score','Min','Dock','QED','SA','新颖度','多样性'],
            [[k,f"{v['success']} ({pct(v['pass_rate'])})",f"{v['pockets_passed']} ({pct(v['pass3'])})",f"{v['strict']} ({pct(v['strict_rate'])})",
              pct(v['soft75']),num(v['E85']),num(v['E90']),num(v['Score']),num(v['Min']),num(v['Dock']),
              num(v['QED']),num(v['SA']),pct(v['novel']),num(v['diversity'])] for k in keys for v in [g[k]]])
    def docking():
        return table(['模型','命中 /90','中位 RMSD Å','平均 RMSD Å','软碰撞 /90','E85','E90','原位 Score','可评分数'],
            [[k[2:],f"{v['hits']} ({pct(v['hit'])})",num(v['median_RMSD']),num(v['RMSD']),
              f"{v['soft_count']} ({pct(v['soft75'])})",num(v['E85']),num(v['E90']),num(v['Score']),v['available']['Score']]
            for k,v in g.items() if k.startswith('A_')])
    bnames=[k for k in g if k.startswith(('B_','v'))]
    cnames=[k for k in g if k.startswith('C_')]
    comp=[(V7,'B_U1_NN_D2'),(V7,U),('v6-6a_A3_D0','B_U1_A3_D0'),('v7-2_Active',U),
          ('B_Frozen_A3_D2',U),('B_U1_NN_D2',U),('B_U1_A3_D0',U),(U,C),(V7,C)]
    common=next(x for x in ci if x['reference']==V7 and x['comparison']==U and x['metric']=='Score')
    dock=next(x for x in ci if x['reference']==V7 and x['comparison']==U and x['metric']=='Dock')
    first=gates['step0']
    p=s['proposals']
    lr=lock['lr_reductions']
    trace='、'.join(f"{k} {n} 次" for k,n in recovery['counts'].items())
    positions='、'.join(f"第 {r['step']} 步回到第 {r['rollback_to']} 步" for r in curves if 'rollback_to' in r) or '无'
    body=f"""# U1 统一小分子过夜实验晨报

{verdict}**对接物理场**在验证集上{val}双指标门槛。无外力的 90 槽对接中，命中数{hits}（{side(a['hits'],b['hits'])}），中位 RMSD 为 {side(num(a['median_RMSD']),num(b['median_RMSD']))} Å，软碰撞率{contact}（{side(pct(a['soft75']),pct(b['soft75']))}）。{outcome}。**连接头已独立于 C0**，边与端口由同一组参数预测。复用相同 R1 袋时，U1 A3+D2 通过 {d['success']}/90，七组件 v7 Combined 通过 {f['success']}/90，严格通过分别为 {d['strict']}/90 和 {f['strict']}/90。两者共同通过的 {common['n']} 槽中，U1 的原位 Vina Score 平均差为 {num(common['delta'],2)} kcal/mol，全局重对接 Dock 差为 {num(dock['delta'],2)} kcal/mol。优势主要体现在原位几何与评分，全局重对接未显示明确改善。U1 从口袋提议到修饰只需一个检查点，自提袋 A3+D2 通过 {c['success']}/90。**多肽与环肽建议先保留独立验证线**，补入口袋外推、主链手性、酰胺构型和闭环可行性检查，再决定是否共享解冻主干。

本轮限于已重复使用的 30 个 test_dev 口袋，不能据此推断独立盲测表现。主要配对差值及口袋聚类区间见下表。推理分支在评分前锁定，未使用 Vina 结果挑选分子或模型。

## A　真实裸核纯对接

{docking()}

三组使用相同真实裸核、相同原子顺序、相同的 17 步扩散网格与三组随机流。不施加 A3 力。RMSD 按口袋坐标系中的重原子直接比较，不对配体做额外拟合，命中要求严格小于 2 Å。冻结消融和原版对照独立运行，并逐槽对照导出的世界坐标。

{table(['U1 减原版','配对差及口袋聚类 95% CI'],[[name,interval('A_SigmaDock','A_U1',k,rate)] for name,k,rate in [('命中率','hit',True),('中位 RMSD','median_RMSD',False),('软碰撞率','soft75',True),('E85','E85',False),('E90','E90',False),('Score','Score',False)]])}

原版和联合模型的差异包含所有反传任务。这个对照无法把变化单独归因于 Bondi 项。验证轨迹使用固定线性网格，A 项与生成面板均采用开发集的 17 步三次幂网格，二者不混做同一基线。

## B　复用 90 个 R1 袋

{gen_lines(bnames)}

NN 全程关闭手写排斥力，A3 仅在轻量后缀启用 v6-6a 的 0.90×Bondi M 档。两档共享同一次 17 步主轨迹。U1 与热身消融各 90 个原始片段袋和初始姿态哈希均与历史对照逐槽一致。连接预测基于真实原子图，原生刚体更新基于加入边界、虚拟节点和哑原子的条件图。生成时每张图单次主干前向同时给出力与标量，刷新连接时需要计算两张不同的图。Frozen 使用单独的冻结热身权重，U1 使用联合 EMA。v6-6a、v7-2 和 v7 Combined 均取自 v7-1b 已核验的逐槽重放。

在 A3+D2 下，冻结热身通过 {baseline['success']}/90，联合解冻通过 {d['success']}/90，配对差为 {interval('B_Frozen_A3_D2',U,'success',True)}。联合模型将 NN 换成 A3 的通过率差为 {interval('B_U1_NN_D2',U,'success',True)}。

冻结与联合模型的严格通过数为 {side(baseline['strict'],d['strict'])}，软碰撞为 {side(pct(baseline['soft75']),pct(d['soft75']))}。严格通过率的配对差为 {interval('B_Frozen_A3_D2',U,'strict',True)}。两者还相差 12,000 步训练、样本混合比例和 EMA 处理，因此不能把所有变化都归于解冻。{gate_effect}

与 v7 Combined 比较，U1 A3+D2 严格通过率差为 {interval(V7,U,'strict',True)}。严格通过率差的区间跨过 0，不能据此断言这一项已优于 v7。通过分子上的原位 Score 均值为 {num(d['Score'])}，v7 为 {num(f['Score'])}。配对差只使用共同通过且可评分的分子。共同通过分子中原位 Score 的配对差为 {interval(V7,U,'Score')}，Min 为 {interval(V7,U,'Min')}，Dock 为 {interval(V7,U,'Dock')}。Min 和 Dock 的区间都跨过 0。对接分数是计算代理指标，无法证明真实结合活性。

**工程取舍**　当前可以把单文件 U1 作为小分子后续对照。在相同提议袋上，A3 提高了通过率并减少软碰撞。自提袋模式下应同时跟踪 Pass@3 与逐槽通过率。接入多肽时建议先验证主链连续性和酰胺平面性，再加入闭环端口和成环几何检查。沿用本轮的蛋白参考系、实际带噪姿态方向监督与独立新头测试，并保留小分子回归集。

## C　单文件从空白口袋生成

{gen_lines(cnames)}

仅向提议器输入蛋白图。温度 0.85，top-p 0.90，每槽最多 8 次，成树搜索上限 25,000 节点。首提可行 {p['first']}/90，最终可行 {p['feasible']}/90，共生成 {p['unique']} 个不同的可行袋，合计尝试 {p['attempts']} 次。无可行袋的槽仍计失败。C 的 A3+D2 通过分子中有 {c['unique']} 个不同 InChIKey14，未见骨架比例 {pct(c['novel_scaffold'])}，同口袋内平均多样性 {num(c['within_pocket_diversity'])}。B 与 C 的配对保持口袋和种子相同，提议袋会变化。

C 项 NN+D2 和 A3+D2 通过数分别为 {nn['success']} 和 {c['success']}，口袋覆盖分别为 {nn['pockets_passed']} 和 {c['pockets_passed']}。A3 相对 NN 的通过率差为 {interval('C_U1_NN_D2',C,'success',True)}，Pass@3 差为 {interval('C_U1_NN_D2',C,'pass3',True)}。A3 后缀会改变后续编辑的输入，逐槽保护规则适用于同一分支的换核前后，不保证跨分支的每个口袋均受益。

## 统计口径和编辑行为

{table(['参照','对比','通过率差','软碰撞率差','Score 差','Min 差','Dock 差'],[pair(x,y) for x,y in comp])}

每次带放回重抽 30 个口袋，每个口袋保留三颗种子和所有配对方法，按种子 642011 重抽 2,000 次，取 2.5% 和 97.5% 分位。差值为对比减参照，pp 表示百分点。通过率分母为 90，Pass@3 为至少一次成功的口袋比例。严格通过还要求实际接入至少一个取代基。化学与能量点估计仅使用该方案成功且指标可用的槽，配对差仅使用双方都成功且数值可用的槽。NA 表示分母为零或该项不可用，详见 PAIRED_CI.csv 和 SUMMARY.json。

{table(['方案','换核尝试','接受','回滚','Score 可用','Min 可用','Dock 可用'],[[k,v['attempted_edits'],v['accepted_edits'],v['attempted_edits']-v['accepted_edits'],*[v['available'][field] for field in ['Score','Min','Dock']]] for k in bnames+cnames if not k.startswith('v') for v in [g[k]]])}

编辑以 val_select 上片段错误识别 F1 校准阈值，冻结为 {num(scores['thresholds']['frozen'])}，联合为 {num(scores['thresholds']['joint'])}。只替换最高风险片段，要求度数合法、成树可行、替换概率高于原核。第 6 步回拨，走 11 步主轨迹和 9 步后缀。先保护硬通过，再按 E85 改善，或风险下降至少 0.10 且 E75 和 0.75 碰撞对数不增加来接受。修饰保留 85°、1.50 Å 蛋白和 1.60 Å 非键内距门槛，D2 另要求新增原子通过 0.75×Bondi 门槛。

软碰撞为任一蛋白与配体重原子对距离小于 0.75 倍 Bondi 半径和，蛋白含实体 5 的 Cα。E85 和 E90 为对应阈值下正重叠量的平方和，单位 Å²。Vina 1.2.5 与 Meeko 0.7.1 沿用开发集受体和盒子，种子 642014，原位 Score，Min 最多 200 步，Dock 搜索强度 8，从原始构象独立开始。各能量单位为 kcal/mol，数值越低越好。总计 {bench['inputs']} 份独立评分输入，其中新增 {bench['new']} 份。新颖度按与隔离 CD 训练集比较的 InChIKey14 统计，骨架去手性。多样性取通过分子两两 Morgan 半径 2、2048 位指纹的 1 减 Tanimoto 相似度均值。

## 硬门控、训练与选模

- 训练、val_select、test_dev 通过审计的条目分别为 {audit['kept']['train']}、{audit['kept']['val_select']}、{audit['kept']['test_dev']}。口袋、父体、身份、InChIKey14 及去手性 Murcko 骨架交集均为 0。GEOM 仅用隔离训练缓存 {audit['geom_train']} 条。Official 100 未访问，历史目录只读。
- 上游 SigmaDock 的 Equiformer 配置和 EMA 校验见 CONFIG.json，原始 ligand_ligand_interactions 为 {cfg['original_ligand_ligand_interactions']}。主干 {cfg['backbone_parameters']:,} 个参数，{first['parameter_tensors']} 个参数张量逐位一致。冻结态力和标量最大差均为 0，允许梯度时分别为 {first['forces']:.4g} 和 {first['scalars']:.4g}，均满足 FP32 复现门控。
- 三个复合物各三次刚体变换。统一参考系生产误差最大 {max(gates['se3_max']['production'].values()):.4g}，固定标量直接旋转新头误差最大 {max(gates['se3_max']['fixed_scalars'].values()):.4g}，分别小于 1e-4 和 1e-5。绕过参考系的原版误差 {gates['raw_frozen_background_only']['forces']:.5f} 仅作诊断。梯度均非零且有限，峰值预留显存 {gates['stress']['peak_reserved_GiB']:.2f} GiB。
- 原生去噪损失按分子内片段数归一，平移和旋转分数匹配权重为 2 和 0.5。低噪 t ≤ 0.25 时加入预测坐标的 0.90×Bondi 蛋白与配体、配体内图距至少 3 键的平方重叠。标定系数 {cfg['bondi_weight']:.6f}，预检梯度比 {pct(gates['calibration']['gradient_ratio'])}。方向软标签按实际带噪姿态在线计算。
- 热身 4,000 步，联合 12,000 步。北京时间 00:55 开始优化，13:41 完成训练，实际用时约 12 小时 46 分钟，超出原先 4.5–5.5 小时的估计。每次更新有效批量 16，分任务顺序反传，统一裁剪。联合阶段每 5 次更新分配 32 个对接样本，占样本预算 40%，实际计算时间占比未单独计时。提议头梯度在蛋白标量处截断。所有新头随机初始化，未加载任何旧任务头。主干先冻结后全量解冻，EMA 衰减 0.999。
- 验证用 128 个固定样本和其中 32 条完整轨迹。每 2,000 步评估，联合阶段使用 EMA。以单步分数损失与完整轨迹重原子 RMSD 相对起点的比值筛选，两者均 ≤1.05 后最小化连接、编辑和修饰相对损失均值。所选 EMA 第 {best['step']} 步，两项比值为 {num(ratios['pose'],4)} 和 {num(ratios['trajectory'],4)}。冻结消融第 {lock['best']['frozen']['step']} 步。连续两轮超过 1.15 才回退并折半主干学习率，本轮触发 {lr} 次。回退记录为{positions}。
- 现场和自愈记录保存在 incidents/ 与 RECOVERY.json。计次为{trace}。早期两次预检现场分别记录严格零差异测试与绕过参考系测试。两者均保留原始失败结论。
- 第 4,995 步的位姿批次遇到带显式氢的亚胺模板。已先按原索引组装，再在原生切分前建立重原子视图。扫描 52,925 条训练记录发现两条受影响，均保留并验证重原子坐标逐位不变、氢总数不变。详见 HEAVY_ATOM_CHECK.json。自第 4,900 步恢复优化器与 EMA，训练曲线保留重放前的日志。

{table(['步数','权重','单步比值','全轨迹比值','连接','编辑','修饰','提议','综合分'],[[v['step'],'EMA' if v['ema'] else '冻结',num(v['ratios']['pose'],4),num(v['ratios']['trajectory'],4),*[num(v[k]) for k in ('linker','editor','deco','bag','selection_score')]] for v in curves])}

![训练和验证曲线](CURVES.svg)

## 世界坐标案例与复核

按预先固定的顺序选择不同口袋，优先展示实际发生修饰并通过的槽，未使用 Vina 排名。SDF 为评分前世界坐标。每组 index.json 记录口袋哈希、种子、文件摘要与写回误差。

{table(['槽','口袋哈希前缀','种子','文件索引'],[[x['slot'],x['pocket'][:16],x['seed'],f"[{len(x['files'])} 个 SDF](cases/slot_{x['slot']:03}/index.json)"] for x in examples])}

主模型 best_unified.pt 和独立消融 stage1_frozen_best.pt 仅本地保留，摘要见 DECISION_LOCK.json。各方案逐槽数据见 METRICS.jsonl、INFERENCE.jsonl、DOCKING_BENCH.json 和 SCORING.json。发布文件按 ARTIFACTS.sha256 核验。
"""
    write(REPORT,body)

def main():
    status('REPORTING')
    verify()
    groups,summary,ci=build()
    samples=extract_logs()
    validation=rows('VAL_CURVES.jsonl')
    check(validation[-1]['step']==16000,'training endpoint')
    collect()
    plot(samples,validation,summary['decision']['best']['joint']['step'],R/'CURVES.svg')
    examples=cases(groups)
    render(summary,ci,validation,examples)
    status('REPORTED',report=REPORT)
if __name__=='__main__':main()
