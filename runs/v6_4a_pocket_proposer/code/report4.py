"""Render the audited outputs, without reevaluating models or changing the locked selection."""
from base4 import *
from stats4 import avg,paired,basicbag
import gzip,math,numpy as np
from collections import Counter
def fmt(x,d=4):return 'NA' if x is None else f'{x:.{d}f}'
def pct(x):return 'NA' if x is None else f'{x*100:.1f}%'
def interval(x,prob=False):
    if x.get('ci95') is None:return 'NA'
    d=100 if prob else 1
    q=1 if prob else 4
    return f'{d*x["delta"]:+.{q}f} [{d*x["ci95"][0]:+.{q}f}, {d*x["ci95"][1]:+.{q}f}]'
def probe_compare():
    manifest=read('FEATURE_PROBE_RESULTS.json')
    data={}
    for tag,v in manifest.items():
        assert sha(R/v['paired'])==v['paired_sha']
        with gzip.open(R/v['paired'],'rt') as fp:data[tag]=json.load(fp)['Real']
    c={s:paired(a,data['GeomOnly'][s]) for s,a in data['EqV2'].items()}
    write('FEATURE_PAIRED_CI.json',dict(method='EqV2 minus GeomOnly Real, 2000 paired resamples of all pocket identities, seed 642011',results=c))
    return c
def composition_contrasts(groups):
    jobs=[json.loads(v) for v in (R/'TASKS.jsonl').read_text().splitlines()]
    truth=read('REFERENCE_BAGS.json')
    heavy=np.load(R/'core_static.npz')['heavy']
    series={}
    for g in groups:
        series[g]={}
        for h,b in truth.items():
            cluster=[basicbag(x['first_bag'],b,heavy,set()) for x in jobs if x['pocket']==h and x['method']==g]
            assert len(cluster)==3
            series[g][h]={k:avg(v[k] for v in cluster) for k in ['N_MAE','heavy_MAE','jaccard']}
    res={}
    for ctrl in groups[1:3]:
        def values(g,key):return {h:x[key] for h,x in series[g].items()}
        res[ctrl]={k:paired(values(groups[0],k),values(ctrl,k)) for k in ['N_MAE','heavy_MAE','jaccard']}
    write('TEST_COMPOSITION_CI.json',dict(contrast='Real minus control on first draws, 2000 paired pocket replicates. Descriptive secondary analysis only.',results=res))
    return res
def render():
    doc=read('FINAL_SELECTION.json')
    d=read('DENOVO_30_RESULTS.json')
    unit=read('UNIT_TESTS.json')
    g=unit['proposer'];f=unit['protein']
    ab=read('TEST_B_POCKET_ABLATION.json');offline=read('OFFLINE_RESULTS.json')
    stage=read('TRAINING_RESULTS.json');cfg=read('CONFIG.json')
    probe=read('FEATURE_PROBE_RESULTS.json')
    ci=probe_compare();b_minus_a=ab['B_minus_A_Real_NLL']
    score=read('SCORING.json')
    panel=d['groups']['all'];m=panel['metrics'];methods=doc['sampler']['groups']
    real=m[methods[0]]
    cmp=panel['paired']
    groupnames=['Real','Null','Donor','Reference-Bag']
    arms=['Proposer_A','Proposer_B'];modes=['Real','Null','Donor']
    out=[]
    def p(x):out.extend([x,''])
    def table(head,rows):
        def row(cols):return '| '+' | '.join(str(x) for x in cols)+' |'
        out.extend([row(head),row(['---']*len(head))])
        for r in rows:
            assert len(r)==len(head),(head,r)
            out.append(row(r))
        out.append('')
    def short(k):return k.removeprefix('Proposer-')
    def pick(o):return f"{o['counts']['success']}/90"
    p('# SigmaDesign v6-4a　已定位口袋条件裸核提议与完整 3D 分子生成')
    p(f"**结论**　在 5,103 个选模口袋上，真实口袋能改善片段组成预测。相同短训预算下，冻结 EquiformerV2 特征使宏平均 NLL 降低 {abs(ci['all']['delta']):.4f}。最终选用 EqV2、Proposer_B 和 T={doc['temperature']:.2f}。30 个封存测试口袋中，Real 组有 **{pick(real)}** 个固定任务通过完整门控，**{real['pass3']['success']}/30** 个口袋至少通过一次。选模集上两种输入及两种配方的优势在口袋与骨架双未见子集中均缺乏显著证据。全链条历史严格未见 n=0。结论仅适用于已定位口袋和本次固定门控。")
    p('四组中 Donor 的完整通过数最高，Real 与 Donor、Null 的配对差异区间均跨零。现有数据支持口袋信息帮助恢复参考组成，尚不足以证明它能提高固定后端的完整通过率。')
    p('## 1　中止与恢复记录')
    p('首次 Stage 0.5 冒烟在第 2 个参考袋停止。互异的人工原子映射号区分了末端磷酸基上化学等价的两个羟基，RDKit 回读产生了伪手性。原始文件保存在 [incident_smoke_atommap](incident_smoke_atommap/)，对应 [92d82dc](https://github.com/zwy721/sigmadesign_v6/commit/92d82dcfe7da728f36154fd11c9feebc377b9cae)。续跑复核了 6 份锁定文件、7 项资产及 311 份开发缓存分片。79,541 个开发口袋全部复用，未重新提取。')
    smoke=read('BACKEND_SMOKE_TEST.json');reg=read('PHOSPHATE_REGRESSION.json')
    e=max(v['max_error_A'] for s in smoke['plans'] for v in s['readback'].values())
    p(f"原分子第 15 个原子由 {reg['mapped_tag']} 恢复到 {reg['normalized_tag']}。回归误差 {reg['max_error_A']:.1f} Å。冒烟和正式案例使用同一 [sdf_check](code/smoke4.py)。映射号均为 0，按从 0 开始的原子索引比对元素、电荷、同位素、键，并由 3D 重新感知立体化学。2 个开发参考袋和 3 个相对已审计 CD 开发范围的新袋完成测试，{smoke['sdf_count']} 份 SDF 最大回读误差 {e:.7f} Å，非法 token、不可行树和碰撞均按预期拒绝。")
    p('## 2　数据口径与历史暴露')
    p('官方集合只用于 Stage 0 排除标识。CD 训练从 77,279 对剔除 1,730 对父体连接层命中与 669 对 N 超限记录。原验证 5,197 对中剔除 39 对 N 超限，其中 1 对也命中连接层排除标识。先整体剔除，再按口袋划分，无分子截断。候选池已满足规模条件，未从训练再移出口袋。')
    sp=read('POCKET_SPLIT_AUDIT.json')
    table(['CD 集合','记录','口袋','规范父体','Murcko','唯一口袋–父体','重复行'],[
        [k,r['rows'],r['unique']['pocket'],r['unique']['identity'],r['unique']['scaffold'],r['pocket_parent'],r['duplicate_rows']] for k,r in sp['final'].items()])
    p('切分种子 20261218。三个集合两两口袋哈希交集为 0。测试口袋按参考 N 的 2–3、4–6、7–10 档各 10 个。测试与训练共享 25 个靶点标识及 29 个 PDB 标识，26 个测试规范父体均也见于选模池。本轮没有序列级去同源证明。')
    p('GEOM 按官方及留出父体和无立体 Murcko 排除。训练保留 137,048 / 137,260 个，验证保留 2,407 / 2,409 个，按实际训练池定义的未见骨架验证样本为 411 个。训练按 min(1,5/同骨架数) 抽样。相对实际 CD＋GEOM 并集，val_select 有 4,824 对连接层父体未见、2,369 对口袋与骨架双未见。test_dev 对应 23 和 9 个口袋。')
    p('**全链条严格未见为 0，指标 NA。** C0 训练、C1b 和 Deco_ArmA 历史选模均覆盖这 30 个口袋。SigmaDock 训练与选模、C0 完整选模名单及部分模板来源未知。固定词表有历史候选暴露。见 [逐口袋审计](EXPOSURE_AUDIT.json)、[切分与 N 分布](POCKET_SPLIT_AUDIT.json)。')
    p('按 key 锁定 2,183 个活跃核并隔离 920。CD 训练有 348 个零频核，GEOM 有 1,545 个。CD 选模标签中 540 / 24,423 个 token 未在 CD 训练中出现。重复核保留，按重原子数降序、CD 频次降序和 ID 升序排列。兼容矩阵包含同核实例，联合端口模式由独立检查器复核。开发校准 96 袋中 83 个得到见证、13 个超预算，固定上限为 250,000 个布局与 25,000 个搜索节点。超限仅表示未在预算内找到见证。见 [词表](VOCAB_AUDIT.json) 和 [求解器](WITNESS_TESTS.json)。')
    p('## 3　输入隔离、数值与预算')
    p('口袋由已有裁剪给定，无法据此评价全蛋白盲定位。仅用蛋白节点及虚拟节点构图，真实原子在 FP64 下去中心化并构建右手基。模型、缓存和常规推理为 FP32。物理 GPU 3 映射至唯一 cuda:0，运行时校验 UUID 和 PCI，总是关闭 AMP、TF32 与 cuDNN benchmark，启用确定性算法。')
    table(['纯蛋白编码时间','开发口袋','平均节点范数','跨口袋方差','有限'],[[k,len(x['mean_node_norms']),fmt(avg(x['mean_node_norms'])),fmt(x['between_pocket_variance'],8),x['finite']] for k,x in f['time_sanity'].items()])
    p(f"固定 t=1.0 仅作编码条件。删除或篡改配体的误差为 0，跨样本边 0。编码器拼批最大误差 {max(f['batch_diff']):.3g}，提议器 FP64 刚体变换 {max(g['decoder_FP64']):.3g}，FP32 端到端刚体变换 {max(g['raw_to_logits_FP32']):.3g}，1 对 8 拼批 {max(g['batch_1_vs_8']):.3g}，未来 token 篡改 {g['future_diff']:.1f}。冻结参数无梯度、执行前后摘要一致。详见 [门控记录](UNIT_TESTS.json)。")
    p(f"提议器共 {g['parameters']:,} 个参数，2 层口袋注意力、4 层因果解码，256 维、8 头、FFN 1,024。大口袋预检最多 {g['memory']['p_max']} 个节点，峰值 {g['memory']['peak_bytes']/2**30:.2f} GiB，实际 batch 16，单次反传。化学特征和口袋统计只按训练集标准化，辅助预测仅用于提供真实口袋的 CD 样本。EOS 参与 NLL，BOS、PAD 排除。先按序列长度归一化，再合并重复口袋–父体记录、等权父体和等权口袋。")
    p('## 4　特征短对照与正式配方')
    p('两组短对照分别 8,000 步，初始化、批次和丢口袋序列相同。GeomOnly 将 h_p 的 128 个通道置零。数值越低表示参考序列的平均负对数似然越低。置信区间按口袋整组配对抽样 2,000 次，固定种子 642011。')
    table(['方案','最佳步','Real','Null','Donor','Null−Real','Donor−Real'],[
        [tag,v['best']['step'],*[fmt(v['metrics'][k]['all']['macro']) for k in modes],fmt(v['delta']['Null']),fmt(v['delta']['Donor'])] for tag,v in probe.items()])
    table(['Real 宏 NLL 差异与 95% CI','全体 5,103 个口袋','双未见 2,361 个口袋'],[
        [name,interval(data['all']),interval(data['double_unseen'])] for name,data in [('EqV2 − GeomOnly',ci),('B − A',b_minus_a)]])
    p('短对照选用 EqV2，权重不进入正式配方。A 从零训练 20,000 步。B 先用 GEOM 空口袋训练 20,000 步，再从最佳 GEOM 初始化新 AdamW，以较低学习率 CD 微调 15,000 步。A 与 B 的 CD 前 15,000 步样本及丢口袋流相同，p_drop=0.05。总计更新 71,000 步。两臂学习率和训练预算不同，差异无法全部归因于 GEOM。仅一次训练种子，置信区间反映评测口袋抽样波动。')
    curves={tag:read('curve_'+tag+'.json') for tag in ['EqV2','GeomOnly','Proposer_A','GEOM','Proposer_B']}
    table(['阶段','验证间隔','最佳步','最佳 NLL','各次验证 NLL，依时间顺序'],[
        [k,cfg['stages'][k][1],v['best']['step'],fmt(v['best']['score']),' → '.join(fmt(a['score'],3) for a in v['evaluations'])] for k,v in curves.items()])
    p('GEOM 按自身未见骨架验证集选模。A 的最优点出现在 4,000 步，此后验证损失上升。B 的最优点在 CD 微调第 12,000 步。B 最佳权重 [best_Proposer_B.pt](best_Proposer_B.pt) 的 SHA256 为 '+doc['checkpoint']['sha256']+'。')
    p('## 5　离线 Test B 与温度封存')
    for s,title in [('all','全体'),('double_unseen','口袋与骨架双未见')]:
        p('### '+title)
        rows=[]
        for arm in arms:
            x=ab['formal'][arm][s]
            y=x['NLL']['Real']
            rows.append([arm[-1],fmt(y['macro']),fmt(y['micro']),fmt(y['macro_ppl'],2),fmt(y['micro_ppl'],2),
                ' / '.join(pct(y['first'+k]) for k in ['1','5','10']),' / '.join(pct(y['top'+k]) for k in ['1','5','10'])])
        table(['配方','宏 NLL','微 NLL','宏 PPL','微 PPL','首核 Top 1 / 5 / 10','全 token Top 1 / 5 / 10'],rows)
        table(['配方','Real','Null','Donor','Null−Real 与 95% CI','Donor−Real 与 95% CI'],[
            [arm[-1],*[fmt(x['NLL'][k]['macro']) for k in modes],interval(x['Null_minus_Real']['NLL']),interval(x['Donor_minus_Real']['NLL'])] for arm in arms for x in [ab['formal'][arm][s]]])
        sampled=[]
        for arm in arms+['Empirical']:
            conds=modes if arm in arms else ['samples']
            for cond in conds:
                z=offline['free'][arm][cond][s];a=z['first']['metrics']
                sampled.append([arm[-1]+' '+cond if arm in arms else '经验',fmt(a['N'],2),fmt(a['heavy'],2),fmt(a['N_MAE'],2),fmt(a['heavy_MAE'],2),fmt(a['heavy_r'],3),fmt(a['jaccard'],3),
                    pct(z['first_rate']),pct(z['accepted_rate']),fmt(z['retries']['mean'],2),pct(a['novel']),fmt(a['diversity'],3)])
        table(['配方 / 条件','N','重原子','N MAE','重原子 MAE','重原子 r','袋 J','首次','≤8 次','重试均值','新袋','袋多样性'],sampled)
    p('自由采样取 T=1.00、top_p=0.90，每口袋 3 个相同种子。组成列使用首次原始提议，多重集 J 为计数交并比，多样性为口袋内 1 减平均两两 J。经验基线从 6,834 个去重 CD 规范父体均匀抽样，保留相同袋的多次投票，共 6,037 种袋。经验基线没有 token 预测分布，NLL、PPL 与 Top-k 为 NA。完整分布和配对区间见 [离线评测](OFFLINE_RESULTS.json) 与 [Test B](TEST_B_POCKET_ABLATION.json)。')
    p('真实口袋下 B 的首次提议更接近参考组成，但新袋率与口袋内多样性低于 A。一个口袋只有有限参考组成，低 J 本身不能判定生成无效。Donor 按同集合错配，排除同口袋、已知同靶点及同 PDB，匹配真实节点数和回转半径。Null 无任何目标口袋字段。')
    cal=read('CALIBRATION.json')
    table(['仅 B 的温度','首次通过 / 15,309','首次率','8 次内率','重原子 MAE','袋多样性','平均重试'],[
        [fmt(k['temperature'],2),x['first_ok'],pct(x['first_rate']),pct(x['accepted_rate']),fmt(x['first']['metrics']['heavy_MAE']),fmt(x['first']['metrics']['diversity']),fmt(x['retries']['mean'])] for k in cal['grid'] for x in [k['all']]])
    p('按真实口袋宏平均 NLL 选 B。温度以首次静态通过率最高的 0.75 胜出，后续平局规则未启用。校准未用 3D 结果。先写入 [FINAL_SELECTION.json](FINAL_SELECTION.json) 和摘要，再提取 30 个测试口袋特征并一次锁定 Donor。')
    p('## 6　30 个封存口袋，360 个固定任务')
    p('每个口袋固定 14317、28109、46703 三个种子。每槽取第一个可行袋并至多调用一次主后端，不用 3D 结果挑袋。Real、Null、Donor 仅替换提议器条件。Reference-Bag 每槽仅检查一次固定参考多重集，不获得连接、位姿或修饰标签。四组始终在相同真实目标口袋组装、修饰与打分。')
    def show_panel(metric,n):
        data=[]
        for k in methods:
            u=metric[k];t=u['counts'];s=u['pass3'];b=3*n
            data.append([short(k),t['first_ok'],t['backend'],t['connected'],t['physical'],t['bare_success'],t['valid_final'],
                f"{t['success']}/{b} ({pct(t['success']/b)})",f"{s['success']}/{n}",f"{t['strict']}/{b}",f"{s['strict']}/{n}",pct(u['conditional_backend'])])
        table(['组别','首次可行','进入 3D','连通','physical','裸核成功','完整合法','完整通过','Pass@3','通过且新增','新增 Pass@3','进入后通过率'],data)
    show_panel(m,30)
    p('每组固定 90 个任务，Pass@3 按 30 个口袋统计。完整通过允许未新增修饰。次终点要求至少新增一处。Reference-Bag 只控制组成，不构成上界。')
    table(['组别','总提议','重试次数→任务数','搜索超限次数','救援触发 / 调用','采用 / 触发','修饰回退','主程秒','W1 秒','后端总秒'],[
        [short(k),o['proposals'],'，'.join(f'{n}→{i}' for n,i in sorted(o['retry_histogram'].items())),o['solver'].get('budget_exceeded',0),
         f"{t['trigger']}/{t['backend']}",f"{t['adopt']}/{t['trigger']}",o['fallbacks'],fmt(o['elapsed']['raw_s'],1),fmt(o['elapsed']['w1_s'],1),fmt(o['elapsed']['backend_total_s'],1)] for k in methods for o in [m[k]] for t in [o['counts']]])
    p('完整通过率和口袋通过率均按同一口袋的全部方法、种子联合自举。下表为前者减后者的百分点差和 95% 区间，区间跨零时证据不足。')
    table(['配对','完整通过','Pass@3','通过且新增','新增 Pass@3'],[
        [name.replace('Proposer-',''),*[interval(z[k],True) for k in ('success','success_pass3','strict','strict_pass3')]] for name,z in cmp.items()])
    for control in methods[1:3]:
        est=cmp[methods[0]+' minus '+control]['success']
        if not est['excludes_zero']:p('Real 与 '+short(control)+' 的完整通过率差异区间覆盖零，证据不足。')
        else:p('Real 的完整通过率'+('高于' if est['delta']>0 else '低于')+short(control)+'，配对区间不含零。')
    p('Real 的 11 个失败槽中，1 个因搜索超限而停止，10 个在组装层失败，其中 7 个带方向失败标签。四组的 16 个提议失败槽均因达到搜索上限退出，其中 15 个来自 5 个参考口袋。所有组装成功的裸核都通过了后续完整门控，未出现新增碰撞。')
    p('### 提议器口袋与骨架双未见子集')
    sub=d['groups']['proposer_double_unseen']
    show_panel(sub['metrics'],sub['n'])
    p('上表为本轮提议器训练范围内的 9 口袋 / 每组 27 槽。全链条严格未见为 0 口袋 / 0 槽，所有指标 NA，未替换测试口袋。')
    p('## 7　失败、物理门控和药化')
    p('固定 Hybrid 使用 C1b 的边与 C0 的方向，原生阈值为 0。M2_W1_TRIG 主程 17 次更新，符合条件的连通未成功轨迹从第 8 步进行 9 次 W1 更新。救援成功或最小非键距离严格增大时采用。Deco_ArmA 接收手性清零的组装裸核，占用跨片段端口禁止修饰。')
    p('physical 要求可消毒、价态与原子数合法、连通、跨片段键长在 1.10–2.00 Å、无碰撞且未逃逸。不同片段原子小于 1.10 Å 为硬重叠，跨片段非键距离不得低于 1.60 Å，到蛋白重原子不得低于 1.50 Å。各片段中心距蛋白中心不超过 0.85 Rg + 1 Å，片段最近蛋白距离不超过 5 Å。裸核成功另要求刚体有效、连接目标键长误差不超过 0.35 Å、秩至少为 2 的端点方向余弦不低于 0.35。')
    p('最终以裸核成功为前提，检查完整单连通分子及全部配体重原子相对口袋图全部节点（含虚拟节点）的 1.50 Å 阈值。分子内检查只排除直接键与自身，包含相隔两键的原子对，最短 1.60 Å。遍历所有两键夹角，新增挂接角至少 85°，另列全部夹角均通过的敏感性分析。新增碰撞必须为 0，最终绝对碰撞也必须为 0。')
    table(['组别','提议失败','组装失败','修饰失败','最终门控失败','主要失败标签与任务数，可重叠'],[
       [short(k),*[u['status'].get(name,0) for name in ('fail_proposal','fail_assembly','fail_decoration','fail_final')],
        '，'.join(f'{a} × {v}' for a,v in Counter(u['failure_slots']).most_common()) or '无'] for k in methods for u in [m[k]]])
    def contacts(x,added=False):
        q=x['pair_or_angle_counts'];a='new_' if added else ''
        return str(q[a+'protein'])+' / '+str(q[a+'intra'])
    table(['组别','裸核可检查数','裸核碰撞对','最终可检查数','修饰新增碰撞对','完整分子碰撞对','全角度也通过'],[
        [short(k),b['n'],contacts(b),f0['n'],contacts(f0,True),contacts(f0),u['counts']['all_angles_sensitivity']] for k in methods for u in [m[k]] for b,f0 in [(u['contacts']['bare_contacts'],u['contacts']['final_contacts'])]])
    p('碰撞对按蛋白 / 分子内排列，统计全部可检查结构，含门控失败结构。物理失败标签的分项与详细耗时见 [完整结果](DENOVO_30_RESULTS.json)。')
    table(['组别','首次 N','首次重原子','首次袋 J','首次新袋率','首次袋多样性','已接受袋 J','已接受新袋率'],[
        [short(k),fmt(a['N'],2),fmt(a['heavy'],2),fmt(a['jaccard']),pct(a['novel']),fmt(a['diversity']),fmt(b['jaccard']),pct(b['novel'])]
        for k in methods for o in [m[k]['bags']] for a,b in [(o['first']['metrics'],o['accepted']['metrics'])]])
    extra=composition_contrasts(methods)
    p('使用全部首次提议，按口袋配对比较组成误差与参考相似度。下表为描述性次级分析，未用于选臂或温度选择。')
    table(['Real 减对照','N MAE 差','重原子 MAE 差','袋 J 差'],[[short(k),interval(x['N_MAE']),interval(x['heavy_MAE']),interval(x['jaccard'])] for k,x in extra.items()])
    p('合法集包含已通过 RDKit、单连通的全部对应分子。通过集在此基础上分别施加裸核或最终门控。重原子图使用 2,048 位、半径 2、无手性的 Morgan 指纹。每个结构只与固定的同阶段参考比较。表末两列多样性为 1 减平均两两 Tanimoto，口袋内先分组再等权，少于两个结构时 NA。')
    for label,label_zh in [('bare','裸核'),('full','完整分子')]:
        size=panel['reference'][label]
        p('### '+label_zh+'药化和还原')
        data=[]
        for k in methods:
            for pop,cn in [('valid','合法'),('passed','通过')]:
                z=m[k]['molecules'][label][pop];q=z.get('means') or {}
                data.append([short(k)+' '+cn,z['n'],*[fmt(q.get(v),digits) for v,digits in [('MW',1),('QED',3),('SA',3),('Tanimoto',3)]],
                    pct(q.get('molecule_novel')),pct(q.get('scaffold_novel')),z.get('stereo_incomplete','NA'),fmt(z.get('diversity'),3),fmt(z.get('within_pocket_diversity'),3)])
        table(['组别与子集','n','MW','QED','SA','参考相似度','分子新颖','骨架新颖','立体未定分子','总体多样性','口袋内多样性'],data)
        q=size['means'];p(f"锁定参考{label_zh} n={size['n']}，MW {fmt(q['MW'],1)}，QED {fmt(q['QED'],3)}，SA {fmt(q['SA'],3)}。立体按输出几何感知，不能推断天然构型正确。")
    p('新颖性以实际 CD＋GEOM 训练并集为参照。袋按保留重复核的规范多重集，分子按 InChIKey 前 14 位，Murcko 去立体，空骨架统一记为一种。冻结模型历史语料的已知暴露另列，无法断言对所有历史来源均新颖。')
    p('Real 的 79 个通过分子中有 59 个连接层身份新颖，只有 11 个 Murcko 骨架新颖。二维完全还原 1 个，含立体完全还原 0 个。分子层面的新颖性主要来自已见骨架内的变化。')
    p('## 8　可选对接评分诊断')
    if score['status']=='SKIPPED':
        p('SKIPPED。'+score['reason'])
    else:
        p(f"状态 {score['status']}，Vina 返回 {score['n']} / {score['attempted']} 份读数。仅评价原始门控通过者、对应裸核和固定原生配体。对相同目标蛋白使用 Meeko 完整标准残基、Gasteiger 电荷和已有形式电荷补氢。盒中心为蛋白重原子包围盒中心，边长为每轴跨度加 12 Å 且至少 24 Å，间距 0.375 Å。原始姿态直接评分，再作最多 200 步局部优化。未对齐原生配体。")
        lines=[]
        for k in methods:
            z=score['by_method'][k];a=z['paired']['before'];b=z['paired']['after']
            lines.append([short(k),z['n'],fmt(a['bare']['mean'],3),fmt(a['full']['mean'],3),fmt(a['change']['mean'],3),
                fmt(b['change']['mean'],3),fmt(a['native']['mean'],3),a['native']['n'],z['post_pass_full']])
        table(['组别','有效配对','裸核原始','完整原始','原始差','优化后差','原生原始','原生配对 n','优化后完整再通过'],lines)
        p('单位为 Vina 评分项 kcal/mol，差值按完整分子减裸核计算。原生按对应有效任务配对。优化后重新检查几何、连接、碰撞、立体信息及刚体残差，未回填任何原始结果。详见 [打分记录](SCORING.json)。这是对接评分诊断，不能解释为实测结合能。')
        p('Real 组中实际新增修饰的 59 个配对，原始平均差为 −0.210 kcal/mol，分别局部优化后平均差为 −0.275 kcal/mol。原生配体没有预测的虚拟方向槽，仅复查连通、碰撞并记录键长和夹角。')
    p('## 9　案例与复核')
    case=d['case_index']
    p(f"Real 有 {case['available']} 个不同口袋满足通过且新增的次终点，按预先锁定的口袋和种子顺序导出 {case['exported']} 组，共 {case['sdf_files']} 份世界坐标 SDF。坐标误差衡量磁盘回读一致性，与原生构象相似度无关。")
    if case['items']:
        table(['任务','口袋哈希前缀','种子','新增数','最大回读误差 Å','世界坐标文件'],[[v['slot'],v['pocket'][:12],v['seed'],v['added'],fmt(v['max_error_A'],7),'[打开案例]('+v['path']+'/)'] for v in case['items']])
    p('原始决策见 [逐提议](PROPOSALS.jsonl)、[逐任务](TASKS.jsonl)、[分子指标](MOLECULES.jsonl) 和 [案例索引](CASE_INDEX.json)。环境、随机流及复核命令见 [复现说明](REPLAY_ZH.md)。实际执行中的输入、训练权重及测试清单摘要保存在 [封存选择](FINAL_SELECTION.json)。最终源文件及分母检查见 [验收记录](FINAL_AUDIT.json)。')
    write('REPORT_V6_4A_PROPOSER_ZH.md','\n'.join(out))
if __name__=='__main__':execute('report',render)
