from inputs import *

def highlights(res):
    checks=res['postflight']
    summary=checks['paired']
    c0,c1=(res['comparison']['0.05'][m]['unseen'] for m in ('C0','C1'))
    success=summary['success']
    return ['## 验收结论','',
        '**建议保留 C0 用于当前 3D 组装流程。** C1 提高了带噪参考位姿上的边排序质量，但在本次配对抽检的四项闭环指标上均低于 C0。','',
        f"- 在 CD 的 2,383 对严格未见样本上，t=0.05 的综合分从 {c0['score']:.5f} 升至 {c1['score']:.5f}。边 PR-AUC 从 {c0['pr_auc']:.4f} 升至 {c1['pr_auc']:.4f}。零阈值整树可选率从 {c0['tree']:.2%} 降到 {c1['tree']:.2%}，方向 Top-1 从 {c0['top1']:.2%} 降到 {c1['top1']:.2%}。整棵树只要有一条参考边未过阈值就判失败。",
        f"- 用同一初始位姿比较 32 对结果，C0 有 {success['C0']} 例成功，C1 有 {success['C1']} 例成功。仅 C0 成功的有 {success['C0_only']} 例，仅 C1 成功的有 {success['C1_only']} 例。两者恢复正确二维拓扑的样本均集中在 2–3 个片段组。",
        '- 严格未见按 CD 缓存的训练划分定义。未另行排除与旧 C0、SigmaDock 或 GEOM 训练集重合的骨架。下列结果用于验证集选模和诊断。','']

def report(res):
    lines=['# v6-2c 裸核连接头 C1 晨报','',f"生成于 {now()}。只使用 GEOM 与 CrossDocked 的训练和验证缓存。未访问官方测试集。",
        '物理 GPU 4，单卡 FP32，关闭 TF32。冻结 SigmaDock EMA，两个阶段只训练 C1。','',
        *(highlights(res) if 'postflight' in res else []),
        '## 选模','',
        '|阶段|完成步数|最佳步|验证综合分|早停|','|---|---:|---:|---:|---|']
    for i,v in enumerate(res['stages'],1):
        lines.append(f"|{i}|{v['steps']}|{v['best_step']}|{v['best_score']:.5f}|{'是' if v['early_stop'] else '否'}|")
    cfg=read(JOB/'CONFIG.json')
    lines+=['',f"GEOM 与 CD 训练集标定的温度分别为 {cfg['tau']['g']['tau_A']:.5f} Å 和 {cfg['tau']['c']['tau_A']:.5f} Å。",
        '两阶段分别用 GEOM 与 CD 严格未见骨架在 t=0.05 的 PR-AUC、整树可选率与方向 Top-1 的算术平均选模。',
        'GEOM 每次验证固定 1,000 个分子，含全部 379 个未见样本。CD 每次验证覆盖全部 5,197 对。未见骨架按缓存内相对各自训练集的标记划分。','',
        '## 同一 CD 验证集上的三阶段比较','',
        'PR-AUC 使用候选边微平均 PR 曲线的梯形面积，另存 AP。所有可行对称端点都是正例。F1 按单键与无边的 logit 差大于 0 计算。整树要求缓存选定的每条参考边都大于 0。',
        '方向仅在参考边上统计。预测前 k 个联合方向中存在端头误差不超过最优值加 0.05 Å 的组合，即算命中。平均误差按每条边双端 RMS 取均值，总 RMS 对所有端头一起计算。']
    def line(name,scope,m):
        return f"|{name}|{scope}|{m['count']}|{m['pr_auc']:.4f}|{m['f1']:.4f}|{m['tree']:.2%}|{m['top1']:.2%}|{m['top3']:.2%}|{m['mean_tip_A']:.3f}|{m['rms_A']:.3f}|"
    header=['','|模型或口袋|分组|样本|PR-AUC|F1|整树|Top-1|Top-3|均值 Å|总 RMS Å|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    names=dict(all='全体',seen='已见',unseen='严格未见')
    labels={'C0':'冻结 C0','Stage1':'GEOM 零样本','C1':'微调 C1'}
    for t,models in res['comparison'].items():
        lines+=['',f'### t={t}']+header
        for scope in models['C1']:
            for k,v in models.items():lines.append(line(labels[k],names.get(scope,'N='+scope),v[scope]))
        a,b=[models[k]['unseen'] for k in ('C0','C1')]
        lines+=['',f"严格未见组 C1 相对 C0 的整树可选率变化为 {(b['tree']-a['tree'])*100:+.2f} 个百分点，PR-AUC 变化为 {b['pr_auc']-a['pr_auc']:+.4f}，方向 Top-1 变化为 {(b['top1']-a['top1'])*100:+.2f} 个百分点。"]
    lines+=['','## Test B 口袋消融','',
        '固定同一噪声姿态。打乱时按父体错位，排除同父体和相同口袋哈希。输出改变表示模型对口袋敏感，正常口袋的分数优势另行比较。']
    for t,modes in res['ablation'].items():
        lines+=['',f'### t={t}']+header
        for k,n in [('normal','真实'),('null','无口袋'),('shuffled','跨父体打乱')]:
            for scope in ['all','unseen']:lines.append(line(n,names[scope],modes[k][scope]))
        for k in ['null','shuffled']:
            p=modes[k]['paired'];m=modes[k]['all']
            lines+=['',f"相对 {k}，正常口袋的全体综合分变化为 {modes['normal']['all']['score']-m['score']:+.5f}，平均绝对边分差为 {p['mean_abs_logit_delta']:.4f}，首选方向改变率为 {p['direction_switch']:.2%}。"]
    lines+=['','正常口袋在两个时间点的全体边 PR-AUC 都高于无口袋和打乱口袋。方向预测对口袋变化敏感，但真实口袋的方向 Top-1 优势很小，且在部分分组中反转。','',
        '## 验证集阈值','',
        '两个时间点的最高分都出现在扫描下界 −2，区间仅适用于本次网格。低噪下从 0 降至 −1.5，连通率由 72.91% 升至 93.82%，选中边中的假边从 4.59% 升至 6.20%。中噪下即使达到网格最高分，仍有 42.97% 的选中边为假边。暂不建议把同一阈值套用到整条扩散轨迹。','',
        '将单键相对无边的 logit 差与阈值比较。用 OPEN 逐边检查容量、模式与可桥接性。推荐区间取连通率与选边精确率的调和均值在峰值 0.01 内的连续区段。该扫描未改变闭环原生阈值。']
    for t,s in res['thresholds'].items():
        lines+=['',f"t={t} 建议区间 [{s['interval'][0]:.2f}, {s['interval'][1]:.2f}]，峰值阈值 {s['peak']['threshold']:.2f}。",'',
                '|阈值|连通率|已选假边占比|全负例误报率|参考整树|','|---:|---:|---:|---:|---:|']
        for p in s['points']:
            lines.append(f"|{p['threshold']:.2f}|{p['connected']:.2%}|{p['selected_false_fraction']:.2%}|{p['negative_fpr']:.2%}|{p['tree']:.2%}|")
    lines+=['','## 真实 3D 闭环','',
        '严格未见的 32 个不同父体，三档各 11、11、10 个。单种子 14317，两头共享先验。OLD18_TREE_OPEN 主过程连通且未成功时才触发 T15_ORIGNOISE 与 W1，采用成功或最小非键距离严格改善的结果。',
        '二维拓扑按去立体标记的裸核分子规范 SMILES 一致计分。失败保留在分母。physical 与 success 沿用 v5 组装自检定义，不能据此推断活性。','',
        '|模型|分组|数量|连通|physical|success|二维拓扑正确|触发 W1|','|---|---|---:|---:|---:|---:|---:|---:|']
    for k,v in res['sampling'].items():
        for scope in ['全体','2-3','4-6','7+']:
            rows=[r for r in v['rows'] if scope=='全体' or r['stratum']==scope]
            vals='|'.join(f"{sum(r[m] for r in rows)/len(rows):.2%}" for m in ('connected','physical','success','topology'))
            lines.append(f"|{k}|{scope}|{len(rows)}|{vals}|{sum(r['W1_steps']>0 for r in rows)}|")
    if 'postflight' in res:
        lines+=['','### 精修和失败分解','',
            '|模型|主过程成功|采用 W1|最终成功且拓扑正确|碰撞未通过|跨片段距离小于 1.10 Å|目标键长偏差超过 0.35 Å|方向未通过|',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
        for k,c in res['postflight']['trajectories'].items():
            lines.append(f"|{k}|{c['main_success']}|{c['adopted']}|{c['success_and_correct_topology']}|{c['failed_collision_ok']}|{c['failed_ok_overlap']}|{c['failed_ok_target']}|{c['failed_ok_direction']}|")
        lines+=['','每列为 32 例中满足该条件的数量，失败项可重叠。两头在精修后各增加 7 例成功。C1 的碰撞和键长偏差更常见，这些现象不能单独确定失败原因。','',
            '## 运行核验','',
            '- 使用用户确认的可见编号 4，PyTorch 仅见一张卡。编号 6 的驱动查询结果指向另一张卡，未在该卡上计算。两次运行均按 GPU 4 的完整 UUID 核对，结束后进程已退出。',
            '- 主库启用 2,183 个裸核。抽检 131 条参考边全部命中，得到 485 个含对称端点的正例。两模式各做 3 次变换，FP64 解码最大差 3.89 × 10⁻¹⁶，规范化坐标后 FP32 端到端最大差 0。丢口袋后扰动蛋白差为 0，拼批最大差 1.21 × 10⁻⁵。冻结编码器无梯度，所有含参数子模块的梯度范数非零且有限。',
            '- 两阶段含例行验证合计用时约 7 小时 19 分。原作业在 C0 精修时误将精修起点与随机先验比较，触发断言并退出。修复后核对主轨迹从先验出发、W1 从主轨迹终态出发。恢复作业使用原权重与原面板，32 条 C0 主轨迹的终态、输出图和评分均复现。两次作业之间的等待计入总用时。',
            '- 逐步日志、18 轮双时间点验证、最佳权重哈希、64 条主轨迹和 31 条精修轨迹均经独立核对。详见 POSTFLIGHT.json，首次中止记录保留在 incident_3d/。']
    lines+=['','诊断仅涵盖验证缓存中可表示的参考树，32 例单种子抽检的差异不能直接外推。详细逐轮结果、消融分层和采样逐例记录见 RESULTS_C1.json。']
    save(JOB/'REPORT_V6_2C_LINKER_ZH.md','\n'.join(lines)+'\n')

if __name__=='__main__':
    report(read(JOB/'RESULTS_C1.json'))
