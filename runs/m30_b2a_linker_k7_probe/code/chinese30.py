from safety import *

def render(checks,summary,ci):
    d=read('DECISION_LOCK.json')
    j=d['step']
    vals=read('VALIDATION.json')
    v0,v=vals[0],next(x for x in vals if x['step']==j)
    def pct(x):return f"{x:.2f}%" if x is not None else '缺失'
    def val(x):return f"{x:.2f}" if x is not None else '缺失'
    def comparison(name):
        q=next(r for r in ci if r['metric']=='joint' and r['comparison']==name)
        return f"{q['delta']:+.2f} 个百分点，95% CI [{q['lo']:.2f}, {q['hi']:.2f}]，新增 {q['increased_count']} 槽，丢失 {q['decreased_count']} 槽"
    g=read('GATE0.json')
    late=read('LATE_CHANGES.json')
    tr=checks['earlylock']
    a,b=summary['D1_B2a'],summary['D2_B2a']
    base=summary['D2_B1']
    early=summary['D2_B2a_earlylock']
    t=['# B-2a 高片段数连接头与末段改边实验','',
        f"**{checks['decision']}**。唯一入选权重为第 {j} 步 EMA。D1 严格联合通过 {a['joint']}/90，条件通过率 {pct(a['conditional_pct'])}。D2 严格联合通过 {b['joint']}/90，方向失败 {b['bad_direction']} 槽。",'',
        f"D1 两项护栏均通过。D2 相对 B1 仅增加 {b['joint']-base['joint']} 槽，方向失败减少 {base['bad_direction']-b['bad_direction']} 槽，未达到部分收益所需的 27 槽或减少 5 槽。建议保留 B-1 和默认刷新。若继续验证 B-2b，优先从 B-1 测试跨片段相互作用，同时跟踪连接过短和严重重叠。",
        '',
        '## 配对结果','',
        '| 组别 | 内部门控 | 严格联合 | 条件 PB | 方向失败 | 逃逸 | Score | Min | Dock |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,q in summary.items():
        t.append(f"| {name} | {q['success']}/90 | {q['joint']}/90 | {pct(q['conditional_pct'])} | {q['bad_direction']} | {q['escaped']} | "+
            ' | '.join(val(q[k+'_success_mean']) for k in ['Score','Min','Dock'])+' |')
    t.extend(['','PoseBusters 0.6.5 在原始世界坐标检查 22 项，缺失或失败均不通过。严格联合要求内部门控与全部 22 项同时通过。条件率分母为内部成功槽。Vina 1.2.5 采用种子 642014，均值仅含内部成功且能量可用的槽，单位 kcal/mol，各项分母见汇总表。',''])
    for name in ['D1','D2']:
        for ref in ['B1','M25']:
            t.append(f"- {name} 相对 {ref} 的联合差为 "+comparison(name+'_B2a_minus_'+name+'_'+ref)+'。')
    t.extend(['',f"D2 中 B-1 到 B-2a 的连接过短由 {base['short']} 增至 {b['short']} 槽，严重重叠由 {base['hard_overlaps']} 增至 {b['hard_overlaps']} 槽，断连由 {base['disconnected']} 增至 {b['disconnected']} 槽。失败原因可重叠。D1 有 1 个结构的 PB 检查缺值，按未通过计。"])
    t.extend(['','采用 30 口袋整组配对重采样，每个口袋保留三个种子，重复 2,000 次，种子 642011。D1 要求至少 69 槽且条件 PB 至少 88%。过线后，D2 至少 32 槽且相对 B1 的区间下界大于零才判 Go。其余结果按预登记的 27–31 槽或方向失败不超过 21 槽判断部分收益。','',
        '## 末段改边','',
        '早锁组在第 10 步后冻结主轨边集合，第 17 步仅在固定边上重选端口。A3 后缀与 D2 装饰不变。相对默认刷新，'+comparison('D2_B2a_earlylock_minus_D2_B2a')+'。',
        '默认主轨中，相邻刷新时刻的边集合发生变化的槽数如下。'+ '、'.join(k.removeprefix('change_').replace('_','→')+' 为 '+str(v) for k,v in late['changes'].items())+'。'])
    for key,title in [('1','边集合有变化'),('0','边集合未变')]:
        q=late['step10_to_terminal'].get(key)
        if q:t.append(f"按默认轨迹的第 10 步和终点比较，{title}的 {q['n']} 槽中，早锁使严格联合通过数从 {q['base']} 变为 {q['early']}，新增 {q['gained']} 槽，丢失 {q['lost']} 槽。")
    t.append('早锁同时取消第 12、14、16 步的端口刷新并限制终点换边。即使第 10 步与终点的边相同，中间端口和受力轨迹也可能不同，因此不能把全部差异归因到终点换边。')
    def effect(k):
        q=next(r for r in ci if r['metric']==k and r['comparison']=='D2_B2a_earlylock_minus_D2_B2a')
        return f"{b[k]}→{early[k]} 槽，差值 {q['delta']:+.2f} 个百分点，95% CI [{q['lo']:.2f}, {q['hi']:.2f}]"
    t.append('早锁减少了断连（'+effect('disconnected')+'），但增加了分子内绝对碰撞（'+effect('absolute_intra_clash')+'）。两项均为探索性比较。严格联合差的区间包含零，现有数据不足以确认末段换边是独立瓶颈。')
    if tr['triggered']:
        t.append('达到追加条件。B1 早锁相对原 B1 的联合差为 '+comparison('D2_B1_earlylock_minus_D2_B1')+'。')
    else:t.append(f"净变化 {tr['delta']:+d} 槽，未达到增加 3 槽的门槛，跳过 B1 早锁。")
    t.extend(['','## 训练和选模','',
        'B-1 起点为 ema_5000。原 GEOM 名单为空，获准从训练分区重建白名单。137,048 条中剔除涉及 9 个 PB428 键的 10 条，保留 137,038 条。CD 训练集 27,784 条，复核交集均为零。未访问封存集。',
        f"首轮串行压测未达标，正式训练保持 0 步直至重新通过门控。最终门控的混合批均时为 {g['mixed_step_s']:.3f} 秒。仅更新 LinkerHead，{checks['weights']['nonlinker_tensors']} 个非连接头张量与起点逐一比对 SHA256，变化 0 个。未重跑 PB308 和片段生长。",
        f"固定 VL1 前 128 例，VL2 从 310 个高片段数样本中锁定 128 个，各取 5 个刷新时刻。VL1 上限为 {d['vl1_max']:.6f}，在合格 EMA 中按 VL2 原损失最低选模。仅当距最小值小于 0.001 时优先考虑边 F1，再选较早步数。",'',
        '| 指标 | 起点 | 入选 EMA |','|---|---:|---:|'])
    for key in ['vl1_linker_loss','vl2_linker_loss','vl2_hard_loss','vl2_edge_f1','vl2_connected_rate','vl2_port_dir_acc']:
        t.append(f"| {key} | {v0[key]:.6f} | {v[key]:.6f} |")
    t.append(f"| 低噪声端口方向准确率 | {v0['vl2_low']['port_dir_acc']:.6f} | {v['vl2_low']['port_dir_acc']:.6f} |")
    stats=read('FIT_STATS.json')
    t.extend(['',f"经确认，纯训练上限由 45 分钟改为 100 分钟。卡 6 仅用于首轮门控，正式实验在物理卡 4 上重新通过完整门控。4,000 步纯训练耗时 {stats['seconds']/60:.2f} 分钟，64,000 个样本中有 {stats['high_k']:,} 个高片段数样本。训练时间分布按实际刷新时刻微抖动、低噪对数均匀、中高噪均匀三项混合，验证保持确定性 FP32。",
        '8 个候选的 VL2 原损失均高于起点，选模只比较合格的训练后 EMA。端口方向准确率以所有预测端点为分母，出口与对侧锚点方向余弦达到 0.35 计为正确。'])
    return '\n'.join(t)+'\n'
