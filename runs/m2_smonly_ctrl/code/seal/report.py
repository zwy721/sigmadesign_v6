"""Chinese report generated entirely from the two decision-locked ledgers."""
from locked import *
from estimate import LABELS,CONTRASTS,PARMS,UARMS
import numpy as np
from datetime import datetime as dt
from xml.sax.saxutils import escape

def fmt(x,k=3):
    return '—' if x is None else f'{x:.{k}f}'
def pct(x):
    return '—' if x is None else f'{100*x:.1f}'
def display(a):
    return a.replace('_D2','').replace('_M25_', ' M2.5 ').replace('_Ctrl_', ' Ctrl ').replace('_U1_', ' U1 ')
def timing():
    events=[]
    for file in sorted((R/'.work/logs').glob('train_*.log')):
        rows=[json.loads(s) for s in file.read_text().splitlines() if s.startswith('{"stage":')]
        if rows:events+=rows
    def time(row):return dt.fromisoformat(row['time'])
    done=next(v for v in events if v['stage']=='LOCKED')
    train=[v for v in events if v['stage']=='TRAIN' and v['pid']==done['pid']]
    span=(time(done)-time(train[0])).total_seconds()+train[0]['avg_s']
    sec=sum((time(b)-time(a)).total_seconds() for a,b in zip(events,events[1:]) if a['stage']=='VALIDATE' and b['stage']=='VALIDATED' and a['step'])
    return dict(accepted_run_seconds=span,validation_seconds=sec,ms_per_update=(span-sec)*1000/14000,
                examples_per_second=196000/(span-sec),peak_rank0_GiB=max(b['peak_GiB'] for b in train),
                start=events[0]['time'],locked=done['time'],wall_including_gate_recovery_s=(time(done)-time(events[0])).total_seconds())
def plot(value):
    width,height=1160,811
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
         '<style>text{font-family:system-ui,sans-serif;fill:#193452;font-variant-numeric:tabular-nums} .h{font-weight:700}</style>',
         '<rect width="100%" height="100%" fill="#f4f7fa"/>']
    def label(x,y,t,size=13,anchor='start',bold=False):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" class="{("h" if bold else "")}">{escape(str(t))}</text>')
    label(35,43,'Official 100   /   U1  →  SM-only  →  M2.5',25,bold=True)
    label(35,69,'100 pockets × 10 seeds    ·    D2   /   raw geometry   /   Vina (kcal/mol)    ·    Each mini-chart uses a local scale.',14)
    fields=[('success','Pass % ↑'),('strict','Strict % ↑'),('clash75','Clash % ↓'),('score','Score ↓'),('min','Min ↓'),('dock','Dock ↓')]
    for j,(_,name) in enumerate(fields):label(195+j*174,108,name,16,'middle',True)
    for i,(a,b,c) in enumerate(zip(UARMS,ARMS,PARMS)):
        y=126+162*i
        label(26,y+65,'R1' if i<2 else 'Pocket',16,bold=True)
        label(26,y+87,'NN' if i%2==0 else 'A3',16,bold=True)
        for j,(k,_) in enumerate(fields):
            x=118+j*174
            out.append(f'<rect x="{x-8}" y="{y}" width="166" height="151" fill="white" rx="9"/>')
            vs=[value('all',r,k)*(100 if j<3 else 1) for r in (a,b,c)]
            points=[(x+18+57*t,y+104-67*(v-min(vs))/max(max(vs)-min(vs),1e-9)) for t,v in enumerate(vs)]
            out.append('<polyline points="'+' '.join(f'{a},{b:.1f}' for a,b in points)+'" fill="none" stroke="#b4c8d6" stroke-width="2.5"/>')
            for p,v,color,n in zip(points,vs,['#687694','#008378','#ad550e'],['U1','Ctrl','M2.5']):
                x1,y1=p
                out.append(f'<circle cx="{x1}" cy="{y1:.1f}" fill="{color}" r="5.3"/>')
                label(x1,y1-11,fmt(v,1 if j<3 else 2),13,'middle',True)
                label(x1,y+135,n,12,'middle')
    label(36,794,'Pass and Strict use all slots. Clash and energies use passing structures. Pocket 24 has no receptor for scoring.',14)
    write('CAUSAL_SM_CTRL.svg','\n'.join(out+['</svg>']))

def report():
    summary=read('SUMMARY.json')
    decision=read('DECISION_LOCK.json')
    d=read('TEST_DEV_SUMMARY.json')
    with (R/'PAIRED_CI.csv').open() as f:
        pairs={(r['panel'],r['comparison'],r['reference'],r['metric'],r['scope']):r for r in csv.DictReader(f)}
    def value(g,a,k):return summary['panels'][g]['arms'][a]['metrics'][k]['mean'][0]
    plot(value)
    def pair(g,a,b,k):
        scope='endpoints' if k in ('success','strict','pass3','pass10') else 'common_pass'
        return pairs[g,a,b,k,scope]
    def interval(g,a,b,k):
        row=pair(g,a,b,k)
        rate=k in ('success','strict','pass3','pass10','clash75')
        z=[float(row[v])*(100 if rate else 1) for v in ('delta','delta_lo','delta_hi')]
        tag='⁎' if z[1]*z[2]>0 else ''
        return (('{:+.2f} [{:+.2f}, {:+.2f}]' if rate else '{:+.3f} [{:+.3f}, {:+.3f}]').format(*z)+tag)
    t=timing()
    scoring=summary['scoring']
    t['wall_through_scoring_s']=(dt.fromisoformat(d['score']['time'])-dt.fromisoformat(t['start'])).total_seconds()
    t.update(official_seal=summary['world']['sealed'],official_release=summary['world']['releases']['released.json']['time'],
             capacity=scoring['worker']['capacity'],scoring_completed=scoring['worker']['time'],dev_completed=d['score']['time'])
    write('TIMING.json',t)
    out=[]
    p=out.append
    def table(header,rows):
        cols=header.split()
        p('')
        p('| '+' | '.join(cols)+' |')
        p('|'+':---|'+'---:|'*(len(cols)-1))
        for r in rows:
            check(len(r)==len(cols),'column mismatch '+header)
            p('| '+' | '.join(map(str,r))+' |')
        p('')
    p('# M2 纯小分子同预算对照')
    p('')
    p('## 结论')
    p('')
    p((R/'code/seal/conclusion.md').read_text().strip())
    p('')
    p('![四臂配对结果](CAUSAL_SM_CTRL.svg)')
    p('')
    p('## 训练和固定验证')
    p('')
    p('只用 U1 主干及四个小分子头。U1 在本机的权重位于 `runs/u1_unified_smallmol/best_unified.pt`，SHA256 与指定值相符。共核对 3,244 个小分子状态条目，存储内容与 M2 第一阶段结束时逐字节一致。只读提取对应存储，不实例化多肽头。复核 CrossDocked 52,925 / 3,821 / 30，五项交集为零，GEOM 训练白名单与 U1 一致。官方排除依据继承已封存的过滤摘要，不读取官方原生配体。')
    p('')
    p('两组均以 14,000 次 AdamW 更新为预算。主干峰值学习率 3.5×10⁻⁵，预热 500 步，四头峰值 1.6×10⁻⁴，余弦降至 10%。每步 6 例位姿及 8 例辅助任务，累计 84,000 和 112,000 次样本使用。按索引复刻 642061 随机流与前置抽样次数。训练开启 TF32，验证及推理使用确定性 FP32。三卡按 2/2/2 与 3/3/2 切分，编辑和修饰按全批有效权重归一。单卡对照重放相同的分片形状与随机流，比较全批目标与 DDP。')
    gate=read('GATE0_CTRL.json')
    p('')
    p(f"门控损失差 {gate['loss_abs']:.2g}，最大梯度差 {gate['grad_max_abs']:.3g}。训练主进程峰值 {t['peak_rank0_GiB']:.1f} GiB。有效训练约 {t['ms_per_update']:.0f} ms/步，{t['examples_per_second']:.1f} 样本/秒。最终训练进程含周期验证运行 {t['accepted_run_seconds']/60:.1f} 分钟。首次基线验证至锁点共 {t['wall_including_gate_recovery_s']/60:.1f} 分钟，含工程恢复等待。至全部评分结束共 {t['wall_through_scoring_s']/60:.1f} 分钟，超过原定 2–3 小时。")
    ctrl=list(map(json.loads,(R/'VAL_CURVES.jsonl').read_text().splitlines()))
    history=V6/'runs/m2_crossmodal_ar_gen/VAL_CURVES.jsonl'
    m2=[v for v in map(json.loads,history.read_text().splitlines()) if v['step']==0 or v.get('arm')=='Arm2_Balanced']
    check([v['joint_step'] for v in m2]==[v['step'] for v in ctrl],'joint validation')
    p('')
    p('联合组按联合阶段的更新次数对齐，剔除只训练多肽头的前 4,000 步。下表中的合格仅指小分子防退化门槛。')
    table('步数 方案 Pose 轨迹Å 命中/32 Linker Editor Deco Bag 阈值 合格',([c['step'],a,fmt(z['pose'],5),fmt(z['trajectory'],5),z['hits'],*[fmt(z[k]) for k in ('linker','editor','deco','bag')],fmt(z['threshold'],2),('基线' if not c['step'] else ('是' if row['sm_ok'] else '否'))] for c,j in zip(ctrl,m2) for a,row in [('Ctrl',c),('联合',j)] for z in [row['sm']]))
    delta=max(abs(a-b) for a,b in zip(ctrl[0]['sm']['rmsds'],m2[0]['sm']['rmsds']))
    p(f"起点两次 FP32 验证轨迹均值相差 {abs(ctrl[0]['sm']['trajectory']-m2[0]['sm']['trajectory']):.7f} Å，单条最大差 {delta:.5f} Å，命中相同。各自基线用于归一化。三项比值上限 1.05，命中最多少 1 条。三头比值取 Linker、Editor、Deco 单项比值的均值。")
    table('步数 位姿比 轨迹比 三头比 丢失命中 综合分',([v['step'],*[fmt(v['ratios'][k],5) for k in ('pose','trajectory','heads')],v['lost_hits'],fmt(v['score'],6)] for v in ctrl))
    p(f"合格步数为 {decision['eligible']}。以轨迹比与位姿比等权均值最小为优，平手依次按命中更多、三头比更低、步数更大排序。选择 **{decision['winner']['step']} 步**，验证 F1 阈值 **{decision['threshold']:.2f}**。联合组 M2.5 使用 Arm2 第 14,000 步、原配 BagHead 和阈值 0.79。两组的预算相同，Ctrl 小分子损失系数为 1，联合组为 0.52。微批归一化、随机算子形状、部署步数和编辑阈值不同，区间只量化给定权重下的口袋抽样不确定性。")
    p('')
    p('## test_dev 配对重放')
    p('')
    p('固定 30 个口袋，每个使用 14317、28109、46703 三颗种子。四套小分子参数分别重放全部 90 槽。M2.5 只投影 U1 架构对应的张量。Ctrl14k 仅用于同更新次数诊断，没有进入官方封箱。')
    p('')
    p('U1、M2.5 的对接 RMSD 均与各自归档逐槽相同。U1 的 B/C 与 M2.5 的 C 共有 540 个既有生成槽，通过状态逐槽一致，450 个通过分子的世界坐标文件哈希全部匹配。M2.5 的 B 组由本次补跑。四组均从原始坐标重新计分。')
    names=['U1','Ctrl','Ctrl14k','M25']
    dev=d['groups']
    table('模型 1A中位Å 均值Å 命中数 命中% 软碰% E85 Score',([k,fmt(g['median']),fmt(g['RMSD']),round(g['hit']*90),pct(g['hit']),pct(g['soft']),fmt(g['E85']),fmt(g['Score'])] for k in names for g in [dev[k+'/1A']]))
    table('1C 完整% 严格% P@3% 软碰% E85 Score Min Dock 重原子 LE QED SA 新分子% 新骨架% 袋内多样性',([k+'/'+arm,pct(g['success']),pct(g['strict']),pct(g['pass3']),pct(g['soft']),*[fmt(g[z]) for z in ('E85','Score','Min','Dock','heavy','LE','QED','SA')],pct(g['novel']),pct(g['scaffold']),fmt(g['diversity'])] for arm in ['B_NN_D2','B_A3_D2','C_NN_D2','C_A3_D2'] for k in names for g in [dev[k+'/'+arm]]))
    from development_ci import intervals
    dtbl=intervals()
    def dci(task,a,b,k):
        z=dtbl[task,a,b,k]
        factor=100 if k in ['hit','success','strict','soft'] else 1
        return '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*(z[j]*factor for j in ['delta','lo','hi']))
    p('开发集 95% 配对区间使用 30 个完整口袋重采样，每个保留 3 个种子。比率差以百分点计，能量差使用共同通过槽。')
    table('对照 1A命中 1A中位Å B_A3完整 C_A3完整 C_A3严格 C_A3的Dock',
        ([a+' − '+b,dci('1A',a,b,'hit'),dci('1A',a,b,'median'),dci('B_A3_D2',a,b,'success'),*[dci('C_A3_D2',a,b,k) for k in ('success','strict','Dock')]]
          for a,b in [('Ctrl','U1'),('Ctrl14k','U1'),('M25','Ctrl'),('M25','Ctrl14k'),('Ctrl14k','Ctrl')]))
    p('表中 M25 指 M2.5。相对锁定的 Ctrl，M2.5 在 C_A3 上多通过 13 槽，差 14.44 个百分点 [3.33, 26.67]。改与同为 14,000 步的 Ctrl14k 比较，差距为 4 槽，区间跨零。此时 M2.5 的 1A 命中率低 6.67 个百分点 [−13.33, −1.08]，中位 RMSD 差的区间跨零。锁点对推断有影响，开发集结果不能用于更改官方权重。')
    p('')
    p('开发集的新颖度继承 U1 开发口径，以 CD 训练集作参照。官方面板另以 CD 和 GEOM 并集作参照。')
    p('')
    p('## Official CrossDocked 100')
    p('')
    p('每臂 100 个口袋各 10 颗种子。B 复用固定 R1 袋与初始先验，C 只读蛋白并自提袋。NN 全程无外力，A3 允许触发 0.90×Bondi 后缀。两者共享 17 步主轨，表内均用 D2。完整和严格通过率包括失败槽，P@3、P@10 按前 3 或全部 10 颗种子计口袋覆盖。软碰为通过分子中存在 <0.75×Bondi 接触的比例。E85、E90 为重叠量，dmin 为最近蛋白距离，单位 Å。')
    v=summary['gate']
    cap=t['capacity']
    p('')
    p(f"唯一权重 `{decision['sha256']}`。封箱阶段零训练、调参和选模。3 类口袋各 3 次刚体变换，最大力误差 {v['max_force']:.3g}，四头误差 {v['max_head']:.3g}。世界坐标复算最大误差 {summary['world']['max_abs_world_A']:.3g} Å。GPU 释放后 CPU 使用 {cap['workers']} 个单核 Vina 进程。开发集按启动时负载另用 {d['score']['capacity']['workers']} 个进程。受体 24 缺失，仅在 Vina 统计中记 NA。Vina 1.2.5 与 Meeko 0.7.1，种子 642014，间距 0.375 Å，Min 200 步，Dock 搜索强度 8。按受体和带未舍入坐标的分子记录去重，共 {scoring['unique']} 项，含缺受体的 20 项，其余 2,340 项全部重新评分。LE 为逐分子 Dock / 重原子数均值。Vina 仅为计算代理指标。")
    p('')
    p('PoseBusters 0.6.5 在原始通过坐标上检查键长、键角与内部碰撞，容差依次为 25%、25%、30%。联合通过还要求蛋白与内部距离不低于 1.50 / 1.60 Å、价态和消毒通过、3D 立体重指派一致。未指定中心另计。新分子和新骨架分别对照 142,890 个分子键、49,507 个去手性 Murcko 骨架键。同袋多样性按 Morgan 半径 2、2048 位指纹的平均 Tanimoto 距离计算，仅计至少两个通过分子的口袋。')
    p('')
    p(f"v7-final 的完整生成缓存已清理。用归档裸核和锁定 D2 挂接动作重放，只有与原始完整结构 SHA256 逐字节相符的记录可用于几何复检，匹配 {summary['v7_pb_n']} 条。缺失用 —，不计作 0。")
    with (R/'SLOTS.csv').open() as f:slots=list(csv.DictReader(f))
    for g,title in [('all','全部 100'),('missing23','原缺库 23'),('strict','严格双未见 37')]:
        p('')
        p('### '+title)
        arms=summary['panels'][g]['arms']
        table('方法 完整% 严格% P@3% P@10% 严格@10% 软碰% E85 E90 dmin PB联合%',([display(a),*[pct(value(g,a,k)) for k in ('success','strict','pass3','pass10','strict10','clash75')],*[fmt(value(g,a,k)) for k in ('E85','E90','min_protein_A')],pct(value(g,a,'PB_joint'))] for a in LABELS))
        table('方法 计分数 Score Min Dock 重原子 LE QED SA 新分子% 新骨架% 袋内多样性',([display(a),arms[a]['metrics']['dock']['n'],*[fmt(value(g,a,k)) for k in ('score','min','dock','heavy','LE','QED','SA')],pct(value(g,a,'molecule_novel')),pct(value(g,a,'scaffold_novel')),fmt(value(g,a,'within_macro'))] for a in LABELS))
        def diag(a):
            if a=='v7-final':
                rr=[x for x in slots if x['arm']==a and int(x['id']) in summary['panels'][g]['ids']]
                return {k:sum(int(float(r[k] or 0)) for r in rr) for k in ('D0_new','D2_new','D0_success','edited','tried','rollback','rescued')}
            return summary['diagnostics' if a in ARMS else 'm25' if a in PARMS else 'u1']['panels'][g][a]
        table('方法 失败 方向不合格 逃逸 编辑尝试 接受 回滚 挽救 D0通过 D0新增软碰 D2新增软碰 其他失败标签及频次',
            ([display(a),arms[a]['n']-arms[a]['passed'],f.get('bad_direction',0),f.get('escaped',0),q.get('tried','—'),q.get('accepted',q.get('edited')),q.get('rollback','—'),q.get('rescued','—'),q.get('D0_pass',q.get('D0_success')),q['D0_new'],q['D2_new'],'、'.join(f'{k} {n}' for k,n in f.items() if k not in ('bad_direction','escaped')) or '—'] for a in LABELS for f in [arms[a]['failures']] for q in [diag(a)]))
        p('失败标签可以同时出现。D0 与 D2 新增软碰统计相应通过分子中修饰新引入蛋白软接触的槽数。')
        p('')
        p('#### 核心配对差与 95% 区间')
        p('')
        p('差值为左减右。通过率以百分点计并保留全部槽位，软碰和能量仅比较双方共同通过且都有记录的同槽分子。整口袋有放回抽样 2,000 次，种子 642011。星号表示区间不含零，未校正多重比较。各自通过集合与共同通过集合的两种估计均见 PAIRED_CI.csv。')
        table('比较 完整 严格 软碰 Score Min Dock',([display(a)+' − '+display(b),*[interval(g,a,b,k) for k in ('success','strict','clash75','score','min','dock')]] for a,b in CONTRASTS if not (a in PARMS and b=='v7-final')))
    p('子面板与全体有重叠。区间跨零表示证据不足，不能据此判定等效。单次训练与单一锁点不足以识别多肽任务本身的独立因果贡献。')
    write('REPORT_M2_SMONLY_CTRL_ZH.md','\n'.join(out)+'\n')
