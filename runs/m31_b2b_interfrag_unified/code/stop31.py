"""Publish only verified measurements taken before the mandatory stop."""
from audit31 import *
import ast,io,re
verify()
g=read('GATE0.json')
check(not g['passed'] and g['stage']=='NOISY_AND_PRODUCTION' and g['training_steps']==0,'wrong stage')
check(not any(TMP.glob('ema_*.pt')) and not (TMP/'progress.json').exists(),'unexpected training')
a=g['equivariance_attribution']
full,zero=g['equivariance']
check(g['reason']=='equivariance full_cut' and g['canaries']==6 and g['start']==W_SHA and g['rows']==ROWS,'gate')
check(a['off']==a['on_zero'] and a['zero_minus_off']==dict(force=0.,h=0.),'attribution')
for r in [full,zero]:
    check(not r['raw_pass'] and max(r['raw']['force'],r['raw']['h'])>=1.e-4,'raw result')
    check(r['production_pass'] and len(r['production'])==3 and all(max(p['force'],p['h'])<1.e-4 for p in r['production']),'production')
    check(all(p['n']==p['n_rot']==r['original']['n']>0 for p in [r['raw'],*r['production']]),'edge count')
    check(all(r[k]['minimum']>1.e-4 and r[k]['le_1e4']==0 for k in ('original','rotated')),'lengths')
check(len(g['parity'])==6 and all(row['n']>0 and row['force']==row['h']==0. for row in g['parity']),'parity')
check(g['frozen_changed']==0 and len(read('FROZEN_SHA256.json'))==3205,'frozen')
check([sum(v>0 for v in u.values()) for u in g['wake']]==[8,41],'wake')
cfg=dict(physical=4,gpu_uuid=CARD,CUDA_VISIBLE_DEVICES='4',checkpoint=W_SHA,rows_sha=ROWS,
    status='stopped in Gate-0',gate_code=sha(R/'code/gate.sha256'),cutoff_A=5.,scale=2.7,
    calibration=g['calibration'],target_parameters=g['numel'],planned_steps=4000,executed_steps=0,
    max_training_hours=6,pose=16,linker=8,pose_microbatch=4,linker_reg=.25,ema=.996,lr=.0003,clip=1.,warmup=300,
    masks=sha(R/'V2_PARTIAL_MASK.json'),vl2=VHASH,split=sha(R/'SPLIT_AUDIT.json'))
cfg.update(precision='FP32',equivariance=dict(t=.12,noise=642411,rotations=[642701,642702],
    production_rotations=[[642801,642802,642803],[642811,642812,642813]],strict_max=1e-4,minimum_length_exclusive=1e-4))
write('CONFIG.json',cfg)
reason='STOP_GATE0_EQUIVARIANCE'
write('DECISION_LOCK.json',dict(eligible=False,selected=None,decision=reason,gate=sha(R/'GATE0.json'),
    guard='stop before training',baseline_retained='B-1 ema_5000',seal_authorized=False))
write('VALIDATION.json',dict(status='not_run',reason=reason,checkpoints=[]))
checks=dict(passed=False,decision=reason,training_steps=0,developed_slots=0,validation_run=False,checkpoint=None,
    gate_sha=sha(R/'GATE0.json'),config_sha=sha(R/'CONFIG.json'),frozen_sha=sha(R/'FROZEN_SHA256.json'),
    gpu_uuid=CARD,official_access=False,full_PB308_access=False,canaries=6,reason='noisy raw SO(3) force and scalar errors exceed 1e-4 for both cut modes',
    unrun=['memory','throughput','training','validation','paired acceptance','seal decision'],
    gate0_passed=False,raw_passed=False,production_passed=True,route=None)
# The unmasked inputs and original B-1 are independent of the masked center fix.
if not (R/'BASELINE_CONTROLS.json').exists():
    folder=TMP/'centroid_bug'
    fixed(folder/'DIAGNOSTIC.json','49dedc38f6065883514fa2caaac6f303264bf9095b0543173013b4b0c723d1ae')
    v=read(folder/'DIAGNOSTIC.json')
    fixed(folder/'GATE0.json',v['gate_sha'])
    check(v['input_sha']==read('GEOMETRY_AUDIT.json')['input_sha'] and v['full_cut']['edges']==full['original'],'same full graph')
    check(read(folder/'GATE0.json')['equivariance_attribution']['off']==a['off'],'same B-1')
    raw=v['full_cut']['raw']
    write('BASELINE_CONTROLS.json',dict(source='independent pre-fix B-1 only, full_cut bypasses hidden-center updates',
        diagnostic_sha=sha(folder/'DIAGNOSTIC.json'),input_sha=v['input_sha'],noise_seed=v['noise_seed'],
        rotation_seed=raw['seed'],model_seed=raw['model_seed'],clean_B1=a['off'],clean_controls=v['clean_off_controls'],
        t=v['t'],noisy_B1=raw['off'],noisy_controls=v['full_cut']['off_controls'],edges=raw['edges'],
        superseded_zero_cut_short_edges=v['zero_cut']['short']))
controls=read('BASELINE_CONTROLS.json')
check(controls['edges']==full['original'] and controls['clean_B1']==a['off'],'control integrity')
checks['baseline_controls_sha']=sha(R/'BASELINE_CONTROLS.json')
write('FINAL_CHECKS.json',checks)
buf=io.StringIO()
w=csv.writer(buf,lineterminator='\n')
w.writerow(['test','path','inter_edges','rotated_inter_edges','force_max','scalar_max','passed'])
for x in g['parity']:w.writerow(['parity',x['path'],x['n'],'',x['force'],x['h'],True])
for key in ['off','on_zero','on_woke','zero_minus_off','woke_minus_off']:
    w.writerow(['attribution','clean_'+key,'','',a[key]['force'],a[key]['h'],''])
w.writerow(['control','noisy_full_cut_B1','','',controls['noisy_B1']['force'],controls['noisy_B1']['h'],''])
rows=[]
for r in [full,zero]:
    for kind,vs in [('raw',[r['raw']]),('production',r['production'])]:
        f,h=[max(p[k] for p in vs) for k in ('force','h')]
        p=vs[0]
        w.writerow([kind,r['mode'],p['n'],p['n_rot'],f,h,r[kind+'_pass']])
        result='通过' if r[kind+'_pass'] else '未通过'
        coord='生产参考系' if kind=='production' else '原始坐标系'
        rows.append(f"| {r['mode']} | {coord} | {len(vs)} | {p['n']} / {p['n_rot']} | {f:.8g} | {h:.8g} | {result} |")
write('SUMMARY_B2B.csv',buf.getvalue())
table='\n'.join(rows)
attrib='\n'.join(f"| {k} | {a[k]['force']:.9g} | {a[k]['h']:.9g} |" for k in ('off','on_zero','on_woke','zero_minus_off','woke_minus_off'))
fallback=controls['clean_controls']['fallback_only']
noisy=controls['noisy_B1']
write('REPORT_B2B_INTERFRAG_ZH.md',f"""# B-2b 跨片段空间边复验

**Gate-0 未通过，训练 0 步。** 加噪后两种图均无零长边，生产参考系的 6 次检查全部通过。原始坐标系下，两种图的力和标量误差均超过 1e-4。按预登记规则停止，未执行显存和吞吐压测，无 4,000 步耗时估计。

## 加噪位姿上的硬门控

使用同一份 10 片段训练样本和扩散边缘采样，t = 0.12，噪声种子 642411。对一次性副本执行唤醒后，用 FP32 测量刚体变换前后力和标量的最大绝对误差。每次要求两项均小于 1e-4，且有向类型 10 边数不变且大于零。

| 拓扑 | 坐标系 | 次数 | 空间边数前 / 后 | 力 | 标量 h | 结果 |
|---|---|---:|---:|---:|---:|---|
{table}

完整切口和零切口的有向边总数分别为 {full['original']['total']} 和 {zero['original']['total']}。变换前后约化边长最小值分别为 {min(full[k]['minimum'] for k in ('original','rotated')):.8g} 和 {min(zero[k]['minimum'] for k in ('original','rotated')):.8g}。全部大于 1e-4。生产路径通过 net.production 在观测决定的局部坐标系中前向，将力转回世界坐标系。该路径通过不能代替原始坐标系检查。

## 原失败输入的归因

沿用 7f589b6 的未加噪完整切口图和旋转种子 642701。此处只作归因。差分项先将两个模型的输出逐点相减，再计算残差的等变误差。

| 对照 | 力 | 标量 h |
|---|---:|---:|
{attrib}

原版和零投影复现相同的 0.29048 力误差。上游在 60 条有效零长边上采用固定轴，类型 4 和 5 各 30 条。独立诊断中，只让这 60 条边的退化参考轴随刚体旋转，原版误差降至力 {fallback['force']:.7g}、标量 {fallback['h']:.7g}。固定轴解释了大部分偏差，仍有残余误差。

在相同 t = 0.12 的完整切口图上，原版 B-1 的力和标量误差分别为 {noisy['force']:.7g} 和 {noisy['h']:.7g}。即使同步旋转所有边的局部参考轴，力误差仍为 {controls['noisy_controls']['all_axes']['force']:.7g}。这表明原始主干在该输入上也未达到门槛。其余误差的具体来源尚未确定。参考轴干预只用于独立对照，门控前向保持原样。

## 复验记录与范围

- 第一次复验发现，隐藏切口后同一片段的两个环中心被移到同一点，产生了两条类型 2 零长边。已修正为保留各环中心，只按当前可见邻居重算受影响的质心，并重新建局部边。使用相同种子和输入从头执行 Gate-0。未删边避检，未改变阈值。
- BASELINE_CONTROLS.json 的原版完整切口对照取自环中心修正前的独立诊断。完整切口不经过隐藏节点重算。该记录保留旧零切口问题的端点用于追溯。表中所有唤醒后结果均来自修正后的 GATE0.json。复验后卡 4 被其他作业占用，取消了可选重复对照的排队。
- 仅使用卡 4，UUID 为 `{CARD}`。B-1 ema_5000 和 rows.json 的 SHA256 均匹配。6 项边界测试通过。Official 100 和全量 PB308 保持封存。仅使用指定 PB30 与 D2 输入检查前向一致性。
- 三种训练图、PB30 样例和真实 D2 的两条采样路径均启用跨片段边。初始力、标量和分支消息最大差均为 0。唤醒前后非零梯度覆盖从 8 增至 41 个张量，共 {g['numel']:,} 个可训练参数。原有 3,205 个冻结张量 SHA256 变化数为 0。
- 未产生 EMA、验证曲线、开发集配对指标或封箱裁决。没有证据在 Go_Seal_B2b 和 Fallback_Seal_B1 之间作出选择。若继续排查，可在同一加噪图上逐层对照 B-1 的旋转误差，定位首次偏离门槛的算子。
""")
manifest_rows=[]
for base in [R,R/'code']:
    for p in sorted(base.iterdir()):
        name=str(p.relative_to(R))
        if not re.fullmatch(r'(code/[a-z0-9_]+\.(py|sh|sha256)|[A-Z0-9_]+\.(json|csv|md)|\.gitignore)',name):continue
        if p.suffix=='.py':ast.parse(p.read_text())
        check(not p.is_symlink() and p.stat().st_size<1000000,'scope')
        manifest_rows.append(sha(p)+'  '+name+'\n')
write('ARTIFACTS.sha256',''.join(manifest_rows))
