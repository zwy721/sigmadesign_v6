"""Publish only verified measurements taken before the mandatory stop."""
from audit31 import *
import ast,io,re
verify()
g=read('GATE0.json')
check(not g['passed'] and g['stage']=='EQUIVARIANCE' and g['training_steps']==0,'wrong stage')
check(not any(TMP.glob('ema_*.pt')) and not (TMP/'progress.json').exists(),'unexpected training')
e,=g['equivariance']
check(not e['zero'] and max(e['force'],e['h'])>=1.e-4,'expected failed check')
check(len(g['parity'])==6 and all(row['n']>0 and row['force']==row['h']==0. for row in g['parity']),'parity')
check(g['frozen_changed']==0 and len(read('FROZEN_SHA256.json'))==3205,'frozen')
check([sum(v>0 for v in u.values()) for u in g['wake']]==[8,41],'wake')
cfg=dict(physical=4,gpu_uuid=CARD,CUDA_VISIBLE_DEVICES='4',checkpoint=W_SHA,rows_sha=ROWS,
    status='stopped in Gate-0',gate_code=sha(R/'code/gate.sha256'),cutoff_A=5.,scale=2.7,
    calibration=g['calibration'],target_parameters=g['numel'],planned_steps=4000,executed_steps=0,
    max_training_hours=6,pose=16,linker=8,pose_microbatch=4,linker_reg=.25,ema=.996,lr=.0003,clip=1.,warmup=300,
    masks=sha(R/'V2_PARTIAL_MASK.json'),vl2=VHASH,split=sha(R/'SPLIT_AUDIT.json'))
write('CONFIG.json',cfg)
reason='STOP_GATE0_EQUIVARIANCE'
write('DECISION_LOCK.json',dict(eligible=False,selected=None,decision=reason,gate=sha(R/'GATE0.json'),
    guard='stop before training',baseline_retained='B-1 ema_5000',seal_authorized=False))
write('VALIDATION.json',dict(status='not_run',reason=reason,checkpoints=[]))
checks=dict(passed=False,decision=reason,training_steps=0,developed_slots=0,validation_run=False,checkpoint=None,
    gate_sha=sha(R/'GATE0.json'),config_sha=sha(R/'CONFIG.json'),frozen_sha=sha(R/'FROZEN_SHA256.json'),
    gpu_uuid=CARD,official_access=False,full_PB308_access=False,canaries=6,reason='full_cut SO(3) after optimizer probe',
    unrun=['zero_cut equivariance','memory','throughput','training','validation','paired acceptance','seal decision'])
write('FINAL_CHECKS.json',checks)
buf=io.StringIO()
w=csv.writer(buf,lineterminator='\n')
w.writerow(['gate','path','edges','rotated_edges','force_max','scalar_max','passed'])
for x in g['parity']:w.writerow(['parity',x['path'],x['n'],'',x['force'],x['h'],True])
w.writerow(['equivariance','full_cut',e['n'],e['n_rot'],e['force'],e['h'],False])
write('SUMMARY_B2B.csv',buf.getvalue())
geo=read('GEOMETRY_AUDIT.json')['existing_directed_edges_under_limit']
write('REPORT_B2B_INTERFRAG_ZH.md',f"""# B-2b 跨片段空间边门控记录

**Gate-0 未通过，正式训练 0 步。** 一次性副本更新后的首个完整切口样本未达到旋转等变误差小于 0.0001 的要求。没有生成 EMA，也没有进行开发集验收或封箱裁决。B-1 仍是原有基线。

| 完整切口检查 | 实测 |
|---|---:|
| 旋转前后空间边数 | {e['n']} / {e['n_rot']} |
| 力的最大绝对误差 | {e['force']:.9f} |
| 标量的最大绝对误差 | {e['h']:.9f} |

## 门控证据

- 物理卡 4 的 UUID 为 `{CARD}`。B-1 ema_5000 与 rows.json 的 SHA256 均匹配。边界测试 6 项通过。未访问 Official 100 或全量 PB308。仅使用指定 PB30 样例和 D2 输入进行前向对照，未以其准确率选模。
- 全切口、部分隐藏和全隐藏分别有 462、472、480 条有向空间边。PB30 样例有 468 条，真实 D2 输入的预测和力路径分别有 420、416 条。所有检查的力差、标量差和新增分支最大消息均为零。帧差为零，三项损失有限。
- 41 个指定张量实际共 {g['numel']:,} 个参数。非零梯度覆盖从 8 个增至 41 个，原有 3,205 个冻结参数及缓冲张量的哈希均未变化。新增的 4 个径向常量单独核验。低噪声标定得到切口系数 {g['calibration']['seam']:.6f}、重叠系数 {g['calibration']['bondi']:.6f}。
- m29 的 32 例完整验证名单包含 16 例 4–6 片段和 16 例 7–10 片段，原顺序与固定隐藏掩码已保存。m30 仅提供 VL2 名单。
- 初次检查将新增常量误计为原有张量差异，另一次采样器对照漏挂原生切口距离钩子。修正后从头复测，未改变阈值。

## 诊断边界

失败样本使用完整参考刚体在原始主干输入上直接施加旋转和平移。静态复核发现，原有类型 4、5 各有 {geo['4']}、{geo['5']} 条有效有向边的约化长度不超过 1e-5。上游旋转矩阵实现对此类边采用固定方向。该现象值得排查，当前数据无法区分原主干误差和新分支引入的误差。后续诊断应在相同旋转下对照原始 B-1、零投影和唤醒后副本，并区分原始主干与生产参考系。

按硬门控停止后，未执行全隐藏等变检查、显存与吞吐压测、训练和配对验收。没有可报告的 D1、D2、PB30、生长或置信区间结果。验证与选模代码未运行，不能据此评价 B-2b 效果。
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
