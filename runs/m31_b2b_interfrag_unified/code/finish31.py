"""Report only verified outcomes, including the no-eligible-EMA route."""
from report31 import *
import ast,re

def review():
    cfg=approved()
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU only')
    g=read('GATE0.json')
    curve=read('VALIDATION.json')
    best=winner(curve)
    d=read('DECISION_LOCK.json')
    stats=read('FIT_STATS.json')
    loader=read('LOADER_AUDIT.json')
    check(loader['passed'] and loader['config']==d['config'] and loader['fit']==sha(R/'code/fit.sha256'),'loader')
    fixed(R/'VALIDATION.json',d['validation'])
    fixed(R/'TRAIN_LOCK.json',d['training'])
    fixed(R/'CONFIG.json',d['config'])
    fixed(R/'FROZEN_SHA256.json',d['frozen'])
    check(stats['steps']==cfg['epochs_steps'] and not stats['frozen_changed'] and not d['frozen_changed'],'fit audit')
    check(g['passed'] and g['canaries']==6 and g['frozen_changed']==0 and read('SPLIT_AUDIT.json')['passed'],'admission')
    check(len(g['equivariance'])==2 and all(t['raw_pass'] and t['production_pass'] for t in g['equivariance']),'equivariance')
    check(d['eligible']==bool(best),'eligibility')
    if best:locked()
    else:check(d['step'] is None and d['decision']=='Fallback_Seal_B1' and not DEV.exists(),'invalid fallback')
    return cfg,g,curve,d,stats

def verify_frozen(curve,g):
    import torch
    from base31 import fingerprint
    baseline=read('FROZEN_SHA256.json')
    expected=baseline|g['new_constant_buffers']
    check(len(baseline)==3205 and fingerprint(torch.load(START,map_location='cpu',weights_only=False)['model'])==baseline,'start digests')
    for v in curve[1:]:
        doc=torch.load(TMP/v['file'],map_location='cpu',weights_only=False)
        check(doc['step']==v['step'] and fingerprint(doc['model'])==expected,'frozen tensors')
        del doc
    return dict(frozen_changed=0,old_count=len(baseline),constants=len(expected)-len(baseline),
        frozen_manifest=sha(R/'FROZEN_SHA256.json'),verified_ema=[v['step'] for v in curve[1:]])

def finish():
    cfg,g,curve,d,stats=review()
    proof=verify_frozen(curve,g)
    resumes=sorted([read(p) for p in TMP.glob('resume_*.json')],key=lambda x:x['step'])
    check(resumes and resumes[0]['step']==1500 and all(v['uuid'] in cfg['uuids'] and v['code']==sha(R/'code/resume.sha256') for v in resumes),'device history')
    write('RESUME_AUDIT.json',dict(reason='foreign compute PID appeared on physical GPU 4 after acquisition',
        unchanged_config=sha(R/'CONFIG.json'),unchanged_steps=4000,logical_shards=2,
        original_devices=cfg['uuids'],serial=resumes))
    vals=[]
    for v in curve:
        vals.append(dict(step=v['step'],pose=v['V1']['pose'],trajectory=v['V1']['trajectory'],linker=v['V1']['linker'],
            full=v['V2_full']['median'],partial=v['V2_partial']['median'],hidden=v['V2_partial']['hidden_seam_A'],
            clash=v['V2_partial']['intra_clash_rate'],free=v['V3']['free_rmsd'],score=v['score'],
            vl2=v['VL2']['vl2_linker_loss'],edge_f1=v['VL2']['vl2_edge_f1'],eligible=v.get('eligible')))
    dump('VALIDATION_B2B',vals)
    if d['eligible']:
        result=evaluate()
        c=result['counts']
        ci=result['D2_CI']
        reason=f"""选定第 {d['step']} 步的 EMA，半隐藏验证分数为 {d['score']:.5f} Å。所有赛道复用该权重。

| 赛道 | B-1 | B-2b |
|---|---:|---:|
| D1 严格联合 | 71/90 | {c['D1_B2b']}/90 |
| D1 条件通过率 | 91.03% | {result['conditional_d1']:.2f}% |
| D2 严格联合 | 23/90 | {c['D2_B2b']}/90 |
| PB30 Vinardo-PB5 | 19/30 | {c['PB30_B2b']}/30 |
| 生长 CD 完整 PB | 15/15 | {result['growth']['CD']}/15 |
| 生长晶体完整 PB | 23/30 | {result['growth']['crystal']}/30 |

D2 相对 B-1 的变化为 {ci['delta']:+.2f} 个百分点，配对 95% 区间为 [{ci['lo']:+.2f}, {ci['hi']:+.2f}]。按 30 个口袋整组抽样 2,000 次，种子 642011。D1、PB30、生长及冻结护栏分别为 {'、'.join('通过' if ok else '未通过' for ok in result['guards'].values())}。

D1 和 D2 均固定袋、种子和先验哈希，使用 Base_A3 与 D2 装饰。PoseBusters 0.6.5 的 22 项检查必须全部有值且通过。Vina 1.2.5 的 Score、Min 和 Dock 另列有效分母。PB30 按 10 Å 口袋、40 步 EDM、每例 20 个候选和 Vinardo-PB5 排序，命中要求 RMSD 小于 2 Å 且 PB 通过。详细分层、配对和生长结果见随附 CSV。"""
    else:
        result=dict(decision='Fallback_Seal_B1',reason=d['reason'])
        dump('SUMMARY_B2B',vals)
        reason=f"""全部 {len(curve)-1} 个候选 EMA 均未通过验证护栏。根据预登记规则，保留 B-1 ema_5000。未解锁开发集验收，没有 D1、D2、PB30 或生长成绩。"""
    checks=dict(passed=True,**result,**proof,training_steps=stats['steps'],selected_step=d['step'],
        eligible_steps=[v['step'] for v in curve if v.get('eligible')],evaluated=d['eligible'],official_access=False,
        full_PB308_access=False,canaries=6,gate=sha(R/'GATE0.json'),lock=sha(R/'DECISION_LOCK.json'),
        config=sha(R/'CONFIG.json'),validation=sha(R/'VALIDATION.json'),start=W_SHA,gpu_uuids=cfg['uuids'],resume_sha=sha(R/'RESUME_AUDIT.json'))
    write('FINAL_CHECKS.json',checks)
    body=[]
    for v in vals:
        label='基线' if not v['step'] else ('入围' if v['eligible'] else '淘汰')
        body.append(f"| {v['step']} | {v['pose']:.4f} | {v['trajectory']:.4f} | {v['linker']:.4f} | {v['full']:.4f} | {v['partial']:.4f} | {v['hidden']:.4f} | {v['free']:.4f} | {v['score']:.4f} | {v['vl2']:.4f} | {v['edge_f1']:.4f} | {label} |")
    curve_md='\n'.join(body)
    gates='\n'.join(f"| {t['mode']} | {t['raw']['n']} | {t['off']['force']:.6g} | {t['raw']['force']:.6g} | {t['increment']['force']:.6g} | {t['increment']['h']:.6g} | {max(q['force'] for q in t['production']):.6g} |" for t in g['equivariance'])
    write('REPORT_B2B_INTERFRAG_ZH.md',f"""# B-2b 跨片段空间边实验

**裁决为 {result['decision']}。** {reason}

## 验证与选模

| 步数 | V1 位姿 | V1 轨迹 | V1 连边 | 完整中位 | 半隐藏中位 | 隐藏尖端 | 生长均值 | 综合分 | VL2 损失 | 边 F1 | 资格 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
{curve_md}

V1 三项上限依次为起点的 1.03、1.03、1.02 倍。完整切口的中位 RMSD 须不高于 1.90 Å，锚定生长的自由原子均值须不高于 1.55 Å。按半隐藏中位 RMSD 和隐藏切口尖端平均误差的算术平均值从低到高排序，同分取更早一步。沿用 m29 的 32 例名单，包含 16 例 4–6 片段与 16 例 7–10 片段。VL2 使用 m30 固定的 128 例名单。完整精度和分时结果见 VALIDATION.json。

## 等变门控

| 切口 | 空间边数 | 原版力误差 | 唤醒力误差 | 增量力误差 | 增量标量误差 | 生产最大力误差 |
|---|---:|---:|---:|---:|---:|---:|
{gates}

两种拓扑均在 t = 0.12 的同一扩散样本上复验，无零长边。原始坐标系按同种子 B-1 加 0.005 的误差上限检查，增量误差严格小于 0.005。生产参考系每种拓扑各 3 次变换，力和标量误差均小于 1e-4，空间边数量保持不变。此前未加噪的退化对照仅作归因。

## 执行与隔离

从 B-1 ema_5000 启动，保留 b1_anchor，更新 41 个张量，共 {g['numel']:,} 个参数。全部 EMA 逐张量比对，原有冻结张量 {proof['old_count']:,} 个及新增常量 {proof['constants']} 个均无变化。门控实测 {g['seconds_per_step']:.3f} 秒每步，显存峰值 {max(x['peak_GiB'] for x in g['stress']):.2f} GiB。在物理卡 4 和 5 上同步训练至 1,500 步。卡 4 后续出现其他计算进程，停止自己的双卡进程后，从已校验断点恢复。余下步骤在已登记的空闲单卡上顺序计算原两份微批，保留各自的种子，求平均梯度后做一次裁剪和更新。全程共 {stats['steps']:,} 步，累计训练计时 {stats['seconds']/3600:.2f} 小时，验证单独计时。每步包含 16 例位姿和 8 例连边正则，TF32 训练，确定性 FP32 验证与推理。

首次启动时，部分裸核重建为单个刚体，按名单预分配的半隐藏模式对空切口集合抽样导致中断。修正后，无切口图保留完整输入且不设锚点，不丢弃样本。复测极端批和前 9 批后，保留原配置及 Step 0 验证，从 B-1 重新启动训练。复测记录见 LOADER_AUDIT.json。

6 项边界拦截测试通过。Official 100 与全量 PB308 继续封存，门控只取指定 D2 和 PB30 输入作一致性核验。所有大文件、断点和临时结果均留在本地。
""")
    rows=[]
    for base in [R,R/'code']:
        for p in sorted(base.iterdir()):
            name=str(p.relative_to(R))
            if not re.fullmatch(r'(code/[a-z0-9_]+\.(py|sh|sha256)|[A-Z0-9_]+\.(json|csv|md)|\.gitignore)',name):continue
            if p.suffix=='.py':ast.parse(p.read_text())
            check(not p.is_symlink() and p.stat().st_size<1000000,'scope')
            rows.append(sha(p)+'  '+name+'\n')
    write('ARTIFACTS.sha256',''.join(rows))
    status('FINISHED',decision=result['decision'])
if __name__=='__main__':finish()
