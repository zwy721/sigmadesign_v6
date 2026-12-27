"""Paired resampling preserves all three seeded poses in each complex."""
import io
import numpy as np
import safety as safe
from safety import *
from replay6 import check_selection
from device6 import UUID
BASELINE='B_GlobalSeqAttn'
PANELS=['LNR_4_6','LNR_7_9','LNR_10_12','LNR_7_12','LNR_test','pep_val_heldout','LNR_NCAA','CPSea_short','CPSea_zeroshot']
def table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    write(name,buf.getvalue())

def summarize(rows,panels,labels):
    idx={(v['model'],v['id'],v['seed']):v for v in rows}
    check(len(idx)==len(rows)==1545,'nonunique poses')
    summaries=[];ci=[]
    panels=dict(panels,LNR_7_12=panels['LNR_7_9']+panels['LNR_10_12'])
    for panel in PANELS:
        ids=panels[panel];n=len(ids)
        clusters=np.random.default_rng(642011).integers(n,size=(2000,n))
        take=(clusters[:,:,None]*3+np.arange(3)).reshape(2000,-1)
        score={}
        for a in labels:
            poses=[idx[a,k,seed] for k in ids for seed in PEP_SEEDS]
            point=dict(panel=panel,model=a,n=n,slots=len(poses))
            draws={}
            for key in ['CA_median','CA_RMSD','CA_lt2','CA_lt4','CA_internal','BB_LRMSD','iRMSD','f_nat_bb',
                        'DockQ_bb','f_nat','DockQ','rev_polarity','CN_MAE','CN_ideal_MAE','omega_plane_deg',
                        'CA_flips','soft75','E85','soft75_heavy','E85_heavy','closure_A','closure_err']:
                values=np.array([r['CA_RMSD' if key=='CA_median' else key] for r in poses],float)
                op=np.nanmedian if key=='CA_median' else np.nanmean
                valid=np.isfinite(values)
                point[key]=float(op(values)) if valid.any() else None
                if valid.all():draws[key]=op(values[take],axis=1)
            point['CA_flips_total']=sum(r['CA_flips'] for r in poses)
            point['CA_centers']=sum(r['centers'] for r in poses)
            point['n_bb_contacts_defined']=sum(r['f_nat_bb'] is not None for r in poses)
            point['n_cyclic_slots']=sum(r['closure_err'] is not None for r in poses)
            point['closure_worst']=max((r['closure_err'] for r in poses if r['closure_err'] is not None),default=None)
            summaries.append(point)
            score[a]=point,draws
        for lhs,rhs in [(a,BASELINE) for a in labels[1:]]+[(labels[-1],labels[-1][:-3])]:
            point,values=score[lhs];base,other=score[rhs]
            for key in values:
                delta=values[key]-other[key]
                lo,hi=np.percentile(delta,[2.5,97.5])
                ci.append(dict(panel=panel,model=lhs,against=rhs,metric=key,n=n,delta=point[key]-base[key],
                    lo95=lo,hi95=hi,resamples=2000,seed=642011))
    return summaries,ci

def decision(winner,summaries):
    lookup={(r['model'],r['panel']):r for r in summaries}
    short=lookup[winner,'LNR_4_6'];long=lookup[winner,'LNR_7_12']
    checks={}
    for name,item,k,limit,sign in [('short_median',short,'CA_median',2.,'<='),('short_hit',short,'CA_lt2',.55,'>='),
          ('long_median',long,'CA_median',3.5,'<='),('long_hit',long,'CA_lt2',.25,'>='),('long_DockQ',long,'DockQ',.65,'>=')]:
        value=item[k]
        checks[name]=dict(metric=k,group=item['panel'],value=value,op=sign,limit=limit,
                         passed=value<=limit if sign=='<=' else value>=limit)
    return dict(result='Go' if all(q['passed'] for q in checks.values()) else 'No-Go',criteria=checks,
                sensitivity_hit20=long['CA_lt2']>=.20)

def plot(curves):
    high=max(12,int(max(v['median'] for v in curves))+1)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="850" height="430" viewBox="0 0 850 430">',
         '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#213042" font-size="13">',
         '<text x="52" y="28" font-size="19">P6  |  Median CA-RMSD (Å) on 24 selectors</text>']
    for i in range(0,high+1,2):
        y=360-i*285/high
        svg.append(f'<path d="M60 {y}H796" stroke="#dce2e8"/><text x="26" y="{y+5}">{i}</text>')
    for i in STEPS:
        svg.append(f'<text text-anchor="middle" x="{60+i*.046}" y="385">{i}</text>')
    for n,(a,c) in enumerate(zip(ARMS,['#2863b2','#bc4e12','#05785f'])):
        pts=[(60+r['step']*.046,360-r['median']*285/high) for r in curves if r['arm']==a]
        values=' '.join(f'{x},{y}' for x,y in pts)
        svg.append(f'<polyline fill="none" stroke-width="2.6" stroke="{c}" points="{values}"/>')
        svg.append(f'<text x="{65+n*255}" y="57" fill="{c}">{a}</text>')
        for x,y in pts:svg.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{c}"/>')
    svg.append('<text x="410" y="417">Step</text></g></svg>')
    write('CURVES_P6.svg','\n'.join(svg)+'\n')

def report(dec,audit,summary,ci,gate,curves):
    winner=dec['winner']
    title=dec['result']
    lines=['# P6 残基帧探针', '',f'**{title}**。仅用 24 例选模集确定胜者 {winner}，采用该臂第 {dec["arms"][winner]["selected"]["step"]:,} 步 EMA 的 17 步结果判定。40 步结果仅作敏感性分析。','',
        '| 判据 | 实测 | 门槛 | 通过 |','|---|---:|---:|:---:|']
    for c in dec['criteria'].values():
        k=c['metric'];f='.1%' if k=='CA_lt2' else '.3f'
        lines.append(f'| {c["group"]} · {k} | {c["value"]:{f}} | {c["op"]} {c["limit"]:{f}} | {"是" if c["passed"] else "否"} |')
    lines+=['','7–12 aa 的 <2 Å 命中率按较严的 25% 预先锁定。按 20% 单项复核为'+('通过。' if dec['sensitivity_hit20'] else '未通过。'),
        '','## 各臂选择与质量检查','','| 臂 | 最佳步 | 验证中位 Å | 非零梯度张量 / 可训练 | 峰值 GiB | 初始最大差 | 步进后等变最大误差 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,g in gate['arms'].items():
        v=dec['arms'][a]['selected']
        p=max(max(r['SigmaDock_orig'].values()) for r in g['initial'])
        err=max(max(r['force'],r['scalar']) for r in g['after_disposable_projection_step'])
        peak=max(r['peak_GiB'] for r in g['tests'])
        lines.append(f'| {a} | {v["step"]} | {v["median"]:.3f} | {g["reachable_nonzero"]}/{g["parameters"]} | {peak:.2f} | {p:.2e} | {err:.2e} |')
    f=audit['fit_A'];alpha=read('CONFIG.json')['calibration']['alpha']
    lines+=['','![验证曲线](CURVES_P6.svg)','',
        '三臂使用同一 SigmaDock 原版 EMA，保留原有边类型以及 4 Å 蛋白相互作用和 15 Å 虚拟节点截断。A 使用显式链消息。B、C 在第 2、4、6 层后分别使用两层四头 IPA。C 的 18 个线性投影使用 rank 16、alpha 32 的 LoRA，原版 948 个参数在最终和最佳快照中均逐字节未变。',
        f'A、B 按无 dummy 图和力输出范围冻结 {len(gate["arms"][ARMS[0]]["structural_frozen"])} 个不可达原始张量，清单见 GATE0_P6.json。其余原始参数解冻。8 批标定的共价系数为 {alpha:.8f}，加权梯度 RMS 比为 25%。低噪声阶段的 Bondi 半径缩放为 0.85，权重为 0.98636325。',
        '三臂第 0 步完整轨迹中位数依 A、B、C 顺序为 '+ '、'.join(f'{v["median"]:.4f}' for v in curves if v['step']==0)+' Å。单次前向通过 1e-5 一致性检查，17 步累计轨迹存在差异。第 0 步不参与选模。',
        f'训练及选模共 {f["n"]:,} 例。仅由理想 N、CA、C 无反射拟合得到监督帧。CA 拟合 RMSD 中位 {f["median"]:.5f} Å，最大 {f["maximum"]:.5f} Å，{f["above_005"]} 例达到或超过 0.05 Å。最大值对应 1CFT，原始键角异常。保留全部 P5 样本。',
        '全局常量按 [Engh–Huber 几何表](https://scfbio-iitd.res.in/software/proteomics/newProsav/Pdf/Procheck.pdf#page=3) 构建。只接受序列明示的 D 构型，未根据参考坐标修正手性。推理从平移与旋转先验开始。除 P5 固定的 10 Å 整残基口袋和二维连接外，推理进程无法读取原始结构和标签。',
        '','## 同口径盲测','','每个复合物固定三个种子。每个面板按全部姿势等权统计。CPSea 两个面板有共同样本，分别汇总。下表的 Δ 为胜者减 P5-B，括号给出按复合物整组三种子配对重抽 2,000 次的 95% 区间，随机种子为 642011。','',
        '| 面板 | 复合物 | 模型 | CA 均值 / 中位 Å | <2 Å | <4 Å | DockQ_bb | DockQ | Δ DockQ_bb [95% CI] |',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for v in summary:
        m=v['model'];p=v['panel']
        if m not in [winner,BASELINE,winner+'_40']:continue
        name={BASELINE:'P5-B',winner:'胜者 17 步',winner+'_40':'胜者 40 步'}[m]
        q=next((r for r in ci if r['panel']==p and r['model']==m and r['against']==BASELINE and r['metric']=='DockQ_bb'),None)
        delta=f'{q["delta"]:+.3f} [{q["lo95"]:+.3f}, {q["hi95"]:+.3f}]' if q else '—'
        db=f'{v["DockQ_bb"]:.3f}' if v['DockQ_bb'] is not None else '—'
        lines.append(f'| {p} | {v["n"]} | {name} | {v["CA_RMSD"]:.2f} / {v["CA_median"]:.2f} | {v["CA_lt2"]:.1%} | {v["CA_lt4"]:.1%} | {db} | {v["DockQ"]:.3f} | {delta} |')
    lines+=['','## 指标口径和限制','',
        '按 m26 peptide.py 的受体坐标系计算 CA 和主链 LRMSD。CA_internal 为刚体拟合后的 CA RMSD。iRMSD 对 10 Å 界面主链做无反射拟合。接触阈值为 5 Å。DockQ_bb 使用双方主链的接触召回，若无原生主链接触则留空。完整 DockQ 使用重原子接触召回，两个版本共用 iRMSD 和 BB-LRMSD。',
        'P5-B 以归档的世界坐标重算。P6 在预测主链和 CB 上做 M2 模板移植与 χ1 三档排斥筛选，M3L、HYP、SEP 用母体模板及理想取代基近似。侧链交联不做坐标纠正。闭环误差按交联端点距离相对参考的绝对误差计算。侧链建模质量会影响完整 DockQ。',
        'SUMMARY.csv 和 POSES.csv 含全部对照臂和几何指标。soft75 表示主链至少一对蛋白接触低于 0.75 倍 Bondi 半径和的比例，E85 为 0.85 倍下的重叠平方和。另列重原子结果。CN_MAE 使用参考肽键长度，CN_ideal_MAE 使用 1.329 Å。PAIRED_CI.csv 包括所有完整配对指标及 40 步对 17 步比较。',
        '','## 复现','','从 v6 根目录运行 `bash runs/p6_residue_frame_ipa_probe/code/gpu.sh`。训练进程持有锁后可启动同目录的 `blind.sh`，等候选模锁和完整性检查。盲测完成后运行 `finish.sh`。只读复用 P5 本地缓存，模型和坐标留在本地 .work/。']
    write('REPORT_P6_RESIDUE_FRAME_ZH.md','\n'.join(lines)+'\n')

def main():
    sel=check_selection()
    safe.PHASE='score'
    rows=read(W/'metrics.json');audit=read('SPLIT_AUDIT.json')
    labels=[BASELINE,*ARMS,sel['winner']+'_40']
    summary,ci=summarize(rows,audit['panels'],labels)
    table('SUMMARY.csv',summary);table('POSES.csv',rows);table('PAIRED_CI.csv',ci)
    dec=dict(**sel,selection_sha=sha(LOCK),summary_sha=sha(R/'SUMMARY.csv'),paired_sha=sha(R/'PAIRED_CI.csv'),
             poses_sha=sha(R/'POSES.csv'),**decision(sel['winner'],summary))
    pin('DECISION_LOCK.json',dec)
    curves=[json.loads(z) for z in MONITOR.read_text().splitlines()]
    plot(curves)
    report(dec,audit,summary,ci,read('GATE0_P6.json'),curves)
    status('REPORT',result=dec['result'])
if __name__=='__main__':guard(main)
