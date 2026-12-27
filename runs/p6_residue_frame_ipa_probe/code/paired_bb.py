"""Supplement the all-slot estimates with matched nonempty native contact sets."""
from report6 import *
from collections import Counter

def paired(rows,controls,panels,audit):
    out=[]
    panels=dict(panels,LNR_7_12=panels['LNR_7_9']+panels['LNR_10_12'])
    idx={(v['model'],v['id'],v['seed']):v for v in rows}
    for p in PANELS:
        cases=panels[p]
        ids=[k for k in cases if audit['details'][k]['bb_contacts']>0]
        n=len(ids)
        check(n>0,'empty eligible panel')
        clusters=np.random.default_rng(642011).integers(n,size=(2000,n))
        for a,b in controls:
            for metric in ('DockQ_bb','f_nat_bb'):
                def values(label):
                    v=np.asarray([[idx[label,k,sd][metric] for sd in PEP_SEEDS] for k in ids],float)
                    check(np.isfinite(v).all() and all(idx[label,k,sd][metric] is None
                        for k in cases if k not in ids for sd in PEP_SEEDS),'pair mask')
                    return v
                x=values(a);y=values(b)
                # Each cluster contains exactly the three matched seed differences.
                dif=(x-y).mean(axis=1)
                lo,hi=np.percentile(dif[clusters].mean(axis=1),[2.5,97.5])
                check(abs(float((x[clusters]-y[clusters]).mean())-float(dif[clusters].mean()))<1e-12,'matched mean')
                out.append(dict(panel=p,model=a,against=b,metric=metric,total=len(cases),n=n,slots=n*3,
                    model_mean=x.mean(),reference_mean=y.mean(),delta=dif.mean(),lo95=lo,hi95=hi,resamples=2000,seed=642011))
    return out

def supplement():
    sel=check_selection()
    safe.PHASE='score'
    check(read('FINAL_CHECKS.json')['passed'],'basic checks')
    dec=read('DECISION_LOCK.json')
    fixed(LOCK,dec['selection_sha'])
    fixed(R/'POSES.csv',dec['poses_sha']);fixed(R/'PAIRED_CI.csv',dec['paired_sha'])
    fixed(R/'SUMMARY.csv',dec['summary_sha'])
    audit=read('POSTLOCK_AUDIT.json')
    fixed(LOCK,audit['selection'])
    panels=read('SPLIT_AUDIT.json')['panels']
    rows=read(W/'metrics.json')
    w=sel['winner']
    labels=ARMS+[w+'_40']
    pairs=paired(rows,[(a,BASELINE) for a in labels]+[(labels[-1],w)],panels,audit)
    table('PAIRED_BB_CI.csv',pairs)
    summary,ci=summarize(rows,panels,[BASELINE]+labels)
    lock=decision(w,summary)
    check(all(dec[k]==v for k,v in lock.items()),'unchanged overall decision')
    check(len(pairs)==90,'pair count')
    idx={(r['model'],r['panel']):r for r in summary}
    for r in pairs:
        for model,mean in [(r['model'],r['model_mean']),(r['against'],r['reference_mean'])]:
            check(abs(idx[model,r['panel']][r['metric']]-mean)<1.e-12,'mean check')
    flips=Counter()
    for r in rows:flips[r['model']]+=r['CA_flips']
    path=R/'REPORT_P6_RESIDUE_FRAME_ZH.md'
    marker='## 主链接触有效样本与全量审计'
    content=path.read_text().split(marker)[0].rstrip()
    # Fill all paired intervals in the main table with the same eligible-cluster estimator.
    updated=[]
    estimates={(r['panel'],r['model']):r for r in pairs if r['against']==BASELINE and r['metric']=='DockQ_bb'}
    for line in content.splitlines():
        cells=line.split('|')
        if len(cells)==11 and cells[3].strip() in ('胜者 17 步','胜者 40 步'):
            model=w if cells[3].strip()=='胜者 17 步' else w+'_40'
            r=estimates[cells[1].strip(),model]
            cells[-2]=f' {r["delta"]:+.3f} [{r["lo95"]:+.3f}, {r["hi95"]:+.3f}] '
            line='|'.join(cells)
        updated.append(line)
    content='\n'.join(updated)
    if '### 与 P5-B 的差异' not in content:
        note="""### 与 P5-B 的差异

- **短肽命中减少。** LNR 4–6 aa 的 <2 Å 命中从 29/63 降至 20/63。7–9 aa 的中位误差从 5.13 降到 4.78 Å，10–12 aa 则从 5.09 升到 7.96 Å。
- **40 步仍未达标。** 胜者在 LNR 7–12 aa 的中位误差从 5.17 降至 4.80 Å，完整 DockQ 从 0.465 升至 0.482，仍低于 0.65。
- **环肽闭环误差突出。** CPSea_short 和 CPSea_zeroshot 的主链 DockQ 配对差的 95% 区间都低于零。平均闭环误差分别为 7.52 和 10.16 Å。零 CA 翻转无法保证跨残基或跨侧链闭环成立。

P5-B 使用历史碎片坐标，P6 只预测残基帧并重建侧链。比较反映两个完整流程的差异，不能把变化单独归因于 IPA。

"""
        content=content.replace('## 各臂选择与质量检查',note+'## 各臂选择与质量检查')
    lines=[marker,'',f'选模锁定后独立补验 {audit["blind"]} 个盲测复合物。训练、选模、去重盲测合计 {audit["n"]:,} 例，理想帧 CA 拟合误差中位 {audit["median"]:.5f} Å，最大 {audit["maximum"]:.5f} Å。所有模板逐元素差为零，dummy 为零。',
        '', '18 个复合物在 5 Å 阈值下无双方主链原生接触。对应的 f_nat_bb 与 DockQ_bb 无定义，完整 DockQ 仍按全部样本计算。下表及 PAIRED_BB_CI.csv 对每个面板中有原生主链接触的复合物整组配对重抽，保留每组三个相同种子。主表中 Δ 栏使用相同的有效样本。','',
        '| 面板 | 有效 / 总数 | P5-B | 胜者 17 步 | Δ DockQ_bb [95% CI] |',
        '|---|---:|---:|---:|---:|']
    for r in pairs:
        if (r['model'],r['against'],r['metric'])!=(w,BASELINE,'DockQ_bb'):continue
        lines.append(f'| {r["panel"]} | {r["n"]}/{r["total"]} | {r["reference_mean"]:.3f} | {r["model_mean"]:.3f} | {r["delta"]:+.3f} [{r["lo95"]:+.3f}, {r["hi95"]:+.3f}] |')
    lines+=['','## 主链几何与采样敏感性','',
        f'去重后的各 309 个姿势中，A、B、C、胜者 40 步和 P5-B 的 CA 翻转数依次为 '+ '、'.join(str(flips[a]) for a in labels+[BASELINE])+'。','',
        '| 面板 | 模型 | CN MAE Å | ω 偏面 ° | 主链 soft75 | E85 | 平均闭环误差 Å |',
        '|---|---|---:|---:|---:|---:|---:|']
    for p in ['LNR_test','CPSea_short','CPSea_zeroshot']:
        for a in [BASELINE,w,w+'_40']:
            r=idx[a,p]
            close=f'{r["closure_err"]:.3f}' if r['closure_err'] is not None else '—'
            model={BASELINE:'P5-B',w:'胜者 17 步',w+'_40':'胜者 40 步'}[a]
            lines.append(f'| {p} | {model} | {r["CN_MAE"]:.3f} | {r["omega_plane_deg"]:.2f} | {r["soft75"]:.1%} | {r["E85"]:.2f} | {close} |')
    lines+=['','重原子计算沿用 m26 对氨基酸残基分组的定义，排除独立封端残基。P6 的线性末端由 graft 生成 OXT，P5-B 按存档原子表保留。两侧的原子集合可能略有差异。40 步使用三次幂时间网格至 0.005，额外噪声为 0。','',
            '复现补充统计时，在完成盲测后运行 `code/supplement.sh`。该步骤复查配对均值和已锁定的判据，不重选模型。']
    write(path,content+'\n\n'+'\n'.join(lines)+'\n')
    checks=read('FINAL_CHECKS.json')
    checks.update(eligible_pairs=len(pairs),bb_eligible=sum(v['bb_contacts']>0 for v in audit['details'].values()),
        bb_sha=sha(R/'PAIRED_BB_CI.csv'),postlock_sha=sha(R/'POSTLOCK_AUDIT.json'),CA_flips=dict(flips),
        report=sha(path),supplement_passed=True)
    write('FINAL_CHECKS.json',checks)
    files={line.split()[1] for line in (R/'ARTIFACTS.sha256').read_text().splitlines()}
    files.update(['PAIRED_BB_CI.csv','POSTLOCK_AUDIT.json','code/blind_audit.py','code/paired_bb.py','code/supplement.sh'])
    check(all((R/n).is_file() and not (R/n).is_symlink() and (R/n).stat().st_size<1000000 for n in files),'lightweight')
    write('ARTIFACTS.sha256',''.join(sha(R/n)+'  '+n+'\n' for n in sorted(files)))
    status('SUPPLEMENT',eligible=checks['bb_eligible'],pairs=len(pairs))
if __name__=='__main__':guard(supplement)
