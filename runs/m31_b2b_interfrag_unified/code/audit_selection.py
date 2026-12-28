"""Independent CPU calculation of exclusion reasons from full-precision metrics."""
from safety import *
import math
from collections import Counter

def audit():
    cfg=read('CONFIG.json')
    lock=read('DECISION_LOCK.json')
    checks=read('FINAL_CHECKS.json')
    fixed(R/'VALIDATION.json',lock['validation'])
    fixed(R/'CONFIG.json',read('GATE0.json')['config'])
    curve=read('VALIDATION.json')
    keys=('V1_pose','V1_trajectory','V1_linker','V2_full_median','V3_free_rmsd')
    check([v['step'] for v in curve]==list(range(0,4001,500)) and cfg['epochs_steps']==4000,'budget')
    caps=[curve[0]['V1'][name]*fac for name,fac in zip(('pose','trajectory','linker'),(1.03,1.03,1.02))]+[1.9,1.55]
    rows=[]
    for v in curve[1:]:
        vals=[v['V1'][name] for name in ('pose','trajectory','linker')]+[v['V2_full']['median'],v['V3']['rmsd']]
        check(all(math.isfinite(y) for y in vals),'nonfinite')
        fail=[k for k,y,cap in zip(keys,vals,caps,strict=True) if y>cap]
        score=(v['V2_partial']['median']+v['V2_partial']['hidden_seam_A'])/2
        check(v['score']==score and v['eligible']==(not fail),'recalculation')
        rows.append(dict(step=v['step'],failed=fail,score=score))
    eligible=[x for x in rows if not x['failed']]
    best=min(eligible,key=lambda x:(x['score'],x['step']))['step'] if eligible else None
    check(lock['step']==checks['selected_step']==best and checks['passed'] and checks['frozen_changed']==0,'decision')
    if best is not None:return
    check(checks['decision']=='Fallback_Seal_B1' and not checks['evaluated'] and not (TMP/'dev').exists(),'fallback')
    counts=Counter(k for x in rows for k in x['failed'])
    doc=dict(caps=dict(zip(keys,caps)),candidates=rows,failed_counts={k:counts[k] for k in keys},validation=lock['validation'])
    write('SELECTION_AUDIT.json',doc)
    base,last=curve[0],curve[-1]
    best_full=min(curve[1:],key=lambda v:v['V2_full']['median'])
    check(counts['V2_full_median']==8 and counts['V1_pose']==7,'counts')
    text=f"""## 淘汰原因与收益

8 个候选的完整切口中位 RMSD 均超过 1.90 Å。最接近门槛的是第 {best_full['step']:,} 步，仍为 {best_full['V2_full']['median']:.4f} Å。另有 7 个候选超过 V1 位姿上限 {caps[0]:.4f}。逐项复算见 SELECTION_AUDIT.json。

第 4,000 步的半隐藏综合分由 {base['score']:.4f} Å 降至 {last['score']:.4f} Å，下降 {100*(1-last['score']/base['score']):.1f}%。同一验证集的分子内碰撞率为 {last['V2_partial']['intra_clash_rate']:.1%}。高片段数 VL2 边 F1 从 {base['VL2']['vl2_edge_f1']:.4f} 变为 {last['VL2']['vl2_edge_f1']:.4f}。这些验证结果不能用于推断 D2 的严格联合通过率。

"""
    p=R/'REPORT_B2B_INTERFRAG_ZH.md'
    body=p.read_text()
    if '## 淘汰原因与收益' not in body:write(p,body.replace('## 验证与选模',text+'## 验证与选模'))
    manifest=R/'ARTIFACTS.sha256'
    files={line.split()[1]:line.split()[0] for line in manifest.read_text().splitlines()}
    for name in ['SELECTION_AUDIT.json','code/audit_selection.py',p.name]:files[name]=sha(R/name)
    for name,h in files.items():fixed(R/name,h)
    write(manifest,''.join(f'{files[name]}  {name}\n' for name in sorted(files)))
    print(doc)
if __name__=='__main__':audit()
