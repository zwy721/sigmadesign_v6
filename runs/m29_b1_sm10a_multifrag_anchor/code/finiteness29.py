"""Finalize from both original journals and independent PB audit. Never count NaN as passing."""
from report29 import *
import report29 as rr
from unittest.mock import patch

def main():
    locked()
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'CPU')
    legacy=TMP/'legacy_summary'
    legacy.mkdir(exist_ok=True)
    if not (legacy/'SUMMARY_B1.csv').exists():
        check(read('FINAL_CHECKS.json')['passed'],'baseline execution')
        for name in ('FINAL_CHECKS.json','SUMMARY_B1.csv','PAIRED_CI.csv','SLOTS_B1.csv','GROWING_B1.csv','REPORT_B1_SM10A_ZH.md','ARTIFACTS.sha256'):
            shutil.copyfile(R/name,legacy/name)
    audit=read('PB_MISSING_AUDIT.json')
    base=read('PB_BASELINE_AUDIT.json')
    for doc,script in [(audit,'pb_audit29'),(base,'pb_baseline29')]:
        fixed(R/'DECISION_LOCK.json',doc['decision'])
        fixed(R/'code'/(script+'.py'),doc['code'])
    check(audit['total']==300,'re-evaluation')
    journals={x.stem:read(x) for x in (TMP/'pb_audit').glob('*.json')}
    ids=[]
    import panels
    d1,d2=panels.load_panels()
    for tag in ('CD','crystal'):
        for i in range(30):
            x=read(TMP/'growing'/tag/str(i)/'summary.json')
            if x['eligible']:ids.append(digest([x['pocket'],x['ref']['sha256']]))
    for rows in (d1,d2):
        name=rows[0]['panel']
        for slot in sorted(r['slot'] for r in rows):
            r=next(x for x in rows if x['slot']==slot)
            for arm in (['0','soft'] if name=='D2' else ['0']):
                f=read(TMP/'gen'/name/str(slot)/arm/'summary.json')['row']['files'].get('full')
                if f:ids.append(digest([r['pocket'],f['sha256']]))
    first=read(TMP/'gen/D1/16/0/summary.json')['row']['files']['full']['sha256']
    order=sorted(ids,key=lambda k:journals[k]['source']!=first)
    check(set(order)==set(journals) and digest([journals[k] for k in order])==audit['results'],'audit order')
    subjects=[]
    def checked(x,f,boxes,tests):
        measured(x,f,boxes,tests)
        if not f:return x
        key=digest([x['pocket'],f['sha256']])
        v=journals[key]
        check(v['key']==key and v['source']==f['sha256'] and v['legacy']==x['pb_pass'] and v['receptor']==boxes[x['pocket']]['protein'],'audit join')
        x.update(legacy_pb_pass=x['pb_pass'],legacy_joint=x['joint'],pb_missing='|'.join(v['missing']))
        x.update(v['tests'])
        x.update(pb_pass=v['strict'],joint=int(x['success'] and v['strict']))
        subjects.append(key)
        return x
    with patch.object(rr,'measured',checked):rr.final()
    check(len(subjects)==len(set(subjects))==300,'coverage')
    def table(p):return list(csv.DictReader(p.open()))
    old={r['name']:r for r in table(legacy/'SUMMARY_B1.csv')}
    now=table(R/'SUMMARY_B1.csv')
    for r in now:
        orig=old[r['name']]
        check(orig['success']==r['success'] and orig['n']==r['n'],'denominator')
        r.update(legacy_joint=orig['joint'],legacy_conditional_pct=orig['conditional_pct'],legacy_pb_pass=orig['pb_pass'])
    ci=table(R/'PAIRED_CI.csv')
    ci.extend(dict(r,comparison='legacy_'+r['comparison']) for r in table(legacy/'PAIRED_CI.csv') if r['comparison'].startswith(('D1','D2')) and r['metric'] in ['joint','conditional'])
    protocol=read('ACCEPTANCE_PLAN.json')
    original=[x for x in table(M28/'task1b/SLOTS.csv') if x['arm']=='0']
    previous=[read(TMP/'baseline_pb'/f"{r['panel']}_{r['slot']}.json") for r in original if r['world_sha']]
    check(len(previous)==base['total'] and digest(previous)==base['results'],'baseline completeness')
    slots=table(R/'SLOTS_B1.csv')
    strict_base={}
    for name in ('D1','D2'):
        a,b=[],[]
        for x in slots:
            if x['arm']!=name+'_B1':continue
            r,=[t for t in original if (t['panel'],t['slot'])==(name,x['slot'])]
            check((x['pocket'],x['seed'])==(r['pocket'],r['seed']),'strict pair')
            q=read(TMP/'baseline_pb'/f"{name}_{r['slot']}.json") if r['world_sha'] else None
            y=dict(pocket=r['pocket'],seed=int(r['seed']),success=int(r['success']),pb_pass=q['strict'] if q else None)
            y['joint']=int(y['success'] and y['pb_pass'])
            a.append(y)
            b.append(dict(pocket=x['pocket'],seed=int(x['seed']),success=int(x['success']),
                          pb_pass=int(x['pb_pass']) if x['pb_pass'] else None,joint=int(x['joint'])))
        check(len(a)==len(b)==90,'strict paired coverage')
        strict_base[name]=sum(x['joint'] for x in a)
        ci.extend(paired('strict_both_'+name+'_B1_minus_M25',a,b,['joint','conditional'],protocol['paired']))
    dump('SUMMARY_B1',now)
    dump('PAIRED_CI',ci)
    outcomes={r['name']:r for r in now}
    checks=read('FINAL_CHECKS.json')
    check(checks['decision']==read(legacy/'FINAL_CHECKS.json')['decision'],'decision sensitivity')
    status_doc=read('VINA_STATUS.json')
    fixed(R/'code/vina_status29.py',status_doc['script'])
    check(status_doc['total']==300 and status_doc['scored']==299,'Vina status')
    checks.update(vina_status_sha=sha(R/'VINA_STATUS.json'),vina_measured=status_doc['scored'],vina_unavailable=[status_doc['pdb']],
        dock22_policy='22/22 observed and true',legacy_dock22_sha=sha(legacy/'SUMMARY_B1.csv'),
        missing_checks=len(audit['missing']),baseline_missing_checks=len(base['missing']),strict_M25_joint=strict_base,
        baseline_recomputed=base['total'],recomputed=audit['total'],PB_missing_audit=sha(R/'PB_MISSING_AUDIT.json'),
        baseline_audit=sha(R/'PB_BASELINE_AUDIT.json'))
    write('FINAL_CHECKS.json',checks)
    f=R/'REPORT_B1_SM10A_ZH.md'
    def change(key):
        q,=[x for x in ci if x['comparison']=='strict_both_'+key+'_B1_minus_M25' and x['metric']=='joint']
        return f"{q['delta']:+.1f} 个百分点，95% 区间 [{q['lo']:+.1f}, {q['hi']:+.1f}]"
    message=f"""
## 结果解释

D2 纯联合扩散与 M2.5 的生成成功数同为 36/90。逃逸从 31 例降至 26 例，方向失败从 24 例增至 26 例。两者在生成成功的分子中都还有 7 例未通过内碰撞检查。软锚定把逃逸降到 19 例，但方向失败增至 29 例，成功分子中有 11 例未通过内碰撞检查。各类失败可重合。软锚定没有改善端到端 PB，保留 Base_A3 与 D2 装饰器作为默认后端。

299 个结构完成 Vina 1.2.5 的 Score、Min 与 Dock。独立晶体 3ZJU 含硼，Vina 拒绝 PDBQT 的 B 原子类型。保留该例原有化学结构和 PB、几何及 RMSD 结果，三项能量均记为空。晶体组能量均值的分母为 29。VINA_STATUS.json 保存失败原因与输入哈希。

## PoseBusters 缺失值复核

对本轮全部 {audit['total']} 个可评分结构和 m28 Base_A3 的 {base['total']} 个可评分结构按原始坐标重新跑 22 项检查。沿用原有能量阈值、构象种子和单线程设置。主结果要求每项有值且通过，未生成可评分结构的槽位继续计入端到端分母。

本轮 {len(audit['missing'])} 个分子有缺失项。D1 槽位 16 的内能参考构象生成失败，原有布尔转换把缺失值计为通过。原口径 D1 为 {old['D1_B1']['joint']}/90，严格口径为 {outcomes['D1_B1']['joint']}/90。D2 原口径为 {old['D2_B1']['joint']}/90，严格口径为 {outcomes['D2_B1']['joint']}/90。两种口径的最终判定一致。

预登记的 m28 对照保持 D1 63/90、D2 22/90。对 m28 的两组原始结构也按严格口径复核后，分别为 {strict_base['D1']}/90、{strict_base['D2']}/90。PAIRED_CI.csv 中 legacy 前缀保留双方原口径，strict_both 前缀给出双方严格口径。逐项缺失记录保存在 PB_MISSING_AUDIT.json 和 PB_BASELINE_AUDIT.json。

两边的内能缺失均发生在 D1 第 16 号槽位。双方均要求 22 项明确通过时，D1 的配对差为 {change('D1')}，D2 为 {change('D2')}。上文主表的 M25 行沿用预登记历史值，B1 和 soft 行均采用严格复核结果。
"""
    intro=f.read_text().replace('未达标项为 D2_joint、D2_paired。','D2 端到端 PB 未达 32/90，配对差值的 95% 区间也未排除零。')
    write(f,intro.rstrip()+'\n'+message+'\n## 本机复核\n\n在本实验目录运行 `bash code/finish29.sh`，从已锁定的本地评分记录重新核验并生成严格口径报告。该入口只用 CPU。运行 `sha256sum -c ARTIFACTS.sha256` 可单独核对公开文件。\n')
    names=[line.split('  ',1)[1] for line in (R/'ARTIFACTS.sha256').read_text().splitlines()]
    names+=['code/finish29.sh','code/vina_status29.py','VINA_STATUS.json','code/pb_audit29.py','code/pb_baseline29.py','code/finiteness29.py','PB_MISSING_AUDIT.json','PB_BASELINE_AUDIT.json']
    check(len(names)==len(set(names)) and all((R/n).is_file() and (R/n).resolve()==R/n and (R/n).stat().st_size<1000000 for n in names),'manifest')
    write('ARTIFACTS.sha256',''.join(f'{sha(R/n)}  {n}\n' for n in sorted(names)))
    status('STRICT_PB_CHECKS_PASSED',decision=checks['decision'],missing=checks['missing_checks'],old=strict_base)
if __name__=='__main__':main()
