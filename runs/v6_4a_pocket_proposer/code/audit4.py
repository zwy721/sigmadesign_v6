"""Read-only final consistency and provenance checks. Mark complete only after all reports are present."""
from base4 import *
from lock4 import snapshot,source_lock
from release4 import sealed
import csv,re,gzip,math
from collections import Counter
def verify():
    doc,plan=sealed()
    assert (R/'logs/score4.exit').read_text().strip()=='0'
    assert not (R/'ERROR.json').exists()
    s=read('STATE.json')
    a=read('DENOVO_30_RESULTS.json')
    assert read('BACKEND_LOCK.json')['hashes']==source_lock()
    assert read('INPUT_LOCK.json')==assets()==read('FROZEN_AFTER.json')['assets']
    assert read('FROZEN_AFTER.json')['before']==read('FROZEN_AFTER.json')['after']==read('BACKEND_SMOKE_TEST.json')['after']
    assert read('UNIT_TESTS.json')['passed'] and read('BACKEND_SMOKE_TEST.json')['passed']
    assert read('PHOSPHATE_REGRESSION.json')['passed']
    for name in ('ARTIFACTS_STAGE0','RESUME_CODE','EVAL_CODE','POST_CODE','SMOKE_CODE','GATES_CODE','FINAL_SELECTION'):
        subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],cwd=R,check=True)
    subprocess.run(['sha256sum','--quiet','-c','../INCIDENT_ORIGINAL.sha256'],cwd=R/'incident_smoke_atommap',check=True)
    old=read('PROTECTED_START.json');after=snapshot()
    changed=[k for k in old if old[k]!=after.get(k)]
    assert not changed,changed
    assert all(sha(R/n)==v for n,v in read('POCKET_SPLIT_AUDIT.json')['digests'].items())
    assert all(sha(R/q['path'])==q['sha256'] for q in read('OFFLINE_RESULTS.json')['logs'].values())
    cfg=read('CONFIG.json')
    summary={};checkpoints={}
    for stage,(steps,interval,first,last) in cfg['stages'].items():
        rec=read('curve_'+stage+'.json')
        assert rec['updates']==steps and [item['step'] for item in rec['evaluations']]==list(range(interval,steps+1,interval))
        best=min(rec['evaluations'],key=lambda t:t['score'])
        assert (best['step'],best['score'])==(rec['best']['step'],rec['best']['score'])
        assert sha(R/rec['best']['file'])==rec['best']['sha256']
        checkpoints[rec['best']['file']]=rec['best']['sha256']
        with (R/'logs'/(stage+'.csv')).open() as f:
            for ix,x in enumerate(csv.DictReader(f),start=1):
                assert ix==int(x['step']) and all(math.isfinite(float(y)) for y in x.values())
                lr=last+.5*(first-last)*(1+math.cos(math.pi*(ix-1)/(steps-1)))
                assert abs(lr-float(x['lr']))<1.e-14
        assert ix==steps
        summary[stage]=ix
    assert set(checkpoints)=={p.name for p in R.glob('*.pt')} and sum(summary.values())==71000
    assert read('curve_EqV2.json')['initial']==read('curve_GeomOnly.json')['initial']
    assert read('curve_Proposer_B.json')['initial']==read('curve_GEOM.json')['best']['digest']
    assert doc['checkpoint']['sha256']==checkpoints[doc['checkpoint']['file']]
    jobs=[json.loads(v) for v in (R/'TASKS.jsonl').read_text().splitlines()]
    att=[json.loads(v) for v in (R/'PROPOSALS.jsonl').read_text().splitlines()]
    flags=Counter(v['slot'] for v in att)
    assert len(jobs)==360 and len(flags)==360
    assert read('TEST_TASKS.json')['final']==sha(R/'FINAL_SELECTION.json')
    tiny=read('EXPOSURE_AUDIT.json')['strict_n']
    assert a['groups']['pipeline_strict']['n']==tiny
    total=0;proof={}
    report=(R/'REPORT_V6_4A_PROPOSER_ZH.md').read_text()
    for method,d in a['groups']['all']['metrics'].items():
        rows=[x for x in jobs if x['method']==method]
        h=Counter(x['pocket'] for x in rows)
        assert len(h)==30 and set(h.values())=={3} and len(rows)==90 and d['slots']==90 and d['pockets']==30
        assert all(flags[v['slot']]==v['attempts'] for v in rows)
        assert sum(x['attempts'] for x in rows)==d['proposals']
        total+=d['proposals']
        for metric,n in d['counts'].items():
            assert n==sum((x['first_ok'] if metric=='first_ok' else x['output'].get(metric,0)) for x in rows),metric
            if metric in d['rates']:assert d['rates'][metric]==n/90
        for metric,n in d['pass3'].items():
            assert n==len({v['pocket'] for v in rows if v['output'][metric]}) and d['pass3_rate'][metric]==n/30
        assert f"{d['counts']['success']}/90" in report
        proof[method]=dict(n=len(rows),pockets=len(h),success=d['counts']['success'],pass3=d['pass3']['success'])
    assert total==len(att)
    cases=read('CASE_INDEX.json');hs=set()
    for case in cases['items']:
        path=R/case['path'];assert sha(path/'case.json')==case['meta_sha']
        assert case['pocket'] not in hs
        hs.add(case['pocket'])
        for label,c in read(path/'case.json')['checks'].items():
            assert c['all_atom_maps_zero'] and c['max_error_A']<.0001 and c['sha256']==sha(path/(label+'.sdf'))
    assert cases['exported']==min(8,cases['available'])==len(hs) and cases['sdf_files']==len(list((R/'cases').rglob('*.sdf')))
    for ref in re.findall(r'\]\(([^)]+)\)',report):
        if '://' not in ref and ref!='FINAL_AUDIT.json':assert (R/ref.split('#')[0]).exists(),ref
    device=read('DEVICE.json')
    assert all(row['before'][2]==device['uuid'] and row['before'][3]==device['bus'] and row['runtime_matched'] and int(row['before'][5])<1024 and int(row['before'][6])<10 for row in device['checks'])
    assert not (R/'tmp/after_denovo4.csv').read_text().strip()
    audit=dict(complete=True,checks_time=now(),parent=read('RESUME_AUDIT.json')['base_commit'],
        changed_protected=changed,new_untracked_roots=sorted(set(after)-set(old)),
        pinned_inputs=7,frozen_ok=True,split_unchanged=True,training_updates=summary,updates=sum(summary.values()),
        checkpoint_sha=checkpoints,reference_unchanged=True,selection=sha(R/'FINAL_SELECTION.json'),tasks=360,proposals=total,
        gpu3_released=True,methods=proof,case_files=cases['sdf_files'],strict_pockets=tiny,scoring=read('SCORING.json')['status'],
        frozen=sha(R/'FROZEN_AFTER.json'),report=sha(R/'REPORT_V6_4A_PROPOSER_ZH.md'))
    write('FINAL_AUDIT.json',audit)
    state('complete','全部阶段完成。测试清单、原始资产、冻结参数、受保护目录、360 槽终态及汇总分母核验通过。',status='COMPLETED',updates=71000,slots=360)
    files=sorted(p for p in R.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(R).parts and p!=R/'ARTIFACTS.sha256')
    assert all(not p.is_symlink() for p in files)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in files))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
    print('verified',len(files),proof)
if __name__=='__main__':execute('audit',verify)
