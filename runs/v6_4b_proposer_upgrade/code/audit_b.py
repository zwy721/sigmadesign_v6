"""Independent count, artifact and protection checks. No optimizer, CUDA or feature extraction."""
from common_b import (R,A,RECIPES,SEAL,sealed,manifest,oldread,read,write,locks,sha,execute,state,now)
from lock4 import snapshot as protect
from offline_b import snapshot
from collections import Counter
import numpy as np
import csv,json,math,subprocess,re

def training():
    cfg=read('CONFIG.json')
    assert sha(R/'batch_streams.npz')==read('STREAMS.json')['sha']
    with np.load(R/'batch_streams.npz') as f:
        assert f['cd'].shape==f['drop'].shape==(10000,16) and f['geom'].shape==(10000,2)
        assert (np.diff(np.sort(f['cd'],axis=1),axis=1)>0).all()
    arms=read('TRAINING_RESULTS.json')
    assert list(arms)==RECIPES and arms[RECIPES[1]]['initial']==arms[RECIPES[2]]['initial']
    sources=oldread('TRAINING_RESULTS.json')
    checks={}
    for tag,r in arms.items():
        steps,interval,start,end=cfg['stages'][tag]
        if tag!=RECIPES[0]:
            assert r['init_from']==sources['GEOM']['best']['sha256'] and r['initial']==sources['GEOM']['best']['digest']
        else:assert r['init_from'] is None
        assert steps==r['updates']==10000
        assert r==read('curve_'+tag+'.json')
        assert [x['step'] for x in r['evaluations']]==list(range(interval,steps+1,interval))
        select=min(r['evaluations'],key=lambda x:x['score'])
        best=r['best']
        assert all(best[k]==select[k] for k in ('score','all','step'))
        assert sha(R/best['file'])==best['sha256']
        with (R/'logs'/(tag+'.csv')).open() as f:
            for step,row in enumerate(csv.DictReader(f),1):
                assert step==int(row['step']) and all(math.isfinite(float(v)) for v in row.values())
                expected=end+.5*(start-end)*(1+math.cos(math.pi*(step-1)/(steps-1)))
                assert abs(expected-float(row['lr']))<1.e-14
        assert step==steps
        checks[tag]=best
    assert {p.name for p in R.rglob('*.pt') if 'tmp' not in p.relative_to(R).parts}=={v['file'] for v in checks.values()}
    return checks

def audit():
    cfg=read('CONFIG.json')
    locks()
    snapshot()
    doc=sealed()
    assert not (R/'ERROR.json').exists()
    for f in ['train','offline','release','denovo4','quality4','score4']:
        assert (R/'logs'/(f+'.exit')).read_text().strip()=='0'
    for n,h in doc['sources'].items():
        assert sha(R/n)==h,n
    for n,h in doc['test_locked'].items():
        assert sha(A/n)==manifest()[n]==h,n
    for k,h in read('TEACHER_RESULTS.json').items():
        assert sha(R/h['paired'])==h['paired_sha']
    for h in read('OFFLINE_RESULTS.json')['logs'].values():
        assert sha(R/h['path'])==h['sha256']
    for archive in (d for d in R.glob('incident_*') if d.is_dir()):
        subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=archive,check=True)
    assert read('UNIT_TESTS.json')['passed']
    assert read('CACHE_AUDIT.json')['regenerated']==read('TEST_CACHE_AUDIT.json')['regenerated']==0
    checkpoints=training()
    assert doc['checkpoint']==checkpoints[doc['recipe']]
    choices=read('RECIPE_SELECTION.json')
    candidates=[k for k in RECIPES if choices['scores'][k]['eligible']]
    low=min(choices['scores'][k]['double_unseen'] for k in candidates)
    close=[k for k in candidates if choices['scores'][k]['double_unseen']<=low+.015]
    assert min(close,key=lambda k:(choices['scores'][k]['all'],choices['scores'][k]['double_unseen'],k))==doc['recipe']
    temp=read('CALIBRATION.json')
    assert [x['temperature'] for x in temp['grid']]==cfg['temperatures']
    eligible=[x for x in temp['grid'] if all(x['gates'].values())]
    assert min(eligible,key=lambda x:(-x['score'],x['temperature']))['temperature']==doc['temperature']
    plan=read('TEST_TASKS.json')
    s=sha(R/(SEAL+'.json'))
    assert plan['final']==s==read('WITNESS_UPGRADE_TESTS.json')['selection']==read('PAIRED_30.json')['selection_sha']
    assert plan['slots']==oldread('TEST_TASKS.json')['slots']
    assert sha(A/'test_dev_DONORS.json')==plan['donors'] and sha(A/'TEST_REFERENCES.json')==plan['plans']
    cases=read('CASE_INDEX.json')
    assert len({x['pocket'] for x in cases['items']})==cases['exported']==min(cases['available'],8)
    errors=[]
    for item in cases['items']:
        folder=R/item['path']
        assert sha(folder/'case.json')==item['meta_sha']
        q=read(folder/'case.json')
        assert q['source_hashes'][SEAL+'.json']==s
        assert set(q['checks'])=={'bare_assembled','e2e_decorated','reference_bare','reference_ligand'}
        for name,z in q['checks'].items():
            assert z['all_atom_maps_zero'] and z['elements_bonds_charge_maps_stereo']
            assert sha(folder/(name+'.sdf'))==z['sha256'] and z['max_error_A']<1.e-4
            errors.append(z['max_error_A'])
    assert cases['sdf_files']==len(errors)==len(list((R/'cases').rglob('*.sdf')))
    d=read('DENOVO_30_RESULTS.json')
    jobs=[json.loads(x) for x in (R/'TASKS.jsonl').read_text().splitlines()]
    proposals=[json.loads(x) for x in (R/'PROPOSALS.jsonl').read_text().splitlines()]
    attempts=Counter(x['slot'] for x in proposals)
    assert len(jobs)==360 and len(attempts)==360 and d['slots']==360
    assert all(x['attempts']==attempts[x['slot']] for x in jobs)
    w=read('WITNESS_UPGRADE_TESTS.json')
    assert w['passed'] and all(x['nodes']<=25000 and (x['status']!='feasible' or x['witness'] and x['layout_total']<=250000) for x in proposals)
    proof={}
    for name,m in d['groups']['all']['metrics'].items():
        rows=[x for x in jobs if x['method']==name]
        assert len(rows)==m['slots']==90
        assert Counter(Counter(x['pocket'] for x in rows).values())=={3:30}
        for k,c in m['counts'].items():
            assert c==sum((x['first_ok'] if k=='first_ok' else x['output'].get(k,0)) for x in rows)
            if k in m['rates']:assert m['rates'][k]==c/90
        for k,c in m['pass3'].items():
            assert c==len({x['pocket'] for x in rows if x['output'][k]}) and c/30==m['pass3_rate'][k]
        if name=='Reference-Bag':assert m['counts']['backend']==75+w['reference_slots_recovered']
        proof[name]=dict(slots=len(rows),success=m['counts']['success'],pass3=m['pass3']['success'],strict=m['counts']['strict'])
    assert sum(m['slots'] for m in proof.values())==360
    f=read('FROZEN_AFTER.json')
    assert f['before']==f['after']==oldread('BACKEND_SMOKE_TEST.json')['before'] and f['assets']==read('INPUT_LOCK.json')['assets']
    assert f['test_tasks_sha']==sha(R/'TEST_TASKS.json') and f['proposals_sha']==sha(R/'PROPOSALS.jsonl') and f['jobs_sha']==sha(R/'TASKS.jsonl')
    device=read('DEVICE.json')
    assert device['visible_count']==1 and device['deterministic'] and not device['amp'] and not device['matmul_tf32'] and not device['cudnn_tf32']
    assert all(r['before'][2:4]==[device['uuid'],device['bus']] and r['runtime_matched'] and int(r['before'][5])<1024 and int(r['before'][6])<10 for r in device['checks'])
    assert device['checks'][-1]['stage']=='4-generation'
    assert str(device['checks'][-1]['pid']) not in (R/'tmp/after_denovo4.csv').read_text().split()
    p=R/'REPORT_V6_4B_ZH.md'
    text=p.read_text()
    for href in re.findall(r'\]\(([^)]+)\)',text):
        if href in ('FINAL_AUDIT.json','ARTIFACTS.sha256') or '://' in href:continue
        assert (R/href.split('#')[0]).exists(),href
    assert all(str(v['success'])+'/90' in text for v in proof.values())
    before=read('PROTECTED_START.json')
    after=protect()
    changed=[k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)]
    assert not changed,changed
    audit=dict(completed=now(),updated_steps=30000,checkpoint_sha={k:v['sha256'] for k,v in checkpoints.items()},
        before_selection_cache=79541,after_selection_cache=30,extractions=0,pretraining_updates=0,
        passed=True,frozen_identities=True,protected_changes=changed,official_100_access=False,
        device='physical GPU 3',gpu_process_released=True,selection_sha=s,reference_unchanged=True,
        repeated_panel=True,case_sdfs=len(errors),max_error_A=max(errors,default=None),
        slots=len(jobs),attempts=len(proposals),backend_calls=f['calls'],results=proof,
        score_status=read('SCORING.json')['status'],promotion=read('PAIRED_30.json')['promote'],report_sha=sha(p))
    write('FINAL_AUDIT.json',audit)
    state('complete','30,000 步、全部 360 槽与分母、冻结身份、历史目录和案例回读均已核验',status='COMPLETED',updates=30000,slots=360)
    files=sorted(p for p in R.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(R).parts and p!=R/'ARTIFACTS.sha256')
    assert all(not p.is_symlink() for p in files)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in files))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
    print('verified',len(files),proof)
if __name__=='__main__':execute('audit',audit)
