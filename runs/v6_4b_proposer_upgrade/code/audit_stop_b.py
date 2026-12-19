"""Read-only verification of the Stage 3 scientific stop. Never releases a test item."""
from common_b import (A,R,BIG,SEAL,OLD,RECIPES,read,oldread,write,sha,now,locks)
from audit_b import training,protect,snapshot
from collections import defaultdict
from pathlib import Path
import csv,json,gzip,math,re,subprocess
import numpy as np
import torch

def csv_rows(n):
    with gzip.open(A/n,'rt') as f:
        return list(csv.DictReader(f))

def verify_draws():
    rows=csv_rows('val_select.csv.gz')
    labels=csv_rows('val_select_tokens.csv.gz')
    with np.load(A/'core_static.npz') as tab:
        weights=tab['heavy'].astype(int).tolist()
    def mass(bag):
        return sum(weights[i] for i in bag)
    # Collapse duplicate parent identities via first record in id order.
    refs=defaultdict(dict)
    for r,t in sorted(zip(rows,labels,strict=True),key=lambda z:int(z[1]['id'])):
        assert r['id']==t['id'] and r['parent']==t['parent']
        refs[r['pocket']].setdefault(r['identity'],mass(map(int,t['bag'].split())))
    assert len(refs)==5103
    jobs=[(h,s) for h in sorted(refs) for s in (14317,28109,46703)]
    offline=read('OFFLINE_RESULTS.json')
    grid=read('CALIBRATION.json')
    assert grid['winner']==RECIPES[0] and grid['selected'] is None
    assert [v['temperature'] for v in grid['grid']]==[.85,.95,1.,1.10]
    assert len(offline['logs'])==15
    counts={}
    for label,f in offline['logs'].items():
        path=R/f['path']
        assert sha(path)==f['sha256']
        a=b=n=0
        error=[]
        with gzip.open(path,'rt') as handle:
            for (p,s),line in zip(jobs,handle,strict=True):
                data=json.loads(line)
                assert (data['pocket'],data['seed'])==(p,s)
                tries=data['attempts']
                assert 1<=len(tries)<=8
                for j,x in enumerate(tries,1):
                    assert x['attempt']==j and x['nodes']<=25000
                    assert x['status'] in {'feasible','proven_infeasible','budget_exceeded'}
                    if x['status']=='feasible':
                        assert j==len(tries) and x['layout_total']<=250000 and x['witness']
                a+=int(tries[0]['status']=='feasible')
                b+=int(tries[-1]['status']=='feasible')
                n+=len(tries)
                assert tries[-1]['status']=='feasible' or len(tries)==8
                x=mass(tries[0]['bag'])
                error.append(sum(abs(x-y) for y in refs[p].values())/len(refs[p]))
        counts[label]=dict(tasks=len(error),attempts=n,first=a,by8=b,mae=math.fsum(error)/len(error))
    def match(label,row):
        d=counts[label]
        assert (d['tasks'],d['first'],d['by8'],d['attempts'])==(row['slots'],row['first_ok'],row['accepted'],row['proposals'])
        assert abs(d['mae']-row['first']['metrics']['heavy_MAE'])<1.e-10
        return d
    for k in [OLD]+RECIPES:
        for mode in ['Real','Null','Donor']:
            match(k+'_'+mode,offline['free'][k][mode]['all'])
    first=counts[RECIPES[0]+'_Real_0.85']['mae']
    for x in grid['grid']:
        temp=x['temperature']
        name=grid['winner']+'_Real'+('' if temp==1. else '_'+str(temp))
        d=match(name,x['summary']['all'])
        assert d['tasks']==15309 and d['mae']>4.
        assert d['first']/15309>=.8 and d['by8']/15309>=.97 and d['mae']-first<=.50
        assert not x['eligible'] and x['gates']==dict(by8=True,first=True,mae=False,relative_mae=True)
        score=(x['summary']['all']['first']['metrics']['diversity']+x['summary']['double_unseen']['first']['metrics']['novel'])/2
        assert score==x['score']
    return counts

def run():
    stopped=read('STATE.json')
    assert stopped['status']=='BLOCKED' and stopped['stage']=='3'
    err=read('ERROR.json')
    assert err['kind']=='Blocked' and err['detail']==stopped['message']=='No temperature satisfies the four validation gates. No test release.'
    assert (R/'logs/train.exit').read_text().strip()=='0' and (R/'logs/offline.exit').read_text().strip()=='1'
    assert not any((R/'logs'/f'{t}.exit').exists() for t in ('release','denovo4','quality4','score4'))
    assert not BIG.exists() and not BIG.is_symlink()
    absent=[SEAL+'.json',SEAL+'.sha256','TEST_CACHE_AUDIT.json','TEST_TASKS.json','TASKS.jsonl','PROPOSALS.jsonl',
           'DENOVO_30_RESULTS.json','PAIRED_30.json','SCORING.json','cases']
    assert not any((R/n).exists() for n in absent)
    locks()
    snapshot()
    assert read('CACHE_AUDIT.json')['regenerated']==0
    assert read('UNIT_TESTS.json')['passed'] and read('DISPATCH_REGRESSION.json')['passed']
    tests=read('WITNESS_UPGRADE_TESTS.json')
    assert tests['development_passed'] and tests['reference'] is None
    for q in sorted(R.glob('incident_*')):
        subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],check=True,cwd=q)
    best=training()
    teacher=read('TEACHER_RESULTS.json')
    assert teacher[OLD]['baseline_reproduced']
    for k,v in teacher.items():
        assert sha(R/v['paired'])==v['paired_sha']
    with gzip.open(A/'paired_Proposer_B.json.gz','rt') as f:
        original=json.load(f)
    with gzip.open(R/teacher[OLD]['paired'],'rt') as f:
        repeated=json.load(f)
    old=oldread('TRAINING_RESULTS.json')[OLD]
    for mode in ['Real','Null','Donor']:
        for subset in ('all','double_unseen'):
            assert repeated[mode]['macro'][subset]==original[mode][subset]
            assert teacher[OLD]['metrics'][mode][subset]==old['metrics'][mode][subset]
    decision=read('RECIPE_SELECTION.json')
    elig=[]
    for k in RECIPES:
        v=decision['scores'][k]
        gaps=v['gaps']
        passes=gaps['Null']['value']>.30 and gaps['Donor']['value']>.60 and min(d['ci95'][0] for d in gaps.values())>0.
        assert passes==v['eligible'] and v['double_unseen']==best[k]['score'] and v['all']==best[k]['all']
        if passes:elig.append(k)
    assert elig==decision['shortlist']==[decision['winner']]==[RECIPES[0]]
    draws=verify_draws()
    device=read('DEVICE.json')
    assert device['visible_count']==1 and device['deterministic'] and not device['amp'] and not device['matmul_tf32'] and not device['cudnn_tf32']
    assert all(r['before'][2:4]==[device['uuid'],device['bus']] and r['runtime_matched'] and int(r['before'][5])<1024 and int(r['before'][6])<10 for r in device['checks'])
    assert {r['stage'] for r in device['checks']}=={'gates+train','offline'}
    assert not (R/'tmp/after_offline.csv').read_text().strip()
    assert not torch.cuda.is_initialized()
    assert protect()==read('PROTECTED_START.json')
    report=R/'REPORT_V6_4B_ZH.md'
    for href in re.findall(r'\]\(([^)]+)\)',report.read_text()):
        if href not in ('ARTIFACTS.sha256','STAGE3_STOP_AUDIT.json'):
            assert (R/href).exists(),href
    audit=dict(status='BLOCKED',stage='3',verified_at=now(),verified_through_stop=True,experiment_completed=False,
        reason='All four mean first-draw heavy atom absolute errors exceed 4.0. No fallback, no release.',
        first_draw_denominator='Equal-weight pockets. Within each pocket, three seeds and distinct parent identities equally weighted.',
        held_out_released=False,test_slots_executed=0,test_slots_planned=360,official_100_access=False,
        held_out_outputs_absent=absent,reference_recovery=None,temperature=None,final_model=None,pretraining_steps=0,
        extractions=0,updates=30000,protected_changes=[],gpu_released=True,baseline_reproduced=True,recipe=elig[0],
        checkpoint_sha={k:v['sha256'] for k,v in best.items()},report_sha=sha(report),
        independent_validation=draws,distinct_validation_slots=sum(x['tasks'] for x in draws.values()),
        attempts=sum(x['attempts'] for x in draws.values()),T1_reused=True,
        method='Independent recount from all compressed per-proposal logs. No model forward and no test data.')
    write('STAGE3_STOP_AUDIT.json',audit)
    assert read('STATE.json')==stopped and read('ERROR.json')==err
    ps=sorted(p for p in R.rglob('*') if 'tmp' not in p.relative_to(R).parts and p!=R/'ARTIFACTS.sha256' and p.is_file())
    assert all(not p.is_symlink() for p in ps)
    write('ARTIFACTS.sha256',''.join(f'{sha(p)}  ./{p.relative_to(R)}\n' for p in ps))
    subprocess.run(['sha256sum','--quiet','-c','ARTIFACTS.sha256'],cwd=R,check=True)
    print('Verified scientific stop, files, validation slots, proposals:',len(ps),audit['distinct_validation_slots'],audit['attempts'])

if __name__=='__main__':run()
