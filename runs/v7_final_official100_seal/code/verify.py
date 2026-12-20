"""Offline checks only. No model, GPU, scoring runtime or archived structures needed."""
from pathlib import Path
import csv,json,hashlib,math,re
import xml.etree.ElementTree as ET
import numpy as np
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
def read(p):return json.loads((R/p).read_text())
def table(p):
    with (R/p).open() as f:return list(csv.DictReader(f))
def run():
    lock=read('DECISION_LOCK.json')
    assert read('DONE_1.json')['lock']==sha('DECISION_LOCK.json')==read('SCORING.json')['decisions']
    for p,v in lock['pins'].items():assert sha(p)==v
    assert read('FROZEN_AFTER.json')['before']==read('FROZEN_AFTER.json')['after']
    u=read('UNIT_TESTS.json')
    assert u['passed'] and u['parity']=={'A3':835,'Active':871}
    assert len(u['rigid'])==6 and all(len(v)==3 and np.max(v)<1e-4 for v in u['rigid'].values())
    assert u['coordinate_checked']==len(lock['records'])==1002 and u['local_max_error_A']<1e-5
    assert not any(lock[k] for k in ['training','diffusion','proposals'])
    assert read('CONTROL.json')['max_abs']==dict(score=0,min=0,dock=0)
    assert all(x['archive']==x['rerun'] for x in read('CONTROL.json')['controls'].values())
    assert len(read('CONTROL.json')['controls'])==10
    assert sha('SCORING.json')==read('DONE_2.json')['scores'] and sha('SCORES.csv')==read('SCORING.json')['file']
    assert sha('SUMMARY.json')==read('DONE_3.json')['summary'] and sha('PAIRED_CI.csv')==read('DONE_3.json')['ci']
    d=read('SUMMARY.json');data=table('SCORES.csv');cs=table('PAIRED_CI.csv')
    assert d['paired_rows']==len(cs) and len(data)==8000
    g={}
    for r in data:
        a=r['arm'];i=int(r['id']);s=int(r['slot'])
        assert s==len(g.setdefault(a,[])) and i==s//10 and int(r['seed'])==d['protocol']['seeds'][s%10]
        g[a].append(r)
        ok=int(r['success'])
        if a!='Base':
            p,k=a.split('/')
            key=lock['index'][p][s]
            assert bool(key)==bool(ok)
            if key:
                z=lock['records'][key][k]
                assert key==r['key'] and z['success']==ok and z['strict']==int(r['strict']) and z['added']==int(r['added'])
                assert z['geometry']['pairs75']==int(r['pairs75'])
                if k.endswith('D2'):assert int(r['extra_pairs'])==0
        assert int(r['strict'])==int(ok and int(r['added'])>0)
        for k in ('score','min','dock'):
            assert bool(r[k])==(ok and i!=24)
            if r[k]:assert math.isfinite(float(r[k]))
    assert len(g)==8 and all(len(t)==1000 for t in g.values())
    assert sum(a==b and bool(a) for a,b in zip(lock['index']['A3'],lock['index']['Active']))==704
    assert sum(v['success']=='0' for v in g[lock['primary']])==129
    # Recompute paired intervals using a direct gather of sampled pocket sums.
    levels={};checked=0
    for panel,ids in d['protocol']['panels'].items():
        ix=np.asarray(ids)
        levels[panel]=np.random.default_rng(642011).choice(ix,size=(2000,len(ids)),replace=True)
        for a,rs in g.items():
            sm=d['panels'][panel]['arms'][a]
            records=[r for r in rs if int(r['id']) in ids]
            assert len(records)==sm['n'] and sum(int(r['success']) for r in records)==sm['passed']
            for k in ('success','strict','clash75','new_clash','QED','SA','score','min','dock','optimized_valid'):
                z=[float(t[k]) for t in records if t[k]]
                assert len(z)==sm['metrics'][k]['n'] and abs(np.mean(z)-sm['metrics'][k]['mean'][0])<1e-10
    for c in cs:
        if c['contrast'] not in ('deco','model','progression','combined') or c['estimate']!='mean':continue
        k=c['metric']
        if k not in ('success','strict','score','min','dock','clash75','new_clash'):continue
        ref,cmp=[g[c[t]] for t in ('reference','comparison')]
        panel=c['panel'];scope=c['scope'];draw=levels[panel];ids=d['protocol']['panels'][panel]
        def boot(a,b):
            sums=np.zeros(100);counts=np.zeros(100)
            for j,(x,y) in enumerate(zip(a,b)):
                if not x[k]:continue
                if scope not in ('endpoints','own_pass') and not y[k]:continue
                if scope=='either_added' and not (int(x['added'])+int(y['added'])):continue
                if scope=='both_added' and not (int(x['added'])*int(y['added'])):continue
                sums[j//10]+=float(x[k]);counts[j//10]+=1
            return sums[ids].sum()/counts[ids].sum(),sums[draw].sum(axis=1)/counts[draw].sum(axis=1),counts[ids].sum()
        a,x,na=boot(ref,cmp);b,y,nb=boot(cmp,ref)
        assert na==int(c['n_ref']) and nb==int(c['n_cmp'])
        actual=[a,b,b-a,*np.quantile(y-x,[.025,.975])]
        expected=[float(c[t]) for t in ['ref','value','delta','delta_lo','delta_hi']]
        assert np.allclose(actual,expected,atol=1e-10,rtol=0),(c,actual)
        checked+=1
    assert checked==3*4*(2+4*5)
    case=read('CASE_INDEX.json')
    assert case['n']==len({x['id'] for x in case['cases']})==3 and case['max_rdkit_roundtrip_A']<1.e-4
    for x in case['cases']:
        assert all(v<0 for v in x['delta_final_minus_base'].values())
        for n,q in x['sdf'].items():
            path=R/x['dir']/(n+'.sdf')
            assert path.is_file() and sha(path)==q['sha256'] and q['max_error_A']<1.e-4
    for fig in ('PROGRESSION.svg','PAIRED.svg'):
        root=ET.parse(R/fig)
        assert len(root.findall('.//{http://www.w3.org/2000/svg}path'))>100
    for name in ['README.md','REPORT_V7_FINAL_OFFICIAL100_ZH.md']:
        for ref in re.findall(r'\]\(([^)]*)\)',(R/name).read_text()):
            assert ref=='ARTIFACTS.sha256' or (R/ref).exists(),ref
    print(json.dumps(dict(passed=True,slots=len(data),contrasts=len(cs),independent_bootstrap_checks=checked,cases=case['n'],decision=sha('DECISION_LOCK.json'))))
if __name__=='__main__':run()
