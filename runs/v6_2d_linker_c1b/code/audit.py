"""Offline trajectory verification. Reads only v6-2b train/val caches and the declared archives."""
import hashlib,json,os,math,datetime,sys
from collections import Counter
from pathlib import Path
import numpy as np

job=Path(__file__).resolve().parents[1]
big=Path(os.environ['CACHE_ROOT'])/job.name
old=job.parent/'v6_2c_linker_c1'
prev=big.parent/old.name
sys.path.insert(0,str(job.parent/'v6_2b_geom_cache/code'))
import reader

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def read(p):
    return json.loads((job/p).read_text())
def save(f,obj):
    p=job/f
    temp=p.with_suffix('.partial')
    temp.write_text(obj if isinstance(obj,str) else json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

MAIN='M2_OPEN_BASE'
W1='M2_OPEN_W1_SPARSE'
KEYS=('connected','physical','success','topology')
GUARDS=('collision_ok','ok_overlap','ok_target','ok_direction','absolute','ok_nonbond','ok_protein','region_ok')
def paired(a,b):
    return {k:dict(gain=a['counts'][k]-b['counts'][k],
        gained_ids=[x['id'] for x,y in zip(a['rows'],b['rows'],strict=True) if x[k]>y[k]],
        lost_ids=[x['id'] for x,y in zip(a['rows'],b['rows'],strict=True) if x[k]<y[k]])
        for k in KEYS+tuple('failed_'+f for f in GUARDS)}

def check_panel(arms):
    original=read(old/'RESULTS_C1.json')['sampling']
    cfg=read('CONFIG.json')
    cache=big.parent/'v6_2b_geom_cache'
    cd=reader.connect(cache,'cd_linker_bare')
    geom=reader.connect(cache,'geom_linker')
    index={i:(parent,n,seen) for i,parent,n,_,seen in reader.sample_index(cd,'val')}
    assert len(index)==5197 and sum(not x[-1] for x in index.values())==2383
    assert list(index)==cfg['validation_ids']['c']
    assert {x[0] for x in reader.sample_index(geom,'val') if not x[-1]}<=set(cfg['validation_ids']['g'])
    assert len(set(cfg['validation_ids']['g']))==1000
    ids=cfg['sampler']['ids']
    assert len(ids)==len({index[i][0] for i in ids})==32
    assert all(index[i][-1]==0 for i in ids)
    assert [x['id'] for x in original['C0']['rows']]==ids
    output={}
    for model,m in arms.items():
        if model in ('C0','C1_raw'):
            base=prev/'sampler_replay'/('samples_'+model.split('_')[0])
        elif model.startswith('C1b'):
            base=big/'acceptance'/('samples_'+model)
            if not base.is_dir():base=big/'decision_fast'/('samples_'+model)
            if not base.is_dir():base=big/'decision_recheck'/('samples_'+model)
            if not base.is_dir(): base=big/'decision'/('samples_'+model)
        else:base=big/'calibration'/('samples_'+model)
        assert len(m['rows'])==32
        counts=Counter()
        for r,a0 in zip(m['rows'],original['C0']['rows'],strict=True):
            assert all(r[k]==a0[k] for k in ('id','seed','n','prior','ref_smiles'))
            assert (r['parent'],r['n'],0)==index[r['id']]
            assert r['seed']==14317 and r['steps']==17
            assert r['topology']==int(r['ref_smiles']==r['output_smiles'])
            name=str(r['id'])+'_14317.json'
            a=read(base/MAIN/name)
            src=a['row']
            assert r['prior']==src['init'] and src['complete']
            assert [s['k'] for s in a['steps']]==list(range(17)) and all(s['alpha']==0 for s in a['steps'])
            assert [a['decisions'][str(k)]['components'] for k in [*range(0,17,2),17]]==r['main_components']
            assert r['W1']==int(src['eligible'] and not src['success'])
            final=src
            if r['W1']:
                t=read(base/W1/name)
                assert src['terminal']==t['row']['init']==t['steps'][0]['pre']
                assert r['W1_steps']==9 and [s['k'] for s in t['steps']]==list(range(8,17))
                assert any(s['alpha']>0 for s in t['steps'])
                def dist(v):
                    x=v.get('min_nonbond_A')
                    return math.inf if x is None else x
                tail=t['row']
                take=bool(tail['complete'] and (tail['success'] or dist(tail)>dist(src)))
                assert take==bool(r['adopted'])
                if take:final=tail
            else: assert r['W1_steps']==0 and r['adopted']==0
            assert all(r[k]==final[k] for k in KEYS[:3]+('terminal','output_hash'))
            assert all(r['failed_'+k]==int(not final[k]) for k in GUARDS)
            assert final['physical']==int(all(final[k] for k in ('valid','connected','collision_ok','region_ok','absolute')))
            assert r['success']==int(final['physical'] and final['ok_target'] and final['ok_direction'])
            counts.update({k:r[k] for k in m['counts']})
        for key,n in m['counts'].items():
            assert n==counts[key] and n/32==m['rates'][key]
        raw=m['rows']
        output[model]=dict(main=32,w1=counts['W1'],adopted=counts['adopted'],
            disconnected_by_refresh={str(k):sum(r['main_components'][j]>1 for r in raw)
                                      for j,k in enumerate([*range(0,17,2),17])},
            intermediate_disconnected=sum(max(r['main_components'][:-1])>1 for r in raw),
            collision_and_target=sum(r['failed_collision_ok']*r['failed_ok_target'] for r in raw),
            direction_only_after_physical_and_target=sum(r['physical']*(1-r['failed_ok_target'])*r['failed_ok_direction'] for r in raw),
            strata={group:{k:sum(r[k] for r in raw if r['stratum']==group) for k in KEYS}
                    for group in ('2-3','4-6','7+')})
    return output

def phase1_check():
    ph=read('PHASE1_CALIBRATION_32.json')
    assert sha(job/'PHASE1_CALIBRATION_32.json')==read('CONFIG.json')['phase1_sha256']
    assert len(ph['arms'])==6 and ph['first_arm_reproduced']==52
    trace=check_panel(ph['arms'])
    for label,v in ph['paired'].items():
        a,b=label.split(' minus ')
        assert v==paired(ph['arms'][a],ph['arms'][b])
    return trace
if __name__=='__main__':
    print(json.dumps(phase1_check(),indent=2))
