"""Paired IID pocket draws; never sample the ten slots independently."""
from locked import *
import numpy as np,itertools
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
from functools import lru_cache
UARMS=[k.replace('_Ctrl_','_U1_') for k in ARMS]
from compare import baseline_manifest,M25SEAL,v7_geometry
PARMS=[k.replace('_Ctrl_','_M25_') for k in ARMS]
LABELS=['v7-final']+UARMS+ARMS+PARMS
CONTRASTS=[pair for a,u,p in zip(ARMS,UARMS,PARMS) for pair in [(a,u),(p,a),(a,'v7-final'),(p,u),(p,'v7-final')]]

BASE_METRICS=METRICS.copy()
METRICS=BASE_METRICS+['heavy','LE','bad_direction','escaped','PB_joint']
UNCOND={'success','strict','bad_direction','escaped'}
def baselines():
    baseline_manifest()
    base=historical()
    doc=read(checked(M25SEAL,'SUMMARY.json'))
    src=checked(M25SEAL,'SLOTS.csv')
    fixed(src,doc['checks']['slot_sha'])
    fixed(F/'SCORES.csv',doc['checks']['archive_sha'])
    with src.open() as f:
        count=Counter()
        for r in csv.DictReader(f):
            a=r['arm']
            j=int(r['slot'])
            check(j==count[a] and int(r['id'])==j//10 and int(r['seed'])==SEEDS[j%10],'archived order')
            count[a]+=1
            if a in UARMS+PARMS:
                for k in ('arm','smiles_2d','exact_sha','failure'):check(k in r,'old schema')
                strings=('arm','smiles_2d','exact_sha','failure','world_sha256','key','original_arm','decision',
                         'source','input_bag','final_bag','molblock_sha','local_reason','dock_reason')
                for k,y in r.items():
                    if k in strings:continue
                    r[k]=float(y) if y else None
                    if r[k] is not None:
                        check(math.isfinite(r[k]),'nonfinite U1 data')
                        if r[k].is_integer():r[k]=int(r[k])
                base[a].append(r)
            else:
                q=base[a][j]
                for k,y in q.items():
                    if k=='heavy':continue
                    check(y==r[k] or (y is None and not r[k]) or
                          (isinstance(y,(int,float)) and float(r[k])==y),'archive slot drift '+a+' '+k)
        check(count==Counter({a:1000 for a in list(HIST.values())+UARMS+PARMS}),'historical coverage')
    doc['v7_pb_n']=v7_geometry(base)
    return base,doc
def derive(x):
    x['bad_direction']=int(not x['success'] and 'bad_direction' in x['failure'].split('|'))
    x['escaped']=int(not x['success'] and 'escaped' in x['failure'].split('|'))
    if not x['success']:return
    check(x['heavy']>0,'heavy atom count')
    x['LE']=x['dock']/x['heavy'] if x.get('dock') is not None else None
    if x['arm'] in UARMS+ARMS+PARMS or 'bad_bonds' in x:
        x['PB_joint']=int(not any(x[k] for k in ('bad_bonds','bad_angles','pb_clashes','hard_protein','hard_intra'))
                          and all(x[k] for k in ('valence_ok','sanitize_ok','stereo_ok')))

FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
@lru_cache(None)
def fingerprint(s):return FP.GetFingerprint(Chem.MolFromSmiles(s))
def within(group):
    fp=[fingerprint(r['smiles_2d']) for r in group if r['success']]
    if len(fp)<2:return []
    return [float(np.mean([1.-DataStructs.TanimotoSimilarity(a,b) for a,b in itertools.combinations(fp,2)]))]
def bootstrap(n):
    draws=np.random.default_rng(642011).integers(0,n,size=(2000,n))
    w=np.zeros((2001,n),dtype=np.float64)
    w[0]=1.
    np.add.at(w[1:],(np.arange(2000)[:,None],draws),1.)
    check((w.sum(1)==n).all(),'cluster sampling')
    return w
def stats(w,g):
    total=w@np.array([sum(q) for q in g],float)
    n=w@np.array([len(q) for q in g],float)
    check(np.isfinite(total).all(),'nonfinite bootstrap')
    valid=n>0
    return (np.divide(total,n,out=np.zeros_like(total),where=valid),valid,int(n[0]),sum(bool(v) for v in g))
def CI(x,m):
    if not m[0]:return [None,None,None]
    v=x[1:][m[1:]]
    return [float(x[0]),*(np.quantile(v,[.025,.975]).tolist() if len(v) else [None,None])]
def groups(arr,metric):
    if metric in ('pass3','pass10','strict10'):
        label='strict' if metric=='strict10' else 'success'
        return [[int(any(r[label] for r in g[:3 if metric=='pass3' else 10]))] for g in arr]
    if metric=='within_macro':return [within(g) for g in arr]
    return [[r[metric] for r in g if (metric in UNCOND or r['success']) and r.get(metric) is not None] for g in arr]
def pair(w,a,b,k,panel,scope,l,r):
    x,m,n,p=l
    y,h,q,u=r
    both=m&h
    d=CI(x-y,both)
    return dict(panel=panel,comparison=a,reference=b,metric=k,scope=scope,n_cmp=n,n_ref=q,ids_cmp=p,ids_ref=u,
                value=CI(x,m)[0],ref=CI(y,h)[0],delta=d[0],delta_lo=d[1],delta_hi=d[2],valid_draws=int(both[1:].sum()))
def analyze(data,name,ids,tab,archive):
    w=bootstrap(len(ids))
    summary={}
    arr={a:[data[a][10*i:10*i+10] for i in ids] for a in LABELS}
    estimates={}
    for a,blocks in arr.items():
        est={}
        summary[a]=dict(n=10*len(ids),passed=sum(int(r['success']) for g in blocks for r in g),
             strict_count=sum(int(r['strict']) for g in blocks for r in g),
             failures=Counter(k for g in blocks for r in g if not r['success'] for k in r['failure'].split('|') if k),
             metrics=est)
        for k in METRICS:
            t=estimates[a,k]=stats(w,groups(blocks,k))
            v=CI(*t[:2])
            est[k]=dict(n=t[2],ids=t[3],mean=v)
            if a not in ARMS and k in BASE_METRICS:
                old=archive['arms'][a]['metrics'][k]
                check(t[2]==old['n'] and np.allclose(v,old['mean'],rtol=0.,atol=1e-10),
                      f'archived point/CI drift {a}/{name}/{k}')
        if a not in ARMS:
            check(summary[a]['failures']==archive['arms'][a]['failures'],'failure tags')
    for a,b in CONTRASTS:
        for metric in METRICS:
            if metric=='PB_joint' and not estimates[b,metric][2]:continue
            scope='endpoints' if metric in METRICS[:5] or metric in UNCOND else 'own_pass'
            tab.append(pair(w,a,b,metric,name,scope,estimates[a,metric],estimates[b,metric]))
            if scope=='endpoints' or metric=='within_macro':continue
            left=[];right=[]
            for x,y in zip(arr[a],arr[b]):
                common=[(u[metric],v[metric]) for u,v in zip(x,y) if u['success'] and v['success']
                        and u.get(metric) is not None and v.get(metric) is not None]
                left.append([q[0] for q in common])
                right.append([q[1] for q in common])
            tab.append(pair(w,a,b,metric,name,'common_pass',stats(w,left),stats(w,right)))
    return dict(ids=ids,arms=summary)
def main():
    lock=sealed()
    scoring=read('SCORING.json')
    check(scoring['lock']==sha(R/'GENERATION_LOCK.json'),'score inputs')
    fixed(BASE/'plan.json',scoring['plan_sha'])
    fixed(BASE/'results.json',scoring['results_sha'])
    sc=read(BASE/'results.json')
    mapping=read(BASE/'plan.json')['mapping']
    diag=read('GEOMETRY.json')
    fixed(TMP/'generated.json',diag['rows_sha'])
    data,arch=baselines()
    data.update(read(TMP/'generated.json'))
    fixed(checked(SOURCE,'SLOTS.csv'),arch['checks']['u1_slot_sha'])
    for a in LABELS:
        check(len(data[a])==1000,'missing slots')
        for j,v in enumerate(data[a]):
            check((v['id'],v['slot'],v['seed'])==(j//10,j,SEEDS[j%10]) and v['strict']<=v['success'],'unpaired row')
            if a in ARMS and v['success']:
                h=mapping[f'{a}:{j}']
                v.update(exact_sha=h['exact'],molblock_sha=h['key'],**sc[h['key']])
            derive(v)
            if j//10==24:check(all(v.get(k) is None for k in ENERGY),'ID24 score drift')
    records=[r for a in LABELS for r in data[a]]
    csvout('SLOTS.csv',records)
    cfg=read('SEAL_CONFIG.json')
    archive=arch['panels']
    table=[]
    panels={k:analyze(data,k,ids,table,archive[k]) for k,ids in cfg['panels'].items()}
    for a in UARMS+ARMS+PARMS:
        source=diag if a in ARMS else arch['diagnostics' if a in PARMS else 'u1']
        for k,group in panels.items():
            pb=group['arms'][a]['metrics']['PB_joint']
            check(round(pb['mean'][0]*pb['n'])==source['panels'][k][a]['geometry']['geometry_joint_pass'],'PB reproduction')
    check(len({(r['panel'],r['comparison'],r['reference'],r['scope'],r['metric']) for r in table})==len(table),'unique contrasts')
    csvout('PAIRED_CI.csv',table)
    write('SUMMARY.json',dict(panels=panels,checkpoint=MODEL_SHA,arms=LABELS,slots=len(records),training=0,tuning=0,selection=0,
        protocol=sha(R/'SEAL_CONFIG.json'),scoring=scoring,diagnostics=diag,gate=read('VERIFY.json'),alignment=read('AUDIT.json'),world=read('WORLD_CHECK.json'),u1=arch['u1'],m25=arch['diagnostics'],v7_pb_n=arch['v7_pb_n'],paired_rows=len(table),
        ci='[point, percentile 2.5%, percentile 97.5%]. Units are fractions for rates. Difference = comparison - reference.',
        cluster=cfg['bootstrap'],checks=dict(baseline='recomputed every point and archived interval to 1e-10; diversity point',
             slot_sha=sha(R/'SLOTS.csv'),m25_slot_sha=sha(M25SEAL/'SLOTS.csv'),u1_slot_sha=sha(checked(SOURCE,'SLOTS.csv')),archive_sha=sha(F/'SCORES.csv'),paired_sha=sha(R/'PAIRED_CI.csv'))))
    status('SUMMARY',contrasts=len(table))
if __name__=='__main__':guard(main,'estimate')
