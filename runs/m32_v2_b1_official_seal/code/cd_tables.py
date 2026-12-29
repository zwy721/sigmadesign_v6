"""Paired pocket bootstrap. A missing check never counts as a pass."""
from check22 import *
import itertools
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator
from functools import lru_cache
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
    if metric=='same_input_bag':
        out=[]
        for g in arr:
            bags=defaultdict(list)
            for x in g:
                if x['success'] and x.get('input_bag'):bags[tuple(sorted(x['input_bag'].split()))].append(x)
            out.append([v for group in bags.values() for v in within(group)])
        return out
    return [[r[metric] for r in g if (metric in UNCOND or r['success']) and r.get(metric) is not None] for g in arr]
def pair(w,a,b,k,panel,scope,l,r):
    x,m,n,p=l
    y,h,q,u=r
    both=m&h
    d=CI(x-y,both)
    return dict(panel=panel,comparison=a,reference=b,metric=k,scope=scope,n_cmp=n,n_ref=q,ids_cmp=p,ids_ref=u,
                value=CI(x,m)[0],ref=CI(y,h)[0],delta=d[0],delta_lo=d[1],delta_hi=d[2],valid_draws=int(both[1:].sum()))
UNCOND={'success','strict','bad_direction','escaped','PB22_e2e','PB_basic_e2e'}
metrics=[*METRICS,'bad_direction','escaped','PB22','PB22_e2e','PB_basic_joint','PB_basic_e2e','internal_steric_clash_fail','missing22','SA_norm','heavy','LE','same_input_bag']
def refs(a):return [a.replace('_B1_',f'_{v}_') for v in ['M25','U1']]+['v7-final']
def readpb(p,arms,tests):
    out={}
    for r in csv.DictReader(p.open()):
        if r['arm'] not in arms:continue
        k=r['arm'],int(r['slot'])
        check(k not in out and int(r['seed'])==SEEDS[k[1]%10] and int(r['id'])==k[1]//10,'PB slot')
        vs={t:{'True':True,'False':False,'1':True,'0':False,'':None}[r[t]] for t in tests}
        out[k]=dict(values=vs,**details(vs),basic=int(r['core8']) if 'core8' in r else None,key=r['key'])
        if 'PB22' in r:check(int(r['PB22'])==out[k]['PB22'],'22/22')
    return out
def load():
    lock=sealed()
    for f,k in [('GENERATION_LOCK_CD100.json','cd_sha'),('GENERATION_LOCK_PB308.json','pb_sha'),('CASE_INDEX.json','cases_sha')]:
        fixed(R/f,lock[k])
    tests=read('PB22_AUDIT.json')['tests']
    fixed(R/'PB22_CD100.csv',read('PB22_AUDIT.json')['sha'])
    fixed(TMP/'generated.json',read('GEOMETRY.json')['rows_sha'])
    fixed(BASE/'plan.json',read('SCORING.json')['plan_sha'])
    fixed(BASE/'results.json',read('SCORING.json')['results_sha'])
    plan=read(BASE/'plan.json')
    check(plan['seal']==sha(R/'GENERATION_LOCK.json')==read('PB22_AUDIT.json')['seal'],'CPU seal')
    results=read(BASE/'results.json')
    old=sorted(set(q for a in ARMS for q in refs(a)))
    data=read(TMP/'generated.json')
    for a in old:data[a]=[]
    BASEFILES.add(PRIOR/'SLOTS.csv')
    for r in csv.DictReader(checked(PRIOR,'SLOTS.csv').open()):
        if r['arm'] not in old:continue
        for q in ['slot','id','seed','success','strict','heavy','PB_joint','bad_direction','escaped',*METRICS[5:-1]]:
            r[q]=float(r[q]) if r.get(q) else None
            if r[q] is not None and r[q].is_integer():r[q]=int(r[q])
        data[r['arm']].append(r)
    records=readpb(checked(FULL,'PB_SLOTS.csv'),old,tests)
    records.update(readpb(R/'PB22_CD100.csv',ARMS,tests))
    check(len(records)==sum(x['success'] for g in data.values() for x in g),'PB coverage')
    for a,g in data.items():
        check(len(g)==1000,'arm denominator')
        for s,x in enumerate(g):
            check((x['id'],x['slot'],x['seed'])==(s//10,s,SEEDS[s%10]),'slot order')
            for q in ['escaped','bad_direction']:x[q]=int(not x['success'] and q in x['failure'].split('|'))
            x.update(PB22_e2e=0,PB_basic_e2e=0)
            if not x['success']:continue
            r=records[a,s]
            if a in ARMS:
                item=plan['mapping'][f'{a}:{s}']
                x.update(results[item['key']],molblock_sha=item['key'],exact_sha=item['exact'])
                basic=int(not any(x[k] for k in ('bad_bonds','bad_angles','pb_clashes','hard_protein','hard_intra'))
                    and all(x[k] for k in ('valence_ok','sanitize_ok','stereo_ok')))
                check(r['key'].endswith(x['world_sha256']),'PB22 binding')
                if s//10==24:check(all(x[k] is None for k in ENERGY),'NA 24')
            else:
                basic=r['basic']
                if x['PB_joint'] is not None:check(x['PB_joint']==basic,'historical core8')
                if x.get('world_sha256'):check(r['key'].endswith(x['world_sha256']),'historical PB22 binding')
            x.update(PB22=r['PB22'],PB22_e2e=r['PB22'],PB_basic_joint=basic,PB_basic_e2e=basic,missing22=int(r['missing_n']>0),
                     internal_steric_clash_fail=int(r['values']['internal_steric_clash'] is False),SA_norm=(10-x['SA'])/9,
                     LE=x['dock']/x['heavy'] if x.get('dock') is not None else None)
    return data,records,tests
def main():
    data,records,tests=load()
    csvout('SLOTS_CD100.csv',[r for a in ARMS for r in data[a]])
    panels={};pairs=[];counts=[]
    for panel,ids in read('CONFIG.json')['panels'].items():
        w=bootstrap(len(ids))
        results=panels[panel]={}
        est={}
        for a,rs in data.items():
            blocks=[rs[10*i:10*i+10] for i in ids]
            rr=sum(blocks,[])
            ok=[r for r in rr if r['success']]
            n=len(ok)
            score=results[a]=dict(slots=len(rr),passed=n,PB22_n=sum(x['PB22'] for x in ok),basic_n=sum(x['PB_basic_joint'] for x in ok),
                missing_slots=sum(x['missing22'] for x in ok),metrics={})
            for t in tests:
                v=[records[a,r['slot']]['values'][t] for r in ok]
                counts.append(dict(panel=panel,arm=a,test=t,n=n,fail=v.count(False),missing=v.count(None),fail_rate=v.count(False)/n,
                                   not_pass_rate=1-v.count(True)/n))
            for k in metrics:
                g=groups(blocks,k)
                x,m,b,p=est[a,k]=stats(w,g)
                vals=sum(g,[])
                score['metrics'][k]=dict(n=b,mean=CI(x,m)[0],median=float(np.median(vals)) if b else None,CI95=CI(x,m)[1:])
        for a in ARMS:
            for b in refs(a):
                for k in metrics:
                    if k=='same_input_bag' and not est[b,k][2]:continue
                    scope='same_bag_groups' if k=='same_input_bag' else 'slots' if k in UNCOND else 'pockets' if k in ('pass3','pass10','strict10','within_macro') else 'conditional'
                    pairs.append(pair(w,a,b,k,panel,scope,est[a,k],est[b,k]))
    csvout('PAIRED_CI_CD100.csv',pairs)
    csvout('PB22_PER_CHECK.csv',counts)
    write('SUMMARY_CD100.json',dict(panels=panels,boot=dict(draws=2000,unit='pocket',seed=642011),per_check=sha(R/'PB22_PER_CHECK.csv'),
          pairs=sha(R/'PAIRED_CI_CD100.csv'),slots=sha(R/'SLOTS_CD100.csv'),basic_reference=sha(PRIOR/'SLOTS.csv'),
          strict_reference=sha(FULL/'PB_SLOTS.csv'),diversity='m25 Morgan r2 Tanimoto, 10 seeds by pocket with at least 2 successes'))
if __name__=='__main__':guard(main,'cd_tables')
