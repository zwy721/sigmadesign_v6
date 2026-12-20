"""Paired official-ID bootstrap and policy-specific denominators."""
from guard71 import *
import numpy as np,ast
from rdkit import Chem,DataStructs
from rdkit.Chem import rdFingerprintGenerator
FP=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=False)
def estimators():
    source=checked(FIVE,'code/stats5.py')
    tree=ast.parse(source.read_text())
    keep='mean median vec ratio weighted_median stats bootstrap diversity'.split()
    tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in keep]
    require([x.name for x in tree.body]==keep,'estimator pins')
    exec(compile(tree,str(source),'exec'),globals())
def finite(x):return float(x) if np.isfinite(x) else None
def ci(z):
    x=z[1:][np.isfinite(z[1:])]
    return [finite(z[0]),*(np.quantile(x,[.025,.975]).tolist() if len(x) else [None,None]),len(x)]

from collections import defaultdict
FOUR=['Base','A3/ArmA_D0','Active/ArmA_D0',PRIMARY]
REG='Active/ArmA_D2'
RAW='Active/DecoV2_D0'
A3NEW='A3/DecoV2_D2'
A3G='A3/ArmA_D2'
ACTIVE0=FOUR[2]
A30=FOUR[1]
ALL=['Base']+[p+'/'+s for p,arms in DESIGN.items() for s in arms]
PAIRS=[('deco',ACTIVE0,PRIMARY),('model',REG,PRIMARY),('combined',A30,PRIMARY),('progression','Base',PRIMARY),
       ('gate_ArmA',ACTIVE0,REG),('gate_DecoV2',RAW,PRIMARY),('raw_model',ACTIVE0,RAW),
       ('A3_deco',A30,A3NEW),('A3_model',A3G,A3NEW),('A3_gate',A30,A3G),
       ('editor_before',A30,ACTIVE0),('editor_after',A3NEW,PRIMARY),('repulsion','Base',A30)]
END='success strict connected physical'.split()
METRICS='added clash75 pairs75 new_clash extra_pairs E75 E85 E90 min_protein_A QED SA SA_norm MW LogP HBD HBA Lipinski Lipinski_le1 molecule_novel scaffold_novel heavy optimized_geometry unchanged_stereo optimized_valid'.split()
ENERGIES=['score','min','dock']
SCOPES=('own_pass','common_pass','both_added','either_added')
def read_data():
    sealed()
    require(sha(R/'SCORING.json')==read('DONE_2.json')['scores'] and sha(R/'SCORES.csv')==read('SCORING.json')['file'],'score digest')
    rows={a:[] for a in ALL}
    with (R/'SCORES.csv').open() as f:
        for r in csv.DictReader(f):
            for k in END+METRICS+ENERGIES+['bare_score','bare_min']:
                r[k]=float(r[k]) if r[k] else None
                require(r[k] is None or math.isfinite(r[k]),'finite input')
            for k in ['id','slot','seed','edited']:r[k]=int(r[k])
            rows[r['arm']].append(r)
    for a,g in rows.items():
        require(len(g)==1000 and all(j==r['slot'] and r['id']==j//10 for j,r in enumerate(g)),'identity')
    nat={r['id']:r for r in lines(checked(O,'VINA_DETAILS.jsonl.gz')) if r['method']=='native'}
    return rows,nat
def output_table(name,rows):
    with (R/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def allow(x,y,scope):
    if scope=='own_pass':return bool(x['success'])
    if not (x['success'] and y['success']):return False
    if scope=='both_added':return bool(x['added'] and y['added'])
    if scope=='either_added':return bool(x['added'] or y['added'])
    return True
def analyze(rows,nat,panel,ids,table):
    w=bootstrap(ids)
    store={};summary={};allslots=[list(range(i*10,i*10+10)) for i in ids]
    def group(fun):return [[v for j in sl if (v:=fun(j)) is not None] for sl in allslots]
    def calc(g,metric):
        key=(metric if metric in ENERGIES else 'means',tuple(map(tuple,g)))
        if key in store:return store[key]
        if metric in ENERGIES:
            est=stats(g,w,True);est.pop('macro_median')
            est.update(top1=stats([[min(u)] if u else [] for u in g],w)['mean'],
              HA=stats([[int(v<nat[i][metric]) for v in u if nat[i][metric] is not None] for i,u in zip(ids,g)],w)['mean'])
        else:est={'mean':stats(g,w)['mean']}
        store[key]=est
        return est
    def pair(comp,a,b,scope,metric,gs,dist=None):
        g,h=gs
        if scope not in ['own_pass','endpoints','own_effects']:
            require(list(map(len,g))==list(map(len,h)),'paired ledger')
        lx,ly=dist or (calc(g,metric),calc(h,metric))
        for stat in lx:
            u,v=lx[stat],ly[stat]
            require(not np.isinf(u).any() and not np.isinf(v).any(),'bootstrap finite')
            x,y,d=ci(u),ci(v),ci(v-u)
            table.append(dict(panel=panel,contrast=comp,reference=a,comparison=b,scope=scope,metric=metric,estimate=stat,
                   n_ref=sum(map(len,g)),n_cmp=sum(map(len,h)),ids_ref=sum(map(bool,g)),ids_cmp=sum(map(bool,h)),
                   ref=x[0],ref_lo=x[1],ref_hi=x[2],value=y[0],lo=y[1],hi=y[2],delta=d[0],delta_lo=d[1],delta_hi=d[2],valid_draws=d[3]))
    endpoints={};dv={};mols={}
    for a in ALL:
        v=rows[a]
        data=endpoints[a]={k:group(lambda j:v[j][k]) for k in END}
        for k,label in [('success','pass'),('strict','strict_pass')]:
            for r in (3,10):data[label+str(r)]=[[int(any(v[j][k] for j in g[:r]))] for g in allslots]
        succ=[v[j] for g in allslots for j in g if v[j]['success']]
        fields={k:group(lambda j:v[j][k] if v[j]['success'] else None) for k in METRICS+ENERGIES}
        mols[a]=group(lambda j:v[j] if v[j]['success'] else None)
        detail,dv[a]=diversity(mols[a],w)
        summary[a]=dict(n=10*len(ids),passed=len(succ),failed=10*len(ids)-len(succ),strict_count=sum(int(x['strict']) for x in succ),
           counts={k:sum(int(x[k]) for x in succ) for k in ['added','new_clash','clash75','extra_pairs']},
           bare_archive=Counter(x['bare_source'] for x in succ),diversity={k:v for k,v in detail.items() if k!='per_pocket'},
           failures=Counter(k for g in allslots for j in g for k in v[j]['failure'].split('|') if k),
           metrics={k:dict(n=sum(map(len,g)),ids=sum(map(bool,g)),**{lab:ci(z)[:3] for lab,z in calc(g,k).items()}) for k,g in {**data,**fields}.items()})
    flow={}
    for comp,a,b in PAIRS:
        x=rows[a];y=rows[b]
        for k in endpoints[a]:pair(comp,a,b,'endpoints',k,[endpoints[a][k],endpoints[b][k]])
        for k in dv[a]:pair(comp,a,b,'own_pass','diversity.'+k,[mols[a],mols[b]],({'mean':dv[a][k]},{'mean':dv[b][k]}))
        flow[comp]={}
        for label in ('success','strict'):
            flow[comp][label]=Counter(str(int(x[j][label]))+str(int(y[j][label])) for g in allslots for j in g)
        for scope in SCOPES:
            for metric in METRICS+ENERGIES:
                def val(j,idx):
                    p,q=(y[j],x[j]) if idx else (x[j],y[j])
                    if not allow(p,q,scope) or (scope!='own_pass' and q[metric] is None):return
                    return p[metric]
                pair(comp,a,b,scope,metric,[group(lambda j:val(j,idx)) for idx in (0,1)])
    # Compare changes on matched cores, and separately report marginal changes with each panel's own pass set.
    for label,arms in [('interaction',(A30,A3NEW,ACTIVE0,PRIMARY)),('interaction_D2',(A3G,A3NEW,REG,PRIMARY))]:
        base1,alt1,base2,alt2=arms
        v=[rows[a] for a in arms]
        for scope in ['common_pass','edited_common','own_effects']:
            for k in ['success','strict']+METRICS+ENERGIES:
                def effect(j,i):
                    if scope!='own_effects' and not all(r[j]['success'] and r[j][k] is not None for r in v):return
                    if scope=='edited_common' and not v[3][j]['edited']:return
                    x,y=v[i][j],v[i+1][j]
                    if x[k] is not None and y[k] is not None:return y[k]-x[k]
                g,h=[group(lambda j:effect(j,i)) for i in (0,2)]
                pair(label,alt1+' minus '+base1,alt2+' minus '+base2,scope,k,[g,h],(calc(g,'means'),calc(h,'means')))
    for a in ALL:
        for k in ('score','min'):
            def collect(j,m):
                r=rows[a][j]
                if r['success'] and r[k] is not None and r['bare_'+k] is not None:return r[m]
            pair('bare_full','bare',a,'archived_bare',k,[group(lambda j:collect(j,m)) for m in ('bare_'+k,k)],None)
    return dict(ids=ids,arms=summary,transitions=flow)
def run():
    rows,nat=read_data();estimators()
    data={};table=[]
    for p,ids in read('CONFIG.json')['panels'].items():
        state('3',f'{p} · {len(ids)} 个口袋，配对聚类重采样')
        data[p]=analyze(rows,nat,p,ids,table)
    require(len({tuple(x[k] for k in ['panel','contrast','reference','comparison','scope','metric','estimate']) for x in table})==len(table),'unique rows')
    output_table('PAIRED_CI.csv',table)
    write('SUMMARY.json',dict(primary=PRIMARY,analysis='ID cluster bootstrap; array = point, low 95%, high 95%',panels=data,paired_rows=len(table),
        protocol=read('CONFIG.json'),scores=read('SCORING.json'),lock=sha(R/'DECISION_LOCK.json'),frozen=read('FROZEN_AFTER.json')['after']))
    write('DONE_3.json',dict(time=now(),ci=sha(R/'PAIRED_CI.csv'),summary=sha(R/'SUMMARY.json')))
if __name__=='__main__':protect('3',run)
