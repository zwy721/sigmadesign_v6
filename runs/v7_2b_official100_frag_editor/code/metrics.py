"""Paired official-ID bootstrap and policy-specific denominators."""
from closed import *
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
def metric_rows(panel,arm,scope,key,est,a,b,g,h,table):
    require(not np.isinf(a).any() and not np.isinf(b).any(),'nonfinite bootstrap')
    x,y,z=ci(a),ci(b),ci(b-a)
    table.append(dict(panel=panel,policy=arm,scope=scope,metric=key,estimate=est,n_base=sum(map(len,g)),n_policy=sum(map(len,h)),
        ids_base=sum(map(bool,g)),ids_policy=sum(map(bool,h)),base=x[0],base_lo=x[1],base_hi=x[2],value=y[0],lo=y[1],hi=y[2],
        delta=z[0],delta_lo=z[1],delta_hi=z[2],valid_draws=z[3]))
def subsets(rows,scores,ids,k):
    ok=lambda r:bool(pick(r,k)['output']['success'])
    selected=[rows[s] for i in ids for s in range(i*10,i*10+10)]
    passed=[r for r in selected if ok(r)]
    failed=[r for r in selected if not r['base']['output']['success']]
    rescue=[r for r in failed if ok(r)]
    fire=[r for r in selected if r['fire'][k]]
    adopt=[r for r in selected if r['use'][k]]
    counts=Counter(r['id'] for r in rescue)
    hist=Counter(counts[i] for i in ids)
    labels=lambda data:Counter(lab for r in data for lab in r['base']['output']['failure'])
    return dict(n=len(selected),pass_count=len(passed),strict=sum(pick(r,k)['output']['strict'] for r in selected),original_failures=len(failed),trigger=len(fire),adopted=len(adopt),
          protected=sum(r['base']['output']['success'] and not r['use'][k] for r in fire),passed_edited=len(adopt)-len(rescue),rescues=len(rescue),
          lost=sum(not ok(r) for r in selected if r['base']['output']['success']),rescued_ids=len(counts),histogram=hist,slots=[r['slot'] for r in rescue],
          before_labels=labels(failed),rescue_labels=labels(rescue),reasons=Counter(r['why'][k] for r in selected),id_counts=dict(counts))
def scope_stats(rows,scores,nat,ids,panel,k,table,w):
    def slots(i):return rows[10*i:10*i+10]
    def group(fn):return [[v for r in slots(i) if (v:=fn(r)) is not None] for i in ids]
    def emit(scope,key,g,h,stat='mean'):
        a,b=(stats(z,w)['mean'] for z in [g,h])
        metric_rows(panel,k,scope,key,stat,a,b,g,h,table)
    def ok(r,a):return pick(r,a)['output']['success']
    def field(name,fn):
        emit('endpoints',name,*[group(lambda r:fn(r,a)) for a in [BASE,k]])
    for key in ('success','strict','connected','physical'):
        field(key,lambda r,a:pick(r,a)['output'][key])
    for key,prefix in [('success','pass'),('strict','strict_pass')]:
        for n in (3,10):
            emit('endpoints',prefix+str(n),*[[[int(any(pick(r,a)['output'][key] for r in slots(i)[:n]))] for i in ids] for a in [BASE,k]])
    field('rescue_fraction',lambda r,a:ok(r,a) if not ok(r,BASE) else None)
    for lab in sorted({l for r in rows for l in r['base']['output']['failure']}):
        field('failure.'+lab,lambda r,a:int(lab in pick(r,a)['output']['failure']))
    for key in ('E75','E85','E90','pairs75','min_protein_A'):
        field(key,lambda r,a:pick(r,a)['geometry']['full'][key] if ok(r,a) else None)
    field('clash75',lambda r,a:int(pick(r,a)['geometry']['full']['pairs75']>0) if ok(r,a) else None)
    for key in ('QED','SA','SA_norm','Lipinski','Lipinski_le1','molecule_novel','scaffold_novel','heavy','MW','LogP'):
        field(key,lambda r,a:scores[a,r['slot']]['properties'][key] if ok(r,a) else None)
    for key in ('optimized_valid','unchanged_stereo'):
        field(key,lambda r,a:scores[a,r['slot']][key] if ok(r,a) else None)
    gs=[group(lambda r:scores[a,r['slot']]['properties'] if ok(r,a) else None) for a in (BASE,k)]
    va,vb=[diversity(g,w)[1] for g in gs]
    for key in va:metric_rows(panel,k,'endpoints','diversity.'+key,'mean',va[key],vb[key],*gs,table)
    for scope in ('own_pass','common_pass','adopted_paired'):
        for mode in MODES:
            def eligible(r,a):
                if not ok(r,a):return None
                s=r['slot']
                if scope!='own_pass' and not all(ok(r,p) and scores[p,s][mode] is not None for p in [BASE,k]):return None
                if scope=='adopted_paired' and not r['use'][k]:return None
                return scores[a,s][mode]
            g,h=[group(lambda r:eligible(r,a)) for a in (BASE,k)]
            ax,bx=stats(g,w,True),stats(h,w,True)
            for stat in ('mean','median','macro_mean'):
                metric_rows(panel,k,scope,mode,stat,ax[stat],bx[stat],g,h,table)
            top=lambda g:[[min(u)] if u else [] for u in g]
            ha=lambda g:[[int(v<nat[i][mode]) for v in u if nat[i][mode] is not None] for i,u in zip(ids,g)]
            emit(scope,mode,top(g),top(h),'top1')
            emit(scope,mode,ha(g),ha(h),'HA')
            if scope!='own_pass':
                require([len(x) for x in g]==[len(x) for x in h],'unpaired')
def evaluate():
    sealed()
    require(sha(R/'SCORING.json')==read('DONE_2.json')['scores'] and sha(R/'SCORED.jsonl.gz')==read('SCORING.json')['score_file'],'score seal')
    rows=load_tasks()
    _,nat=archive()
    scores={(x['policy'],x['slot']):x for x in lines(R/'SCORED.jsonl.gz')}
    require(len(scores)==sum(v['pass'] for v in read('SCORING.json')['counts'].values()),'scored roster')
    return rows,scores,nat
def compute():
    state('3','按 ID 聚类，同步重采样所有种子和两侧账本')
    rows,scores,nat=evaluate();estimators()
    table=[];summary={};byid=[]
    for i in range(100):
        for k in POL:
            d=subsets(rows,scores,[i],k)
            byid.append(dict(id=i,method=k,**{a:b for a,b in d.items() if isinstance(b,int)},rescue_slots=','.join(map(str,d['slots']))))
    csvout('PER_ID.csv',byid)
    for panel,ids in config()['panels'].items():
        w=bootstrap(ids)
        summary[panel]={a:subsets(rows,scores,ids,a) for a in POL}
        for k in POL[1:]:scope_stats(rows,scores,nat,ids,panel,k,table,w)
        state('3',f'{panel} 完成 {len(ids)} 个 ID 的配对统计')
    require(set(summary)=={'all','missing23','strict'} and all(not v['lost'] for a in summary.values() for v in a.values()),'panel or regression')
    for r in table:
        if r['scope']!='endpoints' and r['scope']!='own_pass':
            require(r['n_base']==r['n_policy'] and r['ids_base']==r['ids_policy'],'coverage mismatch')
        if r['policy']==RESCUE and r['scope']=='common_pass' and r['delta'] is not None:
            require(r['delta']==0.,'rescue-only altered success')
    write('PANEL_SUMMARY.json',summary)
    csvout('PAIRED_CI.csv',table)
    write('ESTIMATES.json',table)
    mark('3','三层面板、三本评分账及置信区间已生成',estimates=sha(R/'PAIRED_CI.csv'))
if __name__=='__main__':protect('3',compute)
