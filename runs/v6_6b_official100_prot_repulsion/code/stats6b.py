"""Point estimates and paired ID-cluster bootstrap for the three predeclared panels."""
from common6b import *
import common6b, importlib.util
import numpy as np
from score6b import load_rows,loadmol,read_table,native,sdf_check
# The registered v6-5 implementations supply every original endpoint, the
# fingerprint distances, weighted medians and complete ID resampling matrix.
sys.modules['common5']=common6b
spec=importlib.util.spec_from_file_location('registered_stats',O/'code/stats5.py')
s=importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
PAIRS=[('Base',D0),('Base',D2),(D0,D2)]
def data():
    end=read('SCORE_DONE.json')
    assert sha(R/'VINA_DETAILS.jsonl.gz')==end['details'] and sha(R/'MOLECULES.jsonl')==end['molecules']
    rows=load_rows()
    sc=lines(R/'VINA_DETAILS.jsonl.gz')
    ch=lines(R/'MOLECULES.jsonl')
    assert len(sc)==len(ch)==100+sum(q['output']['success']*2 for g in rows.values() for q in g)
    def key(x):return (x['method'],x['id'] if x['method']=='native' else x['slot'],x['kind'])
    scores={key(x):x for x in sc}
    mols={key(x):x['values'] for x in ch}
    assert len(scores)==len(sc) and scores.keys()==mols.keys()
    for i in range(1000):
        assert rows[D0][i]['output']['bare_success']==rows[D2][i]['output']['bare_success']
        if (D0,i,'bare') in scores:
            for k in ('score','min','optimized_valid','unchanged_stereo'):
                assert scores[D0,i,'bare'].get(k)==scores[D2,i,'bare'].get(k)
            if rows[D0][i]['output']['deco']['actions']==rows[D2][i]['output']['deco']['actions']:
                for k in s.MODES:
                    assert scores[D0,i,'full'][k]==scores[D2,i,'full'][k]
    return rows,scores,mols
def byid(slot,ids):
    return [[slot[i] for i in range(10*j,10*j+10) if i in slot] for j in ids]
def add(summary,values,slot,a,ids,rows,scores):
    g=[rows[a][i] for j in ids for i in range(10*j,10*j+10)]
    eligible=[x for x in g if x['output']['success']]
    def addfield(k,f,group=eligible):
        vals=slot[k]={x['slot']:v for x in group if (v:=f(x)) is not None}
        vs=values[k]=byid(vals,ids)
        summary['metrics'][k]=s.pack(vs)
    def geo(x,part):return x['geometry'][part]
    for part in ['bare','full']:
        for k in ('min_protein_A','E75','E85','E90','pairs75','pairs85','pairs90'):
            addfield(part+'.'+k,lambda x:geo(x,part)[k])
        for c in ['75','85','90']:
            addfield(part+'.clash'+c,lambda x:int(geo(x,part)['pairs'+c]>0))
    def new(x):
        n=geo(x,'full')['pairs75']-geo(x,'bare')['pairs75']
        assert n>=0 and (a!=D2 or n==0)
        return n
    addfield('new_soft_pairs75',new)
    addfield('new_soft_molecules75',lambda x:int(new(x)>0))
    addfield('total_backend_s',lambda x:x['total_backend_s'],g)
    addfield('refine_s',lambda x:x['output']['w1_s'],g)
    addfield('main_s',lambda x:x['output']['raw_s'],g)
    for field,key in [('errors','cross_MAE_A'),('cosine','direction_cosine')]:
        addfield(key,lambda x:s.mean(x['links'][field]))
    addfield('main_success',lambda x:int(x['output']['raw']['success']),g)
    addfield('protected_loss',lambda x:int(not x['output']['bare_success']),[x for x in g if x['output']['raw']['success']])
    addfield('rescue_success',lambda x:int(x['output']['bare_success']),[x for x in g if not x['output']['raw']['success']])
    if a!= 'Base':
        summary['timing'].update(deco_checks_s=sum(x['deco_s'] for x in g),D2_increment_s=sum(x.get('secondary_seconds',0.) for x in g),
                                actual_new_wall_s=sum(x['elapsed_s']+x.get('secondary_seconds',0.) for x in g))
    summary['soft']={k:sum(map(sum,values[k])) for k in values if 'clash' in k and k.startswith(('bare.','full.')) or k.startswith('new_soft_') or k.endswith('.pairs75')}
    summary['protection']={k:sum(map(sum,values[k])) for k in ['main_success','protected_loss','rescue_success']}
    for mode in ('score','min'):
        def diff(x):
            z=scores[a,x['slot'],'bare'][mode];ref=scores['native',x['id'],'native'][mode]
            return z-ref if z is not None and ref is not None else None
        addfield(mode+'.bare.vs_native',diff)
        addfield(mode+'.bare.HA',lambda x:int(diff(x)<0) if diff(x) is not None else None)
        k=mode+'.bare.top1'
        values[k]=[[min(u)] if u else [] for u in values[mode+'.bare']]
        summary['metrics'][k]=s.pack(values[k])
    # Failure labels are nonexclusive. Include every observed label plus the main status classes.
    for lab in sorted({y for b in ARMS for x in rows[b] for y in x['output']['failure']}):
        if 'failure.'+lab not in values:addfield('failure.'+lab,lambda x:int(lab in x['output']['failure']),g)
    for lab in sorted({x['output']['status'] for b in ARMS for x in rows[b]}):
        addfield('status.'+lab,lambda x:int(lab==x['output']['status']),g)
    summary['coverage']={k:dict(usable=sum(int(bool(y)) for y in vs),n=sum(map(len,vs))) for k,vs in values.items() if k in s.MODES}
    summary['timing']['mean_seconds']=summary['metrics']['total_backend_s']['mean']
    return summary
def boot(panel,ids,w,metrics,slot,div,mols):
    table=[]
    def entry(a,b,scope,key,stat,la,lb,va,vb):
        out=s.delta(va,vb)
        lo,hi=out['ci95'] or (None,None)
        value=lambda v:float(v[0]) if np.isfinite(v[0]) else None
        table.append(dict(panel=panel,contrast=b+' - '+a,scope=scope,metric=key,estimate=stat,
                  n_left=sum(map(len,la)),n_right=sum(map(len,lb)),ids_left=sum(map(bool,la)),ids_right=sum(map(bool,lb)),
                  left=value(va),right=value(vb),delta=out['delta'],low=lo,high=hi,draws=out['valid_draws']))
    def arrays(k):
        # Fixed denominators for rates, independent eligibility sets for conditional quantities.
        own={a:metrics[a][k] for a in ARMS}
        top=k.endswith('.top1')
        stem=k.removesuffix('.top1')
        cache={}
        def vec(g):
            h=tuple(tuple(a) for a in g)
            if h not in cache:
                med=k.split('.')[0] in s.MODES or k.startswith(('full.','bare.')) or k in ('total_backend_s','refine_s')
                cache[h]=s.stats(g,w,med)
            return cache[h]
        for a,b in PAIRS:
            if stem in slot[a] or stem in slot[b]:
                common=slot[a][stem].keys()&slot[b][stem].keys()
                def paired(name):
                    x=byid({i:slot[name][stem][i] for i in common},ids)
                    return [[min(u)] if u else [] for u in x] if top else x
                shared=[paired(a),paired(b)]
            else:shared=[own[a],own[b]]
            for scope,(la,lb) in [('own',(own[a],own[b])),('matched',shared)]:
                x,y=vec(la),vec(lb)
                for stat in x:entry(a,b,scope,k,stat,la,lb,x[stat],y[stat])
                if scope=='matched' and k in s.MODES:
                    diffs=[[r-l for l,r in zip(u,v,strict=True)] for u,v in zip(la,lb,strict=True)]
                    z=s.weighted_median(diffs,w)
                    entry(a,b,scope,k,'median_of_differences',la,lb,np.zeros(len(w)),z)
                if k=='total_backend_s':
                    entry(a,b,scope,'time_ratio_minus_1','mean',la,lb,np.ones(len(w)),y['mean']/x['mean'])
    assert metrics['Base'].keys()==metrics[D0].keys()==metrics[D2].keys()
    for k in metrics['Base']:arrays(k)
    passes={a:set(slot[a]['full.QED']) for a in ARMS}
    memo={}
    for a,b in PAIRS:
        shared=passes[a]&passes[b]
        def props(arm,allowed):
            return [[mols[arm,i,'full'] for i in range(j*10,j*10+10) if i in allowed] for j in ids]
        def get(arm,allowed,prop):
            if allowed==passes[arm]:return div[arm]
            key=arm,tuple(sorted(allowed))
            if key not in memo:memo[key]=s.diversity(prop,w)[1]
            return memo[key]
        for scope in ('own','matched'):
            left=passes[a] if scope=='own' else shared
            right=passes[b] if scope=='own' else shared
            la,lb=props(a,left),props(b,right)
            x,y=get(a,left,la),get(b,right,lb)
            for k in x:entry(a,b,scope,'diversity.'+k,'mean',la,lb,x[k],y[k])
    return table
def savecsv(name,rows):
    with (R/name).open('w',newline='') as f:
        z=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');z.writeheader();z.writerows(rows)
def transitions(ids,rows,scores):
    out={}
    for a,b in PAIRS:
        slots=[i for j in ids for i in range(10*j,10*j+10)]
        info={}
        for k in ['success','strict','physical','connected']:
            info[k]=Counter(''.join(str(rows[u][i]['output'][k]) for u in (a,b)) for i in slots)
        for k in s.MODES:
            hits=[(scores[a,i,'full'][k],scores[b,i,'full'][k]) for i in slots if all((u,i,'full') in scores for u in (a,b))]
            info[k]=Counter('NA' if x is None or y is None else ('improved' if y<x else 'worse' if y>x else 'equal') for x,y in hits)
        info['actions_changed']=sum(rows[a][i]['output']['deco']['actions']!=rows[b][i]['output']['deco']['actions'] for i in slots if all(rows[u][i]['output']['success'] for u in (a,b)))
        out[b+' - '+a]=info
    return out
def cases(rows,scores,panels):
    table,checks=read_table()
    candidates=[]
    for i in range(1000):
        if not all(rows[a][i]['output']['success'] for a in ARMS):continue
        val=[scores[a,i,'full']['score'] for a in ARMS]
        if None in val:continue
        candidates.append((val[1]-val[0],i))
    candidates.sort()
    used=set();chosen=[]
    for scope in ['strict','missing23']+['all']*5:
        if len(used)>=5:break
        if scope!='all' and used.intersection(panels[scope]):continue
        d,q=next((d,q) for d,q in candidates if q//10 not in used and q//10 in panels[scope])
        chosen.append((d,q,scope));used.add(q//10)
    groups=[]
    for m,(d,q,scope) in enumerate(sorted(chosen),1):
        i=q//10;j=rows[D0][q]
        folder=R/'cases'/f"{m:02}_P{i:03}_S{j['seed']}";folder.mkdir(parents=True,exist_ok=True)
        rec=dict(id=i,slot=q,seed=j['seed'],strict=i in panels['strict'],missing=i in panels['missing23'],
               folder=str(folder.relative_to(R)),priority=scope,pocket=j['pocket'],delta_score=d,arms={})
        structures={};files={}
        for a in ARMS:
            t=rows[a][q];sc=scores[a,q,'full']
            structures[a+'_full']=loadmol(t,'full')
            rec['arms'][a]=dict(added=t['output']['added'],score=sc['score'],min=sc['min'],dock=sc['dock'],
                        optimized_valid=sc['optimized_valid'],geometry=t['geometry']['full'])
        structures['native_ligand']=native(i,table[i],checks[i])
        for k,v in structures.items():files[k]=sdf_check(v,folder/(k+'.sdf'),f'{k}_P{i:03}_world')
        rec['max_error_A']=max(q['max_error_A'] for q in files.values())
        write(folder/'metrics.json',dict(**rec,files=files,frame='World angstrom. No alignment to native.',
                 pdb=checks[i]['pdb'],target=checks[i]['target'],receptor=table[i]['pocket'],native=table[i]['ligand'],
                 native_scores={k:scores['native',i,'native'][k] for k in s.MODES},native_sha=checks[i]['ligand_sha']))
        groups.append(rec)
    assert len(used)==len(groups)==5 and all(any(q[k] for q in groups) for k in ('strict','missing'))
    write('CASE_INDEX.json',dict(rule=read('CONFIG.json')['cases'],n=5,files=20,groups=groups,max_error_A=max(x['max_error_A'] for x in groups)))
def aggregate():
    state('2统计','按封存三层分组核对 Base，区分各自通过集与共同槽')
    rows,scores,mols=data()
    cfg=read('CONFIG.json');panels=cfg['panels']
    ref=old(O,'OFFICIAL100_RESULTS.json')['groups']
    result={};ci=[];tables=[]
    for panel,ids in panels.items():
        assert ids==ref[panel]['ids']
        w=s.bootstrap(ids)
        g={};vs={};sl={};div={}
        for a in ARMS:
            v,vals,slots,rep=s.summarize(a,ids,rows,scores,mols,w)
            # v6-5 stores Counter(int) as a JSON object. Serialize its keys
            # identically before requiring exact equality of the whole table.
            hist=v['failure']['attempts_histogram']
            assert all(type(k)==int for k in hist) and sum(hist.values())==len(ids)*10
            v['failure']['attempts_histogram']={str(k):n for k,n in hist.items()}
            if a=='Base':
                prev=ref[panel]['arms'][NAME]
                assert v==prev,[key for key in v if v[key]!=prev[key]]
            g[a]=add(v,vals,slots,a,ids,rows,scores)
            vs[a]=vals;sl[a]=slots;div[a]=rep
            tables.extend(dict(panel=panel,arm=a,metric=k,**r) for k,r in g[a]['metrics'].items())
            g[a]['timing']['ratio_to_Base']=g[a]['timing']['mean_seconds']/g['Base']['timing']['mean_seconds']
        nat=s.native_stats(ids,scores,mols)
        assert nat==ref[panel]['native']
        result[panel]=dict(ids=ids,native=nat,arms=g,transitions=transitions(ids,rows,scores))
        if panel=='all':
            blocks=[]
            for ix,i in enumerate(ids):
                for arm in ARMS:
                    rec=dict(id=i,method=arm,strict_subset=int(i in panels['strict']),missing23=int(i in panels['missing23']))
                    rec.update({k:s.mean(u[ix]) for k,u in vs[arm].items()})
                    rec['within_diversity']=g[arm]['diversity']['per_pocket'][ix]
                    for mode in s.MODES:
                        rec[mode+'_n']=len(vs[arm][mode][ix])
                        rec[mode+'_native']=scores['native',i,'native'][mode]
                    blocks.append(rec)
            savecsv('PER_POCKET.csv',blocks)
        ci+=boot(panel,ids,w,vs,sl,div,mols)
        print(panel,'complete',[(a,g[a]['counts']['success']) for a in ARMS],flush=True)
    savecsv('PAIRED_CI.csv',ci);savecsv('TABLES.csv',tables)
    write('SCORING.json',dict(settings=cfg['scoring'],bootstrap=cfg['bootstrap'],controls=read('SCORE_REGRESSION.json'),audit=read('SCORE_DONE.json'),
           note='Own = each arm eligible set. Matched = same metric eligible under both methods, shared ID+seed. Rate denominators stay fixed. Top1 uses minima within ID, repeated on matched seeds. CIs use predeclared v6-5 ID resampling with all 10 seeds. NA for ID 24.',
           valid_base_panels_match=True,groups=result,ci_sha256=sha(R/'PAIRED_CI.csv')))
    cases(rows,scores,panels)
    state('2统计','配对统计、三层 Base 原表与 20 份案例 SDF 回读已核验')
if __name__=='__main__':stop('2统计',aggregate)
