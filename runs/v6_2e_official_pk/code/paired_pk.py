"""Paired contrasts. Resample the parent, keeping every seed and pocket together."""
from panels_pk import *
from itertools import combinations
from functools import lru_cache
NBOOT=20000
SEED=62049
CONTRASTS=[('C1b','C0'),('Hybrid','C0'),('Hybrid','C1b'),('Reuse','v6-1a'),('C0','Reuse'),('C0','v6-2a'),('C0','v6-1a'),('C0','v5')]

@lru_cache(16)
def frequencies(m):
    # Each row is a resample of m distinct clusters with replacement.
    return np.random.default_rng(SEED).multinomial(m,[1/m]*m,size=NBOOT).astype(float)

def contrast(x,y,keys,expo):
    parents=sorted(set(expo[i]['parent'] for i,s in keys))
    ix={k:j for j,k in enumerate(parents)}
    t=[]; names=[]
    def add(name,samples):
        values=np.zeros((len(ix),2))
        wins=losses=both=neither=0
        for i,a,b in samples:
            values[ix[expo[i]['parent']]]+=(a-b,1)
            wins+=a>b+1e-12
            losses+=a<b-1e-12
            both+=bool(a and b)
            neither+=not (a or b)
        n=int(values[:,1].sum())
        if n:
            t.append(values)
            item=dict(n=n,parents=int((values[:,1]>0).sum()),wins=int(wins),losses=int(losses),ties=int(n-wins-losses),
                      delta=float(values[:,0].sum()/n))
            if name not in CHEM:
                item.update(both_pass=int(both),both_fail=int(neither))
            names.append((name,item))
    for key in ('connected','physical','success','topology','success_topology'):
        if y[keys[0]].get(key) is not None:
            add(key,[(i,x[i,s][key],y[i,s][key]) for i,s in keys])
    for mode in MODES:
        if mode not in y[keys[0]]: continue
        for key in ('e2e_success','strict','exact','exact_2d','e2e_topology'):
            if key not in y[keys[0]][mode] and key not in ('exact','exact_2d'):continue
            add(mode+'_'+key,[(i,x[i,s][mode].get(key,0),y[i,s][mode].get(key,0)) for i,s in keys])
    ids=sorted({k[0] for k in keys})
    for metric,fn in [('assembly_pass3',lambda r:r['success']),('pass3',lambda r:r['gated']['e2e_success']),
                      ('strict_pass3',lambda r:r['gated'].get('strict'))]:
        if fn(y[keys[0]]) is None:continue
        add(metric,[(i,*(int(any(fn(layer[k]) for k in keys if k[0]==i)) for layer in (x,y))) for i in ids])
    for key in CHEM:
        add(key,[(i,x[i,s]['gated'][key],y[i,s]['gated'][key]) for i,s in keys
                 if x[i,s]['gated']['valid'] and y[i,s]['gated']['valid']])
    resampled=frequencies(len(ix))@np.concatenate(t,axis=1)
    for j,(_,item) in enumerate(names):
        den=resampled[:,2*j+1]; ok=den>0
        item['CI95']=np.percentile(resampled[ok,2*j]/den[ok],[2.5,97.5]).tolist()
        item['valid_replicates']=int(ok.sum())
    return dict(names)

def selected_edges():
    decisions={}
    for short,long in zip(SHORT[:3],NAMES):
        for h in read(R/('ASSEMBLY_'+long+'.json')):
            i,sd=h['id'],h['seed']
            p=BIG/'official'/('samples_'+long)/'M2_OPEN_BASE'/f'{i}_{sd}.json'
            a=read(p)
            assert a['row']==h['raw']
            decisions[short,i,sd]=(a['decisions']['0']['graph'],json.loads(h['gated'].get('output','{}')))
    return decisions

def attribution(dec,x,y,ks):
    hist=Counter()
    for i,s in ks:
        a,b=dec[x,i,s],dec[y,i,s]
        for phase,f,g in zip(('first','final'),a,b):
            same=set(f)==set(g)
            hist[phase+'_same_edges']+=int(same)
            hist[phase+'_same_edge_slots']+=int(same and f==g)
            hist[phase+'_common_edges']+=len(set(f)&set(g))
            hist[phase+'_changed_direction_on_common']+=sum(f[k]!=g[k] for k in set(f)&set(g))
    return dict(n=len(ks),**hist)

def aggregate(layers,expo,jobs,groups):
    tables={};matrix=[];pergroup=[];dec=selected_edges()
    records=[]
    for i,sd in jobs:
        for x,y in CONTRASTS[:3]:
            d=attribution(dec,x,y,[(i,sd)])
            record=dict(id=i,parent=expo[i]['parent'],seed=sd,panel=expo[i]['panel'],
                        both_strict=expo[i]['both_strict'],first=x,second=y,**d)
            for label,arm in [('x',x),('y',y)]:
                q=layers[arm][i,sd]
                record[label+'_first_graph']=json.dumps(dec[arm,i,sd][0],sort_keys=True,separators=(',',':'))
                record[label+'_final_graph']=json.dumps(dec[arm,i,sd][1],sort_keys=True,separators=(',',':'))
                record[label+'_success']=q['success']
                record[label+'_gated']=q['gated']['e2e_success']
                record[label+'_strict']=q['gated']['strict']
                record[label+'_failure']=','.join(t for t in FAIL if q['failure'][t])
            records.append(record)
    table(R/'ATTRIBUTION.csv',records)
    for name,ids in groups.items():
        ks=[k for k in jobs if k[0] in ids]
        if not ks:continue
        models={}; pairs={}; changes={}
        for key,layer in layers.items():
            if not all(k in layer for k in ks):continue
            m=summarize({k:layer[k] for k in ks},key)
            models[key]=m
            for mode in MODES:
                if mode not in m:continue
                row=dict(group=name,arm=key,mode='known_full' if key=='v5' else mode)
                row.update({'assembly_'+k:v for k,v in m.items() if not isinstance(v,dict)})
                row.update({'fail_'+k:v for k,v in m['failures'].items()})
                row.update({'fail_connected_'+k:v for k,v in m['failures_connected'].items()})
                row.update({'end_'+k:v for k,v in m[mode].items() if not isinstance(v,dict)})
                pergroup.append(row)
        for x,y in CONTRASTS:
            if x not in models or y not in models:continue
            label=x+'-'+y
            q=contrast(layers[x],layers[y],ks,expo)
            pairs[label]=q
            if x in SHORT[:3] and y in SHORT[:3]:
                changes[label]=attribution(dec,x,y,ks)
            for metric,m in q.items():
                matrix.append(dict(group=name,first=x,second=y,metric=metric,**{k:v for k,v in m.items() if k!='CI95'},
                                   low=m['CI95'][0],high=m['CI95'][1]))
        tables[name]=dict(ids=ids,parents=len({expo[i]['parent'] for i in ids}),n=len(ks),models=models,paired=pairs,choices=changes)
    for filename,arr in [('PAIRED_CI.csv',matrix),('METRICS.csv',pergroup)]:
        table(R/filename,arr,list(dict.fromkeys(k for r in arr for k in r)))
    return tables

def ledger(expo,jobs,layers):
    lines=[]
    for (i,sd),init in jobs.items():
        x=expo[i]
        for a,layer in layers.items():
            if (i,sd) not in layer:continue
            h=layer[i,sd]
            row=dict(id=i,parent=x['parent'],N=x['N'],panel=x['panel'],both_strict=x['both_strict'],seed=sd,arm=a,prior=init)
            row.update({k:v for k,v in h.items() if not isinstance(v,dict)})
            row.update({'fail_'+k:v for k,v in h['failure'].items()})
            for key in MODES:
                row.update({key+'_'+k:v for k,v in h.get(key,{}).items() if k not in ('labels','pass3','strict_pass3')})
            lines.append(row)
    table(R/'TRAJECTORIES.csv',lines,list(dict.fromkeys(k for r in lines for k in r)))
    return lines

def times():
    results={}
    for a,name in zip(SHORT,NAMES[:3]):
        rec=read(R/('TIMING_'+name+'.json'))
        batches=rec.pop('batches')
        assert sum(len(b['jobs']) for b in batches)==147+rec['n_w1']
        assert abs(sum(v['dp_s'] for v in batches)-rec['dp_s'])<1e-8
        results[a]=rec
    h=read(PRE/'TIMING_union.json')
    results['v6-2a']=dict(main_s=h['phase_s']['M2_OPEN_BASE'],w1_s=h['phase_s']['M2_OPEN_W1_SPARSE'],n_w1=h['triggered'],
                        total_s=h['wall_s'],dp_s=h['dp_s'],dp_fraction=h['dp_s']/h['wall_s'])
    return results
