"""Paired pocket resampling with arm-specific and complete-pair denominators."""
from base7 import *
import numpy as np
import io
FAIL=['bad_direction','n_targets_bad','short','hard_overlaps','disconnected','long','nonbond_clashes','pocket_clashes','escaped','excess']
DRAW=np.random.default_rng(642011).integers(0,30,(2000,30))
WEIGHT=np.stack([np.bincount(v,minlength=30) for v in DRAW])

def interval(v):
    data=v[np.isfinite(v)]
    if not len(data):return None,None
    return np.quantile(data,[.025,.975]).tolist()

def estimate(pair,mask=None):
    num,den=pair
    if mask is not None:num,den=np.where(mask,num,0.),np.where(mask,den,0.)
    x,y=num.sum(axis=1),den.sum(axis=1)
    v=x.sum()/y.sum() if y.sum() else None
    w=WEIGHT@y
    draws=np.divide(WEIGHT@x,w,out=np.full(2000,np.nan),where=w>0)
    return v,draws,int(y.sum()),int((y>0).sum())

def variables(rows,db,failures):
    result={}
    def add(k,values,kind='mean'):
        if kind=='links':
            x=np.array([sum(v) for v in values],float)
            y=np.array([len(v) for v in values],float)
        else:
            a=np.array(values,float)
            x=np.nan_to_num(a,nan=0.)
            y=np.isfinite(a).astype(float)
        require(not np.isinf(x).any(),k)
        result[k]=x.reshape(30,-1),y.reshape(30,-1)
    out=[r['output'] for r in rows]
    for key in ['success','strict','connected','physical','trigger','adopt','bare_success','valid_final']:
        add(key,[q[key] for q in out])
    add('Pass@3',np.array([q['success'] for q in out]).reshape(30,3).max(1))
    for key in failures:
        add('fail_'+key,[int(not q['success'] and key in q['failure']) for q in out])
    add('failed_slots',[1-q['success'] for q in out])
    for key in ['standalone_s','elapsed_s','deco_s']:add(key,[v[key] for v in rows])
    for key in ['raw_s','w1_s']:add(key,[v[key] for v in out])
    for src,name in [('errors','length_MAE_A'),('cosine','direction_cos')]:
        groups=[r['links'].get(src,[]) for r in rows]
        add(name,groups,'links')
        add(name+'_slot',[float(np.mean(v)) if v else None for v in groups])
        add(name+'_passing',[v if y['success'] else [] for v,y in zip(groups,out)],'links')
    for kind in ['bare','full']:
        passed=[bool(q['success'] if kind=='full' else q['valid_bare'] and q['bare_success']) for q in out]
        sc=[db[r['arm'],r['slot'],kind] for r in rows]
        g=[r['geometry'].get(kind) for r in rows]
        for subset,allowed in [('',passed),('_available',[True]*90)]:
            def feat(name,values):
                add(kind+'_'+name+subset,[v if ok else None for v,ok in zip(values,allowed,strict=True)])
            feat('clash75',[int(v['pairs75']>0) if v else None for v in g])
            for name in ['Score','Min','optimized_valid','unchanged_stereo']:
                feat(name,[v.get(name) for v in sc])
            feat('optimized_geometry',[v.get('optimized_check',{}).get('pass_geometry') for v in sc])
            feat('optimized_clash75',[int(v['optimized_check']['pairs75']>0) if v['status']=='OK' else None for v in sc])
    return result

def statistics(rows,records):
    by={a:sorted([r for r in rows if r['arm']==a],key=lambda r:r['slot']) for a in ARMS}
    require(len(rows)==270 and all(len(group)==90 for group in by.values()),'arms')
    ids=['pocket','seed','slot','input_sha','prior_sha','bag','streams']
    ref=by[ARMS[0]]
    require(len({v['pocket'] for v in ref})==30 and len({v['slot'] for v in ref})==90,'unique panel')
    for i,r in enumerate(ref):
        require(r['pocket']==ref[i//3*3]['pocket'] and r['seed']==PANEL[i%3],'cluster')
        require(all(all(r[k]==by[a][i][k] for k in ids) for a in ARMS),'paired protocol')
    db={(v['arm'],v['slot'],v['kind']):v for v in records}
    require(len(db)==len(records)==540 and all(db[r['arm'],r['slot'],kind]['pocket']==r['pocket'] for r in rows for kind in ['bare','full']),'score links')
    failures=FAIL+sorted({tag for r in rows for tag in r['output']['failure']}-set(FAIL))
    values={a:variables(by[a],db,failures) for a in ARMS}
    raw={a:{} for a in ARMS}
    ci=[]
    for a in ARMS:
        for k,m in values[a].items():
            v,bs,n,p=estimate(m)
            lo,hi=interval(bs)
            raw[a][k]=dict(value=v,low=lo,high=hi,n=n,pockets=p)
    for ref,a in itertools.combinations(ARMS,2):
        for k,m in values[a].items():
            base=values[ref][k]
            v,bs,n,p=estimate(m)
            u,bt,bn,bp=estimate(base)
            delta=v-u if None not in [v,u] else None
            lo,hi=interval(bs-bt)
            mask=(base[1]>0)&(m[1]>0)
            left,bl,_,_=estimate(base,mask)
            right,br,_,_=estimate(m,mask)
            ml,mh=interval(br-bl)
            row=dict(arm=a,reference=ref,metric=k,n=n,pockets=p,estimate=v,reference_n=bn,reference_estimate=u,
                difference=delta,diff_low=lo,diff_high=hi,bootstrap_valid=int(np.isfinite(bs-bt).sum()),
                matched_units=int(mask.sum()),matched_pockets=int(mask.any(1).sum()),matched_difference=right-left if mask.any() else None,
                matched_low=ml,matched_high=mh,matched_bootstrap_valid=int(np.isfinite(br-bl).sum()),
                fixed=None,introduced=None,net_reduction=None)
            if k.startswith('fail_') or k=='failed_slots':
                row.update(fixed=int((base[0]>m[0]).sum()),introduced=int((base[0]<m[0]).sum()),
                           net_reduction=int(base[0].sum()-m[0].sum()))
            ci.append(row)
    return dict(metrics=raw,failures=failures,bootstrap=dict(n=2000,seed=642011,pockets=30,seeds=PANEL,ci='percentile 2.5/97.5',difference='arm - reference'),
                timing={a:dict(median_s=float(np.median([r['standalone_s'] for r in group])),
                    p95_s=float(np.quantile([r['standalone_s'] for r in group],.95))) for a,group in by.items()}),ci

def compute():
    with gzip.open(R/'SCORE_DETAILS.jsonl.gz','rt') as f:records=list(map(json.loads,f))
    doc,ci=statistics(lines(R/'TASKS.jsonl'),records)
    stream=io.StringIO()
    w=csv.DictWriter(stream,fieldnames=ci[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(ci)
    write('PAIRED_CI.csv',stream.getvalue())
    write('METRICS.json',doc)
    return doc,ci
