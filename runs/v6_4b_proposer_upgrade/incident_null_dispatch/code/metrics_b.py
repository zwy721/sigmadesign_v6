"""Teacher forcing and paired pocket units. No cross-record token count weighting in selection."""
# Frozen v6-4a measure extended to return per-record sufficient statistics.
from model4 import finite,IGNORE,nll
from collections import defaultdict
import numpy as np, torch, math

def by_pocket(ds,a,which):
    if ds.geo:return {str(ds.ids[k]):float(a[k]) for k in np.flatnonzero(which)}
    grouped=defaultdict(lambda:defaultdict(list))
    for j in np.flatnonzero(which):
        grouped[ds.pockets[j]][ds.parents[j]].append(a[j])
    return {h:float(np.mean([np.mean(v,dtype='f8') for v in g.values()])) for h,g in sorted(grouped.items())}

def splits(ds):
    all_=np.ones(ds.n,bool)
    if ds.geo:return {'geom_unseen':all_}
    return {'all':all_,'parent_unseen':ds.parent_unseen,'double_unseen':ds.double}

@torch.no_grad()
def measure(model,ds,store,dev,micro,mode='Real'):
    model.eval()
    assert mode in ['Real','Donor','Null'] and (not ds.geo or mode=='Null')
    ids=([None]*ds.n if mode=='Null' else [store.donors[h] for h in ds.pockets] if mode=='Donor' else ds.pockets)
    idx=sorted(range(ds.n),key=lambda i:len(store.one(ids[i])) if ids[i] else 0)
    stats=np.zeros((ds.n,9),dtype=np.float64)
    step=128 if mode=='Null' else micro
    weights=model.projections()
    for off in range(0,len(idx),step):
        sub=np.asarray(idx[off:off+step])
        v,y,_=ds.get(sub,dev)
        mem,keep,aux=model.memory(*store.pack([ids[i] for i in sub],dev))
        raw,allowed=model.decode(v,mem,keep,weights)
        t,s=nll(raw,allowed,y)
        finite(raw,t,s,aux,mem)
        pred=raw.masked_fill(~allowed,-torch.inf).topk(10,-1).indices
        match=pred==y[:,:,None]
        vals=[s,t.sum(1),(y!=IGNORE).sum(1)]
        for k in (1,5,10):
            hits=match[:,:,:k].any(2)
            vals.extend([hits.sum(1),hits[:,0]])
        stats[sub]=torch.stack(vals,dim=1).cpu().numpy()
    summary={};pocket={}
    for name,which in splits(ds).items():
        a=stats[which];sums=a.sum(0)
        pairs=by_pocket(ds,stats[:,0],which)
        mean=float(np.mean(list(pairs.values())))
        m=sums[1]/sums[2]
        summary[name]=dict(records=int(which.sum()),units=len(pairs),tokens=int(sums[2]),macro=mean,micro=m,
            macro_ppl=math.exp(mean),micro_ppl=math.exp(m),
            **{f'top{k}':sums[3+2*i]/sums[2] for i,k in enumerate((1,5,10))},
            **{f'first{k}':sums[4+2*i]/len(a) for i,k in enumerate((1,5,10))})
        pocket[name]=pairs
    return summary,pocket,stats

from stats4 import indices
from functools import lru_cache

@lru_cache(2)
def draw_counts(n):
    """Same ordered cluster draws as v6-4a. Recompute denominators in every replicate."""
    return np.stack([np.bincount(a,minlength=n) for a in indices(n)]).astype(np.float64)

def interval(x):
    assert x.shape==(2001,) and np.isfinite(x).all()
    return dict(value=float(x[0]),ci95=np.percentile(x[1:],[2.5,97.5]).tolist())

def collect_values(table):
    return {name:interval(x) for name,x in table.items()}

def contrast(x,y):
    return {key:interval(x[key]-y[key]) for key in x if key in y}

def reduce_rows(sufficient):
    n=len(sufficient)
    return np.vstack([sufficient.sum(0),draw_counts(n)@sufficient])

def nll_stats(ds,mask,macro,stats):
    hs=sorted(macro)
    m={h:j for j,h in enumerate(hs)}
    vals=np.zeros((len(hs),10))
    vals[:,0]=[macro[h] for h in hs]
    for k in np.flatnonzero(mask):
        j=m[ds.pockets[k]]
        vals[j,1:9]+=stats[k,1:9]
        vals[j,9]+=1.
    s=reduce_rows(vals).T
    assert (s[2]>0).all() and (s[9]>0).all()
    return dict(macro=s[0]/len(hs),micro=s[1]/s[2],
        **{f'top{k}':s[3+2*i]/s[2] for i,k in enumerate([1,5,10])},
        **{f'first{k}':s[4+2*i]/s[9] for i,k in enumerate([1,5,10])})

def free_stats(units,res,seeds):
    hs=sorted(units)
    columns=['heavy_MAE','N_MAE','jaccard','novel','diversity','N','heavy']
    rows=[]
    for h in hs:
        z=units[h]
        trials=[res[h,s] for s in seeds]
        f=[np.mean([seq[k]['status']=='feasible' for seq in trials]) for k in (0,-1)]
        rows.append([z[k] for k in columns]+f+list(z['corr_sums']))
    assert np.isfinite(rows).all()
    values=reduce_rows(np.asarray(rows)).T/len(hs)
    result=dict(zip(columns+['first_rate','accepted_rate'],values[:-5],strict=True))
    u,v,x2,y2,xy=values[-5:]
    denom=(x2-u*u)*(y2-v*v)
    assert (denom>0).all()
    result['heavy_r']=np.clip((xy-u*v)/np.sqrt(denom),-1.,1.)
    return result
