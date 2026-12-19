"""Cluster estimates. Each replicate resamples complete pockets in the same order for all methods."""
from base4 import *
from collections import Counter,defaultdict
import numpy as np,math
from itertools import combinations
from draw4 import jaccard,diversity
from functools import lru_cache

def avg(xs):
    clean=[float(x) for x in xs if x is not None]
    if not clean:return None
    if not np.isfinite(clean).all():raise FloatingPointError('nonfinite mean')
    return float(np.mean(clean))

def dist(xs):
    z=[v for v in xs if v is not None]
    if not z:return dict(n=0,mean=None,reason='no observations')
    return dict(n=len(z),mean=avg(z),sd=float(np.std(z)),quantiles_0_10_25_50_75_90_100=np.percentile(z,[0,10,25,50,75,90,100]).tolist())

def basicbag(b,ref,heavy,known):
    a=sum(int(heavy[v]) for v in b);r=sum(int(heavy[v]) for v in ref)
    return dict(N=len(b),heavy=a,ref_N=len(ref),ref_heavy=r,N_MAE=abs(len(b)-len(ref)),heavy_MAE=abs(a-r),
                jaccard=jaccard(b,ref),novel=int(tuple(b) not in known),exact=int(tuple(b)==tuple(ref)))
def describe_bags(groups,refs,heavy,known):
    # Group keys are pocket IDs; observations are seed bags. Parent duplicates are collapsed before entry.
    all_bags=[];divs=[];unique=[];by={};info=[]
    for h,xs in groups.items():
        if not xs:continue
        all_bags+=list(xs)
        divs.append(diversity(xs));unique.append(len(set(xs))/len(xs))
        values=[]
        for b in xs:
            metrics=[basicbag(b,r,heavy,known) for r in refs[h]]
            row={k:avg(t[k] for t in metrics) for k in metrics[0]}
            info.append(row);values.append(row)
        by[h]={k:avg(t[k] for t in values) for k in values[0]}
        by[h]['diversity']=divs[-1]
        by[h]['corr_sums']=np.mean([moments(d['ref_heavy'],d['heavy']) for d in values],axis=0)
        by[h]['count']=len(xs)
    if not by:return dict(n=0,pockets=0,metrics=None,reason='no such proposals'),{}
    stats={k:avg(t[k] for t in by.values()) for k in list(info[0])+['diversity']}
    m=np.mean([v['corr_sums'] for v in by.values()],axis=0)
    stats['heavy_r']=correl(m)
    return dict(n=len(all_bags),pockets=len(by),distinct=len(set(all_bags)),unique_fraction=len(set(all_bags))/len(all_bags),
        pocket_unique_fraction=avg(unique),diversity_pockets=sum(v is not None for v in divs),metrics=stats,
        N_hist=Counter(map(len,all_bags)),distributions={k:dist(d[k] for d in info) for k in info[0]}),by

def moments(x,y):return [x,y,x*x,y*y,x*y]
def correl(m):
    u,v,u2,v2,uv=m
    a=u2-u*u;b=v2-v*v
    if min(a,b)<1.e-12:return None
    return float(np.clip((uv-u*v)/math.sqrt(a*b),-1.,1.))
@lru_cache(4)
def indices(n):
    # Reuse the same cluster positions for shared, sorted pocket sets.
    return np.random.default_rng(642011).integers(0,n,size=(2000,n),dtype=np.int32)

def summary_ci(point,x,n,method='mean paired difference'):
    use=np.asarray([v for v in x if v is not None],dtype='f8')
    assert np.isfinite(use).all()
    if point is None or not len(use):return dict(n=n,delta=point,ci95=None,valid_replicates=len(use),reason='no pairs or no variance')
    lo,hi=np.percentile(use,[2.5,97.5])
    return dict(n=n,delta=point,ci95=[float(lo),float(hi)],excludes_zero=bool(lo>0 or hi<0),valid_replicates=len(use),method=method)
def paired(x,y):
    hs=sorted(h for h in set(x)&set(y) if x[h] is not None and y[h] is not None)
    if not hs:return summary_ci(None,[],0)
    d=np.array([x[h]-y[h] for h in hs],dtype='f8')
    assert np.isfinite(d).all()
    rep=np.concatenate([d[b].mean(1) for b in np.array_split(indices(len(hs)),20)])
    return summary_ci(float(d.mean()),rep,len(hs))
def paired_corr(a,b):
    hs=sorted(set(a)&set(b))
    if not hs:return summary_ci(None,[],0)
    ms=np.array([[a[h]['corr_sums'],b[h]['corr_sums']] for h in hs])
    def calc(x):
        r,s=map(correl,x)
        return r-s if r is not None and s is not None else None
    vals=[]
    for block in np.array_split(indices(len(hs)),80):
        vals.extend(calc(x) for x in ms[block].mean(1))
    return summary_ci(calc(ms.mean(0)),vals,len(hs),'paired Pearson r difference, common pockets')
def compare_free(a,b):
    ret={k:paired({h:z[k] for h,z in a.items()},{h:z[k] for h,z in b.items()}) for k in
           ('N_MAE','heavy_MAE','jaccard','novel','diversity','exact')}
    ret['heavy_r']=paired_corr(a,b)
    return ret
