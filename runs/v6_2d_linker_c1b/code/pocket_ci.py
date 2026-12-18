"""Paired CD-parent bootstrap of pocket gain, with literal trapezoidal PR-AUC."""
from audit import *

def pack(d,unit,parents):
    order=np.argsort(-d['score'],kind='stable')
    scores=d['score'][order]
    last=np.r_[np.flatnonzero(scores[:-1]!=scores[1:]),len(order)-1]
    y=d['y'][order]
    edge_id=np.repeat(unit,d['ne'])[order]
    assert np.isfinite(scores).all()
    def reduce(x):return np.bincount(unit,weights=x,minlength=parents)
    n=reduce(np.ones(len(unit)))
    tree,hit,nd=(reduce(d[k]) for k in ('tree','hit','nd'))
    def score(w):
        # Ties form one point. A parent drawn zero times contributes no recall.
        weight=w[edge_id]
        tp=np.cumsum(weight*y,dtype=np.float64)[last]
        pos=np.cumsum(weight,dtype=np.float64)[last]
        prec=np.divide(tp,pos,out=np.ones_like(tp),where=pos>0)
        ap=np.sum(np.diff(tp,prepend=0.)*(prec+np.r_[1.,prec[:-1]]))*.5/tp[-1]
        return (ap+(tree@w)/(n@w)+(hit@w)/(nd@w))/3
    return score

def paired_gain(res,draws=1000):
    parent=None
    rng=np.random.default_rng(20261218)
    scores={}
    for model in ('C1','C1b'):
        scores[model]={}
        for mode in ('normal','null','shuffled'):
            key='reference_ablation' if model=='C1' else 'ablation'
            obs=res[key]['0.05'][mode]['all']
            with np.load(big/f'{model}_{mode}.npz',allow_pickle=False) as d:
                if parent is None:
                    parent=d['parent']
                    assert len(parent)==5197
                    uniq,unit=np.unique(parent,return_inverse=True)
                    m=len(uniq)
                    assert m==obs['parents']
                    boots=rng.multinomial(m,np.full(m,1./m),size=draws)
                assert np.array_equal(parent,d['parent'])
                f=pack(d,unit,m)
            point=f(np.ones(m))
            assert abs(point-obs['score'])<1.e-10,(model,mode,point,obs['score'])
            scores[model][mode]=np.array([point]+[f(w) for w in boots])
            print(now(),model,mode,point,flush=True)
    def stats(v):
        low,high=np.quantile(v[1:],[.025,.975])
        return dict(point=float(v[0]),low=float(low),high=float(high))
    out=dict(seed=20261218,n_bootstrap=draws,parents=m,unit='CD val parent, all pairs t=0.05, paired percentile interval 95%')
    for mode in ('null','shuffled'):
        a,b=[scores[k]['normal']-scores[k][mode] for k in ('C1','C1b')]
        old=res['archived_C1_ablation']['0.05']
        historical=old['normal']['all']['score']-old[mode]['all']['score']
        out[mode]=dict(C1=stats(a),C1b=stats(b),increase=stats(b-a),C1_archived=historical,
                       vs_archived=float(b[0]-historical))
    return out
