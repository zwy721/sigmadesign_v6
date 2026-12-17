"""Per-substitution-position scores, ignoring occupied and chemically locked sites."""
from .chemistry import LABELS
from collections import defaultdict
from sklearn.metrics import average_precision_score,precision_recall_fscore_support,f1_score
import numpy as np

K=len(LABELS)
def metrics(y,p):
    assert len(p)==len(y) and p.shape[1]==K and (y>=0).all()
    if not np.isfinite(p).all():raise FloatingPointError('nonfinite probabilities')
    pred=p.argmax(1)
    pr,rec,f,num=precision_recall_fscore_support(y,pred,labels=np.arange(K),zero_division=0)
    res=dict(sites=len(y),nonH=int((y>0).sum()),pr_auc=float(average_precision_score(y>0,1-p[:,0])),
        nonH_f1=float(f1_score(y>0,1-p[:,0]>=.5,zero_division=0)),macro_f1=float(f.mean()),
        top1=float(np.mean(pred==y)),top3=float((np.argsort(-p,axis=1,kind='stable')[:,:3]==y[:,None]).any(1).mean()),
        nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean()),
        classes={k:dict(precision=float(pr[i]),recall=float(rec[i]),f1=float(f[i]),support=int(num[i])) for i,k in enumerate(LABELS)})
    if not all(np.isfinite(x) for x in res.values() if not isinstance(x,dict)):raise FloatingPointError('nonfinite metric')
    return res

def atom_prior(ds):
    counts=defaultdict(lambda:np.zeros(K))
    def pairs(i):
        s=ds.samples[i]
        return zip(ds.parents[s['g']]['types'],s['target_dec'],strict=True)
    for i in ds.split['train']:
        for key,y in pairs(i):
            if y>=0: counts[key][y]+=1
    base=sum(counts.values())
    normalize=lambda c:(c+.5)/(c.sum()+.5*K)
    probs={key:normalize(c) for key,c in counts.items()}
    fallback=normalize(base)
    return np.stack([probs.get(key,fallback) for i in ds.split['val_unseen_parents'] for key,y in pairs(i) if y>=0])
