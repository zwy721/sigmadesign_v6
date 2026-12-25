"""Thirty independent pockets, three shared seeds. Never use development for selection."""
from locked import *
import numpy as np

def intervals():
    sets=defaultdict(dict)
    for v in map(json.loads,(R/'TEST_DEV_SLOTS.jsonl').read_text().splitlines()):
        sets[v['arm'],v['task']][v['pocket'],v['seed']]=v
    tasks=['1A','B_NN_D2','B_A3_D2','C_NN_D2','C_A3_D2']
    idx=sorted(sets['U1','1A'])
    check(len(idx)==90 and all(sorted(g)==idx for g in sets.values()),'dev pairing')
    draws=np.random.default_rng(642011).integers(0,30,size=(2000,30))
    table=[]
    for a,b in [('Ctrl','U1'),('Ctrl14k','U1'),('M25','Ctrl'),('M25','Ctrl14k'),('Ctrl14k','Ctrl'),('M25','U1')]:
        for task in tasks:
            left,right=[[sets[k,task][i] for i in idx] for k in [a,b]]
            for metric in (['RMSD','median','hit','soft','E85','Score'] if task=='1A' else
                        ['success','strict','pass3','soft','E85','E90','Score','Min','Dock','heavy','LE','QED','SA','novel','scaffold']):
                def vec(rows):
                    k=dict(median='RMSD',pass3='success').get(metric,metric)
                    v=np.array([r.get(k,np.nan) for r in rows],float).reshape(30,3)
                    if metric=='pass3':return v.max(1,keepdims=True)
                    return v
                x,y=vec(left),vec(right)
                if metric=='median':
                    est=np.median(x)-np.median(y)
                    sam=np.median(x[draws],axis=(1,2))-np.median(y[draws],axis=(1,2))
                else:
                    diff=x-y
                    est=np.nanmean(diff)
                    sam=np.nanmean(diff[draws],axis=(1,2))
                lo,hi=np.nanquantile(sam,[.025,.975])
                table.append(dict(task=task,comparison=a,reference=b,metric=metric,delta=est,lo=lo,hi=hi,
                    n=np.isfinite(x-y).sum(),n_pockets=np.isfinite(x-y).any(1).sum(),valid_draws=np.isfinite(sam).sum()))
    csvout('TEST_DEV_PAIRED_CI.csv',table)
    return {(r['task'],r['comparison'],r['reference'],r['metric']):r for r in table}
