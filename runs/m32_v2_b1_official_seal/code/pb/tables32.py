"""Same seeds, per-complex six-way rankings, paired resampling at complex level."""
from score32 import *
from collections import defaultdict
from scipy.stats import binomtest
import csv

def table(name,data):
    p=R/name
    tmp=p.with_suffix('.part')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader();w.writerows(data)
    tmp.replace(p)
def choices(a):
    return {'Random-1':a[0],'Contact':max(a,key=lambda x:x['contact']),'Vinardo':min(a,key=lambda x:x['vinardo']),
            'Vinardo-PB5':max(a,key=lambda x:x['rank']),'Oracle-RMSD':min(a,key=lambda x:x['rmsd']),
            'Oracle-Joint':min(a,key=lambda x:(-x['joint'],x['rmsd']))}
def run_tables():
    predictions,_=sealed()
    compat=read('PB_VINARDO_COMPAT.json')['affected']
    pool=defaultdict(list)
    for x in read(W/'redock.json'):
        k=x['id'];m=x['model']
        pred=predictions[m][key(k,x['seed'])]
        check(x['pred']==pred['sha'] and x['prior']==pred['prior_sha'],'receipt')
        check(x['valid']==all(v for k0,v in x['checks'].items() if k0!='rmsd_≤_2å') and
              x['joint']==(x['valid'] and x['rmsd']<2) and x['hit']==(x['rmsd']<2),'endpoint')
        pool[m,k].append(x)
    check(len(pool)==614,'coverage')
    ranked={}
    details=[]
    labels=dict(B1='B-1_G2',orig='SigmaDock_orig_G1')
    for m,k in pool:
        a=pool[m,k]
        check([x['seed'] for x in a]==list(range(20)) and len({x['prior'] for x in a})==20,'pool')
        c=ranked[m,k]=choices(a)
        for x in a:
            details.append(dict(id=k,vinardo_compat=int(k in compat),band=IDS[k]['band'],k0=IDS[k]['k'],overlap_U1=int(IDS[k]['overlap']),model=labels[m],
                **{j:v for j,v in x.items() if j not in ('id','model','checks')},
                failures='|'.join(t for t,v in x['checks'].items() if not v and t!='rmsd_≤_2å'),
                selected='|'.join(method for method,v in c.items() if x is v)))
    summary=[];pairs=[]
    for panel,strict,exact in [('PB308',False,False),('PB308_strict_no_U1_overlap',True,False),
            ('PB308_unmodified',False,True),('PB308_unmodified_strict_no_U1_overlap',True,True)]:
        for band in ['all','1-3','4-6','7+']:
            ids=[k for k,x in IDS.items() if not (strict and x['overlap']) and not (exact and k in compat) and band in ['all',x['band']]]
            n=len(ids)
            draws=np.random.default_rng(642011).integers(0,n,size=(2000,n))
            for method in c:
                d=dict(panel=panel,band=band,n=n,method=method)
                rows={m:[ranked[m,k][method] for k in ids] for m in labels}
                for m,rs in rows.items():
                    u=dict(d,model=labels[m],median_rmsd_A=float(np.median([x['rmsd'] for x in rs])))
                    for label in ['hit','valid','joint']:
                        count=sum(x[label] for x in rs)
                        u[label+'_n']=count
                        u[label+'_pct']=count*100/n
                    summary.append(u)
                for label in ['hit','valid','joint']:
                    b,o=(np.array([x[label] for x in rs]) for rs in rows.values())
                    diff=b-o
                    win,lose=int(sum(diff>0)),int(sum(diff<0))
                    lo,hi=np.quantile(diff[draws].mean(1)*100,[.025,.975])
                    pairs.append(dict(d,endpoint=label,B1_only=win,orig_only=lose,both=int(sum(b*o)),neither=int(sum((1-b)*(1-o))),
                        delta_pp=100*diff.mean(),lo_pp=lo,hi_pp=hi,p_mcnemar_exact=binomtest(win,win+lose).pvalue if win+lose else 1.))
    table('PB308_B1_SUMMARY.csv',summary)
    table('PB308_B1_PER_COMPLEX.csv',details)
    table('PB308_PAIRED_VS_ORIG.csv',pairs)
    write('PB_SCORE_AUDIT.json',dict(seal=sha(R/'GENERATION_LOCK_PB308.json'),rows=len(details),scores_sha=sha(W/'redock.json'),
        pdbqt_sha=sha(W/'receptors.json'),binaries=PLAN['binaries'],vinardo=run(['vina','--version']).strip(),posebusters=meta.version('posebusters'),
        redock_checks=27,reference='full PDB + reference only for redock evaluation',minimization=False,
        pb5='-E * (sum(bond_lengths,bond_angles,internal_steric_clash,minimum_distance_to_protein,topology_tetrahedral)/5)^4',
        boot=dict(unit='complex',n=2000,seed=642011),tie_break='earliest seed',strict=PLAN['strict_n']))
if __name__=='__main__':run_tables()
