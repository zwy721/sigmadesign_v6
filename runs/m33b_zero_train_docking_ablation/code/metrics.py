"""No model or local cache needed. Resample complexes in the locked ID order."""
import io,csv,math
from pathlib import Path
import numpy as np
GROUPS=['all','1-3','4-6','7+']
METHODS=['Arm0','PB7_only','Arm1','Arm2_pure','Arm2','Base_N40','Arm3_pure','Arm3']
LABELS=dict(Orig5='Orig 5 Å N20',Arm0='B1_Dock_Base_N20',PB7_only='B1_Dock_PB7_old_sign_N20',
    Arm1='B1_Dock_PB7_Rank_N20',Arm2_pure='B1_Dock_HetRepel_Intra_N20_no_fallback',
    Arm2='B1_Dock_HetRepel_Intra_N20',Base_N40='B1_Dock_Base_PB7_N40',
    Arm3_pure='B1_Dock_HetRepel_Intra_N40_no_fallback',Arm3='B1_Dock_HetRepel_Intra_N40')
SEED=642011
N=2000
def csv_text(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()

def exact(gain,loss):
    n=gain+loss
    return min(1.,2.*sum(math.comb(n,j) for j in range(min(gain,loss)+1))/2**n)
def average(rows,k):
    vals=[float(r[k]) for r in rows if r[k] not in (None,'')]
    return round(float(np.mean(vals)),8) if vals else None

def aggregate(data):
    summary,ci=[],[]
    def rows(mode,m,group):
        return [r for r in data if r['mode']==mode and r['method']==m and (group=='all' or group==r['bin'])]
    for mode in ['raw','min']:
        for method in (['Orig5'] if mode=='raw' else [])+METHODS:
            for group in GROUPS:
                q=rows(mode,method,group)
                assert len(q)==len({r['id'] for r in q})==(30 if group=='all' else 10)
                row=dict(mode=mode,method=method,label=LABELS[method],bin=group,n=len(q))
                for key in ['joint','valid_27','hit','oracle_joint','oracle_hit','oracle_valid','pool_oracle_joint',
                            'fallback','fail_cofactor','fail_protein','fail_intra','fail_stereo','nonnegative_energy']:
                    row[key]=sum(int(r[key]) for r in q)
                row['joint_pct']=round(100*row['joint']/len(q),6)
                row['selection_gap']=row['oracle_joint']-row['joint']
                row.update(median_rmsd_A=round(float(np.median([float(r['rmsd_A']) for r in q])),7),
                    mean_rmsd_A=average(q,'rmsd_A'),mean_vinardo=average(q,'vinardo'),mean_p5=average(q,'p5'),
                    mean_p7=average(q,'p7'),mean_oracle_rmsd_A=average(q,'oracle_rmsd_A'))
                summary.append(row)
            if method=='Orig5':continue
            compare=[('raw','Arm0'),('raw','Orig5')]
            if mode=='min':compare.extend([('raw',method),('min','Arm0')])
            extras=dict(Arm1=['PB7_only'],Arm2=['Arm1','Arm2_pure'],Arm2_pure=['Arm1'],
                Base_N40=['Arm1'],Arm3=['Arm2','Base_N40','Arm3_pure'],Arm3_pure=['Arm2_pure','Base_N40'])
            compare.extend((mode,b) for b in extras.get(method,[]))
            for bmode,b in dict.fromkeys(compare):
                if (mode,method)==(bmode,b):continue
                newer=rows(mode,method,'all')
                older=rows(bmode,b,'all')
                assert [a['id'] for a in newer]==[a['id'] for a in older]
                draws=np.random.default_rng(SEED).integers(0,30,size=(N,30))
                for metric in ('joint','valid_27','hit','oracle_joint'):
                    new,old=[np.array([int(r[metric]) for r in batch]) for batch in [newer,older]]
                    d=new-old
                    gain=int((d==1).sum())
                    loss=int((d==-1).sum())
                    lo,hi=np.quantile(d[draws].mean(1)*100.,[.025,.975])
                    ci.append(dict(mode=mode,method=method,reference_mode=bmode,reference=b,metric=metric,n=30,
                        before=int(old.sum()),after=int(new.sum()),both_pass=int((old*new).sum()),
                        gain=gain,loss=loss,both_fail=int(((1-old)*(1-new)).sum()),net=gain-loss,
                        delta_pp=round(float(100*d.mean()),7),ci95_low_pp=round(float(lo),7),ci95_high_pp=round(float(hi),7),
                        mcnemar_exact_two_sided=exact(gain,loss),repeats=N,seed=SEED))
    return summary,ci

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    with (root/'PER_COMPLEX_M33B.csv').open() as f:data=list(csv.DictReader(f))
    for name,rows in zip(['SUMMARY','PAIRED_CI'],aggregate(data)):
        assert csv_text(rows)==(root/(name+'_M33B.csv')).read_text()
        print(name,len(rows),'verified')
