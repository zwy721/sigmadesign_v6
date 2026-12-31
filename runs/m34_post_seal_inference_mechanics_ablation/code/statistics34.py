"""Rebuild public tables from the two slot ledgers. NumPy only."""
import math,csv,io,collections
from pathlib import Path
import numpy as np
N=2000
SEED=642011
def text(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()
def getrows(s):return list(csv.DictReader(io.StringIO(s)))
def num(v):return round(float(v),9) if np.isfinite(v) else None
def exact(x,y):
    return min(1.,2*sum(math.comb(x+y,k) for k in range(min(x,y)+1))/2**(x+y))
def draws(n):
    return np.random.default_rng(SEED).integers(0,n,(N,n))
def array(g,key):
    return np.asarray([float(x[key]) if x.get(key) not in ('',None) else np.nan for x in g])
def avg(v):return num(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else None
def test_counts(meta,rows,tests):
    for k in tests:
        v=array(rows,k)
        yield dict(meta,check=k,n=len(v),passed=int((v==1).sum()),failed=int((v==0).sum()),missing=int(np.isnan(v).sum()),
                   failed_or_missing=int((v!=1).sum()),fail_rate=avg(v==0),missing_rate=avg(np.isnan(v)))
def cdmetrics(g):
    for k in ['success','strict','PB22_e2e','strict_PB22','bad_direction','escaped','PB22',
              'internal_steric_clash_fail','minimum_distance_to_protein_fail','non-aromatic_ring_non-flatness_fail',
              'internal_energy_fail','internal_energy_missing','score','min','dock','SA','SA_norm','heavy','QED','molecule_novel','scaffold_novel']:
        yield k,array(g,k),'kcal/mol' if k in ('score','min','dock') else 'index' if k in ('SA','SA_norm','heavy','QED') else 'pp'
def cd_tables(rows,tests):
    tables=[];ci=[];items=[]
    for scope in ('all','missing23','strict'):
        arms=collections.defaultdict(list)
        for r in rows:
            if scope=='all' or int(r['in_'+scope]):arms[r['arm']].append(r)
        n={'all':100,'missing23':23,'strict':37}[scope]
        sample=draws(n)
        def estimate(x,factor):
            ok=np.isfinite(x).reshape(n,10)
            cnt=ok.sum(1)
            total=np.where(ok,x.reshape(n,10),0.).sum(1)
            with np.errstate(divide='ignore',invalid='ignore'):
                return factor*total.sum()/cnt.sum(),factor*total[sample].sum(1)/cnt[sample].sum(1)
        for a,g in arms.items():
            g.sort(key=lambda r:int(r['slot']))
            assert len(g)==10*n and len({x['slot'] for x in g})==10*n
            assert all(len({x['id'] for x in g[i:i+10]})==1 for i in range(0,len(g),10))
            meta=dict(scope=scope,arm=a)
            ok=[r for r in g if int(r['success'])]
            row=dict(meta,n=len(g),pockets=n,internal_pass=len(ok),strict_pass=sum(int(x['strict']) for x in g),
                     joint_n=sum(int(x['PB22_e2e']) for x in g),strict_joint_n=sum(int(x['strict_PB22']) for x in g),
                     PB22_missing=sum(int(x['missing22']) for x in ok))
            for k,x,u in cdmetrics(g):
                row[k+'_mean']=avg(x)
                row[k+'_n']=int(np.isfinite(x).sum())
            for k in ['edited','tried','common_split','common_native','edit_split','edit_native','rollback_veto','added_conflict','added']:
                v=array(g,k)
                row[k+'_total']=int(np.nansum(v)) if np.isfinite(v).any() else None
            tables.append(row)
            items.extend(test_counts(meta,ok,tests))
        for p in 'BC':
            a=p+'_B1_M33'
            for b in [p+'_B1_A3_D2',p+'_M25_A3_D2','v7-final']:
                assert [(r['id'],r['seed']) for r in arms[a]]==[(r['id'],r['seed']) for r in arms[b]]
                for (k,x,u),(k2,y,_) in zip(cdmetrics(arms[a]),cdmetrics(arms[b]),strict=True):
                    assert k==k2
                    common=np.isfinite(x)&np.isfinite(y)
                    for paired in ([False,True] if not common.all() else [False]):
                        v,w=(np.where(common,x,np.nan),np.where(common,y,np.nan)) if paired else (x,y)
                        scale=100 if u=='pp' else 1
                        va,da=estimate(v,scale)
                        vb,db=estimate(w,scale)
                        d=da-db
                        valid=d[np.isfinite(d)]
                        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else [np.nan,np.nan]
                        ci.append(dict(scope=scope,arm=a,reference=b,metric=k+('_common' if paired else ''),unit=u,
                          after=num(va),before=num(vb),delta=num(va-vb),lo=num(lo),hi=num(hi),pockets=n,
                          n_after=int(np.isfinite(v).sum()),n_before=int(np.isfinite(w).sum()),n_common=int(common.sum()),
                          gain=int((v>w).sum()) if common.all() and u=='pp' else None,loss=int((v<w).sum()) if common.all() and u=='pp' else None,
                          draws=N,valid_draws=len(valid),seed=SEED))
    return dict(SUMMARY_CD100_M34=tables,PAIRED_CI_CD100_M34=ci,PB22_PER_CHECK_CD100_M34=items)

def pb_tables(rows,tests):
    tables=[];ci=[];items=[]
    scopes={'all':307,'strict_no_U1':291,'unmodified_rec':303,'unmodified_rec_strict':287}
    for scope,size in scopes.items():
        for band in ('all','1-3','4-6','7+'):
            groups=collections.defaultdict(list)
            for r in rows:
                if 'strict' in scope and int(r['overlap']):continue
                if 'unmodified' in scope and int(r['modified']):continue
                if band not in ('all',r['band']):continue
                groups[r['mode'],r['method']].append(r)
            old=('archive','B1_G2')
            orig=('archive','Orig_G1')
            n=len(groups[old])
            if band=='all':assert n==size
            sample=draws(n)
            ids=[r['id'] for r in groups[old]]
            assert len(set(ids))==n
            for (mode,m),g in groups.items():
                assert [r['id'] for r in g]==ids
                meta=dict(scope=scope,band=band,mode=mode,method=m)
                row=dict(meta,n=n,median_rmsd_A=num(np.median(array(g,'rmsd_A'))))
                for k in ['joint','valid_27','hit','oracle_hit','oracle_joint','pool_oracle_hit','pool_oracle_joint',
                          'organic_fail','inorganic_fail','organic_distance_fail','inorganic_distance_fail','fallback']:
                    v=array(g,k)
                    assert np.isfinite(v).all()
                    row[k]=int(v.sum())
                    row[k+'_pct']=num(100*v.mean())
                tables.append(row)
                items.extend(test_counts(meta,g,tests))
                if mode=='archive':continue
                refs=[old,orig]
                if mode=='min':refs.append(('raw',m))
                for alt in {'Arm1a':['Arm0','Base_N20_PB5_monotone'],'Arm1b':['Arm1a'],
                    'Arm2':['Arm1b','Arm2_pure','Arm2_PB7'],'Arm2_pure':['Arm1b'],'Base_N40_PB7':['Arm1a'],
                    'Base_N40_PB10':['Arm1b','Base_N40_PB7'],'Arm3':['Base_N40_PB10','Arm2','Arm3_pure','Arm3_PB7'],
                    'Arm3_pure':['Base_N40_PB10','Arm2_pure'],'Arm3_PB7':['Arm2_PB7','Base_N40_PB7']}.get(m,[]):
                    refs.append((mode,alt))
                for ref in refs:
                    for k in (['joint','valid_27','hit','oracle_joint','oracle_hit'] if ref in [old,orig] else ['joint']):
                        x,y=array(g,k),array(groups[ref],k)
                        gain,loss=int((x>y).sum()),int((x<y).sum())
                        lo,hi=np.quantile(100*(x-y)[sample].mean(1),[.025,.975])
                        ci.append(dict(meta,ref_mode=ref[0],reference=ref[1],metric=k,n=n,gain=gain,loss=loss,net=gain-loss,
                           after=int(x.sum()),before=int(y.sum()),delta_pp=num(100*(x-y).mean()),lo_pp=num(lo),hi_pp=num(hi),
                           mcnemar_exact=exact(gain,loss),seed=SEED,draws=N))
    return dict(SUMMARY_PB308_M34=tables,PAIRED_CI_PB308_M34=ci,PB27_PER_CHECK_PB308_M34=items)

def derive(root):
    for name,fn,key,last in [('SLOTS_CD100_M34',cd_tables,'mol_pred_loaded','volume_overlap_with_waters'),
                            ('PER_COMPLEX_PB308_M34',pb_tables,'mol_pred_loaded','volume_overlap_with_waters')]:
        rows=getrows((root/(name+'.csv')).read_text())
        fields=list(rows[0])
        tests=fields[fields.index(key):fields.index(last)+1]
        assert len(tests)==(22 if fn==cd_tables else 27)
        for tag,values in fn(rows,tests).items():yield tag,values
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for tag,values in derive(root):
        assert text(values)==(root/(tag+'.csv')).read_text()
        print(tag,len(values),'verified')
