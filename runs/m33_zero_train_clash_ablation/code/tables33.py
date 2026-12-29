"""Compute M33 tables from the public slots, independently of any model."""
import csv,io,math
from pathlib import Path
import numpy as np
import pandas as pd

PANELS=('D1','D2')
PAIRS=((1,0),(2,0),(2,1),(3,2),(3,0))
ENERGY=('Score','Min','Dock')
CHEM=('QED','SA_norm')
FAIL=('bad_direction','escaped','hard_overlaps','nonbond_clashes','absolute_intra_clash','short',
      'disconnected','long','n_targets_bad','absolute_protein_clash','pocket_clashes','excess')
CLASH=('internal_steric_clash','minimum_distance_to_protein')
REJECT=('new_intra_hop3_gate','new_intra_hop4_gate','new_protein_gate')
N=2000
SEED=642011

def csv_text(rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()

def group(data,p,a):
    x=data.loc[(data.panel==p)&(data.arm==a)].sort_values(['pocket','seed']).reset_index(drop=True)
    assert len(x)==90 and x.pocket.nunique()==30 and (x.groupby('pocket').size()==3).all()
    return x

def mean(x):
    return round(float(x.mean()),8) if x.count() else None

def summarize(x,tests):
    ok=x.loc[x.success==1]
    n=len(ok)
    base=dict(panel=x.panel[0],arm=int(x.arm[0]),name=x['name'][0])
    out=dict(**base,n=len(x),internal_pass=n,strict_pass=int(x.strict.sum()),mean_added=mean(x.added),
        total_added=int(x.added.sum()),mean_added_success=mean(ok.added),internal_rate=mean(x.success),
        strict_rate=mean(x.strict),cond_PB22=mean(ok.PB22),e2e_PB22=int(x.joint.sum()),e2e_PB22_rate=mean(x.joint),
        strict_PB22=int((x.strict*x.PB22).sum()),pb_evaluable=int(x.pb_evaluable.sum()),
        PB22_all=int(x.PB22.sum()),bare_success=int(x.bare_success.sum()),main_success=int(x.main_success.sum()),
        W=int(x.W.sum()),W_added=int(x.extra_trigger.sum()),W_selected=int(x.selected.str.endswith('UNCOND').sum()),
        protected_native_rescues=int((x.selection=='protect_native_W_rescue').sum()),
        W_rescues=int(((x.main_success==0)&(x.W_success==1)).sum()),raw_reverted=int((x.selection=='protect_raw_success').sum()),
        bare_clash_pairs=int(x.clash_pairs.sum()),bare_E_total_mean=mean(x.E_total))
    for k in ('added_conflict','added_hop3_pairs','added_hop4_pairs','added_protein_pairs',
              'pairs_prot_rvdw78','pairs_hop3_rvdw75','pairs_hop4_rvdw80'):
        out[k]=int(x[k].sum())
    for c in CLASH:
        out[c+'_fail_all']=int((x[c]==0).sum())
        out[c+'_fail_success']=int((ok[c]==0).sum())
        out[c+'_fail_cond_rate']=out[c+'_fail_success']/n if n else None
    for k in FAIL:out[k]=int(x[k].sum())
    for k in REJECT:
        out[k+'_trials']=int(x[k].sum())
        out[k+'_slots']=int((x[k]>0).sum())
    for k in ENERGY+CHEM:
        out[k+'_mean']=mean(ok[k])
        out[k+'_n']=int(ok[k].count())
        out[k+'_all_mean']=mean(x[k])
        out[k+'_all_n']=int(x[k].count())
    counts=[]
    for c in tests:
        q=dict(**base,check=c)
        for sub,suffix in [(x,''),(ok,'_success')]:
            total=len(sub)
            no=int((sub.pb_evaluable==0).sum())
            missing=int(sub[c].isna().sum())
            good=int((sub[c]==1).sum())
            bad=int((sub[c]==0).sum())
            assert total==good+bad+missing and no<=missing
            for k,v in dict(n=total,passed=good,failed=bad,missing=missing,missing_with_mol=missing-no,
                            no_mol=no,failed_or_missing=bad+missing).items():q[k+suffix]=v
        counts.append(q)
    return out,counts

def metrics(df):
    ok=df.success==1
    yield 'internal_pass','pp',df.success
    yield 'strict_pass','pp',df.strict
    yield 'mean_added','atoms/slot',df.added
    yield 'mean_added_success','atoms/success',df.added.where(ok)
    yield 'cond_PB22','pp',df.PB22.where(ok)
    yield 'e2e_PB22','pp',df.joint
    yield 'strict_PB22','pp',df.PB22*df.strict
    yield 'bare_success','pp',df.bare_success
    yield 'main_success','pp',df.main_success
    yield 'added_conflict','pp',df.added_conflict
    yield 'W_trigger','pp',df.W
    yield 'clash_pairs','pairs/slot',df.clash_pairs
    yield 'E_total','A^2/slot',df.E_total
    for k in FAIL:yield k,'pp',df[k]
    for k in CLASH:
        yield k+'_fail_cond','pp',(df[k]==0).astype(float).where(ok)
        yield k+'_fail_common','pp',(1.-df[k]).where(ok)
    for k in ENERGY+CHEM:
        unit='kcal/mol' if k in ENERGY else 'index'
        yield k,unit,df[k].where(ok)
        yield k+'_common',unit,df[k].where(ok)
        yield k+'_all',unit,df[k]

def paired(new,old):
    assert new[['pocket','slot','seed','initial']].equals(old[['pocket','slot','seed','initial']])
    draws=np.random.default_rng(SEED).integers(0,30,size=(N,30))
    def estimates(x,scale):
        # Rows are sorted by pocket, then seed. Each sampled pocket retains all 3 seeds.
        m=np.isfinite(x).reshape(30,3)
        n=m.sum(1)
        s=np.where(m,x.reshape(30,3),0.).sum(1)
        with np.errstate(invalid='ignore',divide='ignore'):
            b=scale*s[draws].sum(1)/n[draws].sum(1)
            return int(n.sum()),scale*s.sum()/n.sum(),b
    for (k,unit,x),(name,u,y) in zip(metrics(new),metrics(old),strict=True):
        assert k==name and unit==u
        a,b=x.to_numpy(float,copy=True),y.to_numpy(float,copy=True)
        common=np.isfinite(a)&np.isfinite(b)
        if k.endswith('_common'):a[~common]=b[~common]=np.nan
        scale=100 if unit=='pp' else 1
        na,va,da=estimates(a,scale)
        nb,vb,db=estimates(b,scale)
        delta=da-db
        valid=delta[np.isfinite(delta)]
        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
        full=unit=='pp' and na==nb==90
        def num(v):return round(float(v),8) if v is not None and np.isfinite(v) else None
        yield dict(panel=new.panel[0],comparison=f'Arm {new.arm[0]} vs Arm {old.arm[0]}',metric=k,unit=unit,
            before=num(vb),after=num(va),delta=num(va-vb),ci95_low=num(lo),ci95_high=num(hi),
            n_before=nb,n_after=na,n_common=int(common.sum()),gain_slots=int((a>b).sum()) if full else None,
            loss_slots=int((a<b).sum()) if full else None,net_slots=int((a-b).sum()) if full else None,
            seed=SEED,draws=N,valid_draws=len(valid),pockets=30)

def derive(slots):
    data=pd.read_csv(io.StringIO(slots),float_precision='round_trip',dtype={'pocket':str,'initial':str})
    assert len(data)==720 and not data.duplicated(['panel','slot','arm']).any()
    assert (data.strict==(data.success.astype(bool)&(data.added>0))).all()
    tests=data.columns[data.columns.get_loc('mol_pred_loaded'):data.columns.get_loc('volume_overlap_with_waters')+1].tolist()
    assert len(tests)==22
    assert (data.PB22==data[tests].eq(1).all(axis=1)).all() and (data.joint==data.PB22*data.success).all()
    summaries,per_check,ci=[],[],[]
    for panel in PANELS:
        sets=[group(data,panel,a) for a in range(4)]
        for df in sets:
            s,checks=summarize(df,tests)
            summaries.append(s)
            per_check.extend(checks)
        for a,b in PAIRS:ci.extend(paired(sets[a],sets[b]))
    assert len(summaries)==8 and len(per_check)==176
    return dict(SUMMARY_M33=summaries,PB22_PER_CHECK_M33=per_check,PAIRED_CI_M33=ci)

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for name,rows in derive((root/'SLOTS_M33.csv').read_text()).items():
        assert (root/(name+'.csv')).read_text()==csv_text(rows),name
        print('Verified',name,len(rows))
