"""Rebuild all three aggregate ledgers from the public slots alone."""
from pathlib import Path
import csv,io
import numpy as np
import pandas as pd

PAIRS=[(1,0),(2,1),(3,2),(3,1),(3,0),(4,3),(4,0),(4,2)]
SEED=642011
N=2000
FOCUS=('internal_steric_clash','minimum_distance_to_protein','non-aromatic_ring_non-flatness','internal_energy')
ENERGY=['Score','Min','Dock']
CHEM=['QED','SA','SA_norm','heavy','novel','scaffold_novel']
FAIL=['bad_direction','escaped','short','long','hard_overlaps','nonbond_clashes','absolute_intra_clash','absolute_protein_clash','disconnected','pocket_clashes','n_targets_bad','excess']
COUNTS=['proposal_success','editor_trigger','editor_attempt','editor_accepted','editor_rescued','rollback_clash_veto',
        'bare_success','escaped','bad_direction','added_conflict','common_native_W','common_split_W','common_W_rescued',
        'edit_native_W','edit_split_W','edit_ineligible','same_bag_C0','same_bag_C1','same_bag_C3']

def text_csv(rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue()
def value(v):return round(float(v),9) if v is not None and np.isfinite(v) else None
def mean(v):return value(v.mean())
def summarize(q,tests):
    success=q.loc[q.success==1]
    size=len(success)
    base=dict(arm=q.arm[0],name=q['name'][0])
    out=dict(**base,n=len(q),proposal_rate=mean(q.proposal_success),mean_k=mean(q.k),mean_attempts=mean(q.attempts),
        k_2_3=int(q.k.between(2,3).sum()),k_4_6=int(q.k.between(4,6).sum()),k_7_10=int(q.k.between(7,10).sum()),
        internal_pass=size,internal_rate=mean(q.success),strict_pass=int(q.strict.sum()),strict_rate=mean(q.strict),
        mean_added=mean(q.added),mean_added_success=mean(success.added),strict_PB22=int(q.strict_joint.sum()),
        strict_PB22_rate=mean(q.strict_joint),pb_evaluable=int(q.pb_evaluable.sum()),PB22_all=int(q.PB22.sum()),
        e2e_PB22=int(q.joint.sum()),e2e_PB22_rate=mean(q.joint),cond_PB22=mean(success.PB22),
        total_bare_clash_pairs=int(q.clash_pairs.sum()),mean_bare_clash_pairs=mean(q.clash_pairs))
    for name in dict.fromkeys(COUNTS+FAIL):out[name]=int(q[name].sum())
    for name in ENERGY+CHEM:
        out[name+'_mean']=mean(success[name])
        out[name+'_n']=int(success[name].count())
        out[name+'_all_mean']=mean(q[name])
        out[name+'_all_n']=int(q[name].count())
    for k in ['inchi14','scaffold_sha']:
        out[k+'_distinct_success']=int(success[k].nunique())
    per=[]
    for t in tests:
        doc=dict(**base,check=t)
        for sample,suf in [(q,''),(success,'_success')]:
            no_mol=int((sample.pb_evaluable==0).sum())
            missing=int(sample[t].isna().sum())
            failed=int((sample[t]==0).sum())
            passed=int((sample[t]==1).sum())
            assert passed+failed+missing==len(sample) and no_mol<=missing
            for k,v in dict(n=len(sample),passed=passed,failed=failed,missing=missing,
                            missing_with_mol=missing-no_mol,no_mol=no_mol,failed_or_missing=failed+missing).items():
                doc[k+suf]=v
        doc['fail_cond_rate']=value(doc['failed_success']/size) if size else None
        doc['missing_cond_rate']=value(doc['missing_success']/size) if size else None
        if t in FOCUS:
            for key in ['failed','missing_with_mol','failed_success','missing_success','fail_cond_rate','missing_cond_rate']:
                out[t+'_'+key]=doc[key]
        per.append(doc)
    return out,per

def variables(df):
    ok=df.success.eq(1)
    yield 'internal_pass','pp',df.success
    yield 'strict_pass','pp',df.strict
    yield 'mean_k','fragments',df.k
    yield 'mean_added','atoms/slot',df.added
    yield 'cond_PB22','pp',df.PB22.where(ok)
    yield 'e2e_PB22','pp',df.joint
    yield 'strict_PB22','pp',df.strict_joint
    yield 'clash_pairs','pairs/slot',df.clash_pairs
    for k in dict.fromkeys(COUNTS+FAIL):yield k,'pp',df[k]
    for t in FOCUS:
        yield t+'_fail_cond','pp',df[t].eq(0).astype(float).where(ok)
        yield t+'_missing_cond','pp',df[t].isna().astype(float).where(ok)
        yield t+'_fail_common','pp',df[t].eq(0).astype(float).where(ok)
    for k in ENERGY+CHEM:
        unit='kcal/mol' if k in ENERGY else 'pp' if k in ('novel','scaffold_novel') else 'atoms' if k=='heavy' else 'index'
        yield k,unit,df[k].where(ok)
        yield k+'_common',unit,df[k].where(ok)
        yield k+'_all',unit,df[k]

def paired(new,old):
    assert new[['pocket','seed','slot']].equals(old[['pocket','seed','slot']])
    draws=np.random.default_rng(SEED).integers(0,30,size=(N,30))
    def estimate(x,scale):
        # A full block consists of all seeds of one sorted pocket.
        m=np.isfinite(x).reshape(30,3)
        valid=m.sum(1)
        total=np.where(m,x.reshape(30,3),0.).sum(1)
        with np.errstate(invalid='ignore',divide='ignore'):
            return int(valid.sum()),scale*total.sum()/valid.sum(),scale*total[draws].sum(1)/valid[draws].sum(1)
    for (k,unit,x),(key,u,y) in zip(variables(new),variables(old),strict=True):
        assert key==k and unit==u
        a,b=[v.to_numpy(float,copy=True) for v in (x,y)]
        common=np.isfinite(a)&np.isfinite(b)
        if k.endswith('_common'):a[~common]=b[~common]=np.nan
        scale=100. if unit=='pp' else 1.
        na,va,da=estimate(a,scale)
        nb,vb,db=estimate(b,scale)
        diff=da-db
        good=diff[np.isfinite(diff)]
        lo,hi=np.quantile(good,[.025,.975]) if len(good) else (None,None)
        full=na==nb==90 and unit=='pp'
        yield dict(comparison=f'{new.arm[0]} vs {old.arm[0]}',metric=k,unit=unit,before=value(vb),after=value(va),
            delta=value(va-vb),ci95_low=value(lo),ci95_high=value(hi),n_before=nb,n_after=na,n_common=int(common.sum()),
            gain_slots=int((a>b).sum()) if full else None,loss_slots=int((a<b).sum()) if full else None,
            net_slots=int((a-b).sum()) if full else None,seed=SEED,draws=N,valid_draws=len(good),pockets=30)
def derive(text):
    data=pd.read_csv(io.StringIO(text),float_precision='round_trip',dtype={'pocket':str,'inchi14':str,'scaffold_sha':str})
    assert len(data)==450 and not data.duplicated(['arm','slot']).any()
    tests=data.columns[data.columns.get_loc('mol_pred_loaded'):data.columns.get_loc('volume_overlap_with_waters')+1].tolist()
    assert len(tests)==22
    assert (data.PB22==data[tests].eq(1).all(axis=1)).all() and (data.joint==data.success*data.PB22).all()
    assert (data.strict==(data.success.eq(1)&data.added.gt(0))).all() and (data.strict_joint==data.strict*data.PB22).all()
    frames=[]
    summary=[];checks=[];ci=[]
    for a in range(5):
        q=data[data.arm==f'C{a}'].sort_values(['pocket','seed']).reset_index(drop=True)
        assert len(q)==90 and q.pocket.nunique()==30 and (q.groupby('pocket').size()==3).all()
        assert (q.seed.to_numpy().reshape(30,3)==np.array([14317,28109,46703])).all()
        s,tests_arm=summarize(q,tests)
        summary.append(s)
        checks.extend(tests_arm)
        frames.append(q)
    for a,b in PAIRS:ci.extend(paired(frames[a],frames[b]))
    return dict(SUMMARY_M33C=summary,PB22_PER_CHECK_M33C=checks,PAIRED_CI_M33C=ci)
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    for name,rows in derive((root/'SLOTS_M33C.csv').read_text()).items():
        assert (root/(name+'.csv')).read_text()==text_csv(rows),name
        print(name,len(rows),'verified')
