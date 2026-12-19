"""Cluster bootstrap. One draw = 30 pockets with replacement. All seeds and arms move together."""
from common6 import *
import numpy as np
from functools import lru_cache
import warnings
MODELS=ARMS+DECO
STAGES=['Score','Min','Dock']
K=2000
rng=np.random.default_rng(642011)
draws=rng.integers(0,30,(K,30))
counts=np.stack([np.bincount(x,minlength=30) for x in draws])
assert np.all(counts.sum(1)==30)
def finite(v):return None if not np.isfinite(v) else float(v)
def bounds(delta):
    a=delta[np.isfinite(delta)]
    if not len(a):return [None,None,0]
    return [*np.quantile(a,[.025,.975]).tolist(),len(a)]
def estimate(x,mode='mean'):
    x=np.asarray(x,dtype=float).reshape(30,-1)
    if mode=='top1':
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            x=np.nanmin(x,axis=1,keepdims=True)
    ok=np.isfinite(x)
    n=int(ok.sum())
    if not n:return None,np.full(K,np.nan),0,0
    if mode=='median':
        value=float(np.nanmedian(x))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            boot=np.nanmedian(x[draws].reshape(K,-1),axis=1)
    else:
        num=np.nansum(x,axis=1);den=ok.sum(1)
        value=float(num.sum()/den.sum())
        weights=counts@den
        boot=np.divide(counts@num,weights,out=np.full(K,np.nan),where=weights>0)
    return value,boot,n,int(ok.any(axis=1).sum())
def matrix(jobs,db,native):
    cols={};modes={}
    def add(name,vals,mode='mean'):
        cols[name]=np.array(vals,dtype=float).reshape(30,-1)
        modes[name]=mode
        assert not np.isinf(cols[name]).any(),name
    def sel(j):return j['output']
    def success(j,kind):
        return sel(j)['success'] if kind=='full' else sel(j)['bare_success'] and sel(j)['valid_bare']
    def scores(j,kind):return db.get((j['arm'],j['slot'],kind),{})
    for k in ['success','strict','connected','physical','trigger','adopt','bare_success']:
        add(k,[sel(j)[k] for j in jobs])
    for k in ['success','strict']:add(k+'_Pass3',cols[k].max(axis=1))
    add('adopt_if_triggered',[sel(j)['adopt'] if sel(j)['trigger'] else None for j in jobs])
    add('added',[sel(j)['added'] if sel(j)['success'] else None for j in jobs])
    add('time_s',[j['standalone_s'] for j in jobs])
    add('W1_s',[sel(j)['w1_s'] for j in jobs])
    for key,tag in [('errors','length_MAE'),('cosine','direction_cos')]:
        for restricted in [False,True]:
            vals=[j['links'].get(key,[]) if not restricted or sel(j)['success'] else [] for j in jobs]
            n=max([len(x) for x in vals]+[1])
            add(tag+('_passing' if restricted else ''),[list(x)+[None]*(n-len(x)) for x in vals])
    for k in ('bare','full'):
        gs=[j['geometry'].get(k,{}) if success(j,k) else {} for j in jobs]
        add(k+'_clash75',[int(g['pairs75']>0) if g else None for g in gs])
        for gk in ('E85','pairs75','pairs85','E75','E90','pairs90','min_protein_A'):
            add(k+'_'+gk,[g.get(gk) for g in gs],'median' if gk=='min_protein_A' else 'mean')
        ss=[scores(j,k) for j in jobs]
        for chk in ('unchanged_stereo','optimized_valid'):
            add(k+'_'+chk,[v.get(chk) for v in ss])
        for stage in STAGES:
            val=[v.get(stage) for v in ss]
            prefix=k+'_'+stage+'_'
            if not any(x is not None for x in val) and stage=='Dock':continue
            targets=[native[j['pocket']].get(stage) for j in jobs]
            add(prefix+'mean',val)
            add(prefix+'median',val,'median')
            add(prefix+'Top1',val,'top1')
            add(prefix+'HA',[int(x<y) if None not in (x,y) else None for x,y in zip(val,targets)])
            add(prefix+'vs_native',[x-y if None not in (x,y) else None for x,y in zip(val,targets)])
    for st in ('Score','Min'):
        change=cols['full_'+st+'_mean']-cols['bare_'+st+'_mean']
        add('delta_deco_'+st,change)
        add('delta_deco_actual_'+st,np.where(cols['strict']==1.,change,np.nan))
    for metric in ('QED','SA','MW'):
        add('full_'+metric,[j.get('chem',{}).get(metric) for j in jobs])
    return cols,modes

def summary(mats,methods,reference,labels):
    ci=[];res={};base=mats[reference]
    pref={k:estimate(v,methods[k]) for k,v in base.items()}
    for arm in labels:
        res[arm]={}
        for key,arr in mats[arm].items():
            ans,boot,n,p=estimate(arr,methods[key])
            lo,hi,count=bounds(boot)
            row=dict(arm=arm,reference=reference,metric=key,n=n,pockets=p,estimate=ans,low=lo,high=hi,
                reference_n=None,reference_estimate=None,difference=None,diff_low=None,diff_high=None,bootstrap_valid=count,
                matched_n=None,matched_pockets=None,matched_difference=None,matched_low=None,matched_high=None)
            if key in base:
                q,qboot,qn,qp=pref[key];row.update(reference_n=qn,reference_estimate=q)
                if ans is not None and q is not None:
                    dl,dh,count=bounds(boot-qboot)
                    row.update(difference=ans-q,diff_low=dl,diff_high=dh,bootstrap_valid=count)
                    if arr.shape==base[key].shape and arr.shape[1]==3 and methods[key]=='mean' and key not in ['direction_cos','direction_cos_passing','length_MAE','length_MAE_passing']:
                        diff=arr-base[key];mv,mb,mn,mp=estimate(diff)
                        l,h,_=bounds(mb)
                        row.update(matched_n=mn,matched_pockets=mp,matched_difference=mv,matched_low=l,matched_high=h)
            ci.append(row);res[arm][key]=row
    return res,ci
def read_jobs():
    jobs=lines(R/'TASKS.jsonl')
    assert len(jobs)==720
    by={a:[j for j in jobs if j['arm']==a] for a in MODELS}
    panel=[(j['pocket'],j['seed'],j['slot'],j['bag'],j['prior_sha']) for j in by['Base']]
    assert len(panel)==90 and len({(v[0],v[1]) for v in panel})==90
    assert all([(j['pocket'],j['seed'],j['slot'],j['bag'],j['prior_sha']) for j in g]==panel for g in by.values())
    with gzip.open(R/'SCORE_DETAILS.jsonl.gz','rt') as f:scores=list(map(json.loads,f))
    native={v['pocket']:v for v in scores if v['arm']=='native'}
    db={(v['arm'],v['slot'],v['kind']):v for v in scores if v['arm']!='native'}
    assert len(native)==30 and len(native)+len(db)==len(scores)
    assert set(db)=={(j['arm'],j['slot'],k) for j in jobs for k in ['bare','full'] if (j['output']['success'] if k=='full' else j['output']['bare_success'] and j['output']['valid_bare'])}
    return by,native,db
def chem_quality(by):
    from score4 import getmol
    from rdkit.Chem import QED,Descriptors
    from rdkit.Contrib.SA_Score import sascorer
    cache={}
    for arm,group in by.items():
        for j in group:
            if j['output']['success']:
                tag=j['files']['full']['sha256']
                if tag not in cache:
                    m=getmol(j,'full');cache[tag]=dict(QED=QED.qed(m),SA=sascorer.calculateScore(m),MW=Descriptors.MolWt(m))
                j['chem']=cache[tag]
def counts_of(g,base):
    out=[j['output'] for j in g];f=[j['force'] for j in g]
    for x in out:
        c=x.get('final_contacts',{})
        assert not c.get('new_protein') and not c.get('new_intra')
    return dict(n=len(g),counts={k:sum(y[k] for y in out) for k in ['success','bare_success','strict','physical','trigger','adopt','connected']},
        pass3=len({j['pocket'] for j in g if j['output']['success']}),strict3=len({j['pocket'] for j in g if j['output']['strict']}),
        new_pass=sum(x['success']>y['output']['success'] for x,y in zip(out,base)),
        lost_pass=sum(x['success']<y['output']['success'] for x,y in zip(out,base)),
        failures=Counter(k for y in out if not y['success'] for k in y['failure']),reasons=Counter(j['choice'] for j in g),
        legacy_disagreements=sum(j['legacy_choice']!=j['output']['adopt'] for j in g),
        both_failed_disagreements=sum(j['legacy_choice']!=j['output']['adopt'] and j['choice'].startswith('both_failed') for j in g),
        successful_raw_refined=sum(bool(x['raw']['success'] and x['adopt']) for x in out),
        picked_w1=sum(bool(x['adopt'] and x['success']) for x in out),
        fallback_count=sum(x.get('deco',{}).get('fallbacks',0) for x in out),gate_rejections=sum(j.get('gate_rejections',0) for j in g),
        hard_clashes={k:sum(y.get('final_contacts',{}).get(k,0) for y in out) for k in ['new_protein','new_intra']},
        force_max={k:max(q[k] for q in f) for k in ['prot_max','dT_bound_A','dR_bound_rad','prot_dummy_force']},
        force_sum={k:sum(q[k] for q in f) for k in ['steps','protein_steps','active','atom_cap','scaled']},
        time_mean={k:float(np.mean([j[k] for j in g])) for k in ['standalone_s','deco_s','shared_s','elapsed_s']})
def cases(by,db,winner):
    from score4 import getmol
    from smoke4 import sdf_check
    valid=[]
    for a,b in zip(by['Base'],by[winner]):
        x,y=[db.get((j['arm'],j['slot'],'full'),{}).get('Score') for j in (a,b)]
        if None not in (x,y) and x>y:valid.append((y-x,a['slot'],a,b))
    used=set();pairs=[]
    for delta,slot,a,b in sorted(valid):
        if a['pocket'] in used:continue
        used.add(a['pocket'])
        folder=R/'cases'/f'{len(used):02d}_slot_{slot:03d}'
        folder.mkdir(exist_ok=True,parents=True)
        case=dict(slot=slot,pocket=a['pocket'],seed=a['seed'],bag=a['bag'],difference=delta,folder=str(folder.relative_to(R)),observations={})
        for j in [a,b]:
            name=j['arm'];record={}
            for kind in ['bare','full']:
                path=folder/(name+'_'+kind+'.sdf')
                out=sdf_check(getmol(j,kind),path,name+'_'+str(slot)+'_'+kind)
                q=db[name,slot,kind]
                record[kind]=dict(**j['geometry'][kind],Score=q.get('Score'),Min=q.get('Min'),Dock=q.get('Dock'),sdf=out)
            case['observations'][name]=record
        write(folder/'metrics.json',case)
        pairs.append(case)
        if len(pairs)==3:break
    write('CASE_INDEX.json',dict(rule=read('CONFIG.json')['cases'],world=True,winner=winner,cases=pairs))
def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES']
    runtime()
    by,native,db=read_jobs();chem_quality(by)
    winner=read('STAGE1_SELECTION.json')['winner']
    mats={};methods={};agg={}
    for k,g in by.items():
        mats[k],method=matrix(g,db,native);methods.update(method)
        agg[k]=counts_of(g,by['Base'])
    res,ci=summary(mats,methods,'Base',MODELS)
    extra,sub=summary(mats,methods,'D0',DECO)
    ci+=sub
    force_compare,sub=summary(mats,methods,ARMS[1],[ARMS[2]])
    ci+=sub
    assert all(x['output']['trigger']==y['output']['trigger'] and x['output']['raw']==y['output']['raw'] for x,y in zip(by[ARMS[1]],by[ARMS[2]]))
    for arm in DECO:
        pair=list(zip(by['D0'],by[arm]))
        agg[arm]['modified_slots']=sum(x['files'].get('full')!=y['files'].get('full') and x['files'].get('full',{}).get('sha256')!=y['files'].get('full',{}).get('sha256') for x,y in pair)
        agg[arm]['modified_actions']=sum(x['output'].get('deco',{}).get('actions')!=y['output'].get('deco',{}).get('actions') for x,y in pair)
        assert all(x['files'].get('bare')==y['files'].get('bare') for x,y in pair)
    for k in MODELS:
        geom=[x['geometry']['full'] for x in by[k] if x['output']['success']]
        agg[k]['clashing75_full']=sum(q['pairs75']>0 for q in geom)
        agg[k]['clashing75_bare']=sum(x['geometry']['bare']['pairs75']>0 for x in by[k] if x['output']['bare_success'])
        agg[k]['new_soft75']=sum(x['geometry']['full']['pairs75']>x['geometry']['bare']['pairs75'] for x in by[k] if x['output']['success'])
        agg[k]['loss_at_deco']=sum(x['output']['bare_success'] and not x['output']['success'] for x in by[k])
        agg[k]['protected_raw']=sum(x['output']['raw']['success'] and not x['output']['bare_success'] for x in by[k])
        assert not agg[k]['protected_raw']
    for k in MODELS:
        mv,mb,_,_=estimate(mats[k]['time_s']);bv,bb,_,_=estimate(mats['Base']['time_s'])
        l,h,_=bounds(mb/bb);agg[k]['time_ratio']=dict(point=mv/bv,low=l,high=h)
    with (R/'PAIRED_CI.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(ci[0]),lineterminator='\n')
        w.writeheader();w.writerows(ci)
    pool=list(db.values())+list(native.values())
    status=Counter(v['status'] for v in pool)
    na=[{k:v.get(k) for k in ('pocket','arm','slot','kind','reason')} for v in pool if v['status']!='OK']
    ref={st:dict(mean=float(np.mean(a)),median=float(np.median(a)),n=len(a)) if (a:=[q[st] for q in native.values() if q.get(st)!=None]) else None for st in STAGES}
    doc=dict(selection=read('STAGE1_SELECTION.json'),settings=read('CONFIG.json')['vina'],native=ref,group=agg,
        metrics=res,relative_to_D0=extra,A2_vs_A1=force_compare,status=status,missing=na,dock_status=Counter(q['dock_run']['status'] for q in pool if 'dock_run' in q),
        docking_NA=[q['dock_run'] for q in pool if q.get('dock_run',{}).get('status','OK')!='OK'],
        score_details='SCORE_DETAILS.jsonl.gz',score_details_sha=sha(R/'SCORE_DETAILS.jsonl.gz'),
        bootstrap=dict(seed=642011,draws=K,clusters=30,unit='one pocket with all three seeds and every method',draws_sha=hashlib.sha256(draws.tobytes()).hexdigest(),
                       marginal='difference of arm-level estimators on own pass sets',matched='paired mean differences on identical eligible slots'))
    write('SCORING.json',doc)
    cases(by,db,winner)
    state('3','30 口袋配对重采样、药化指标与世界坐标案例回读已完成')
if __name__=='__main__':stop('3统计',main)
