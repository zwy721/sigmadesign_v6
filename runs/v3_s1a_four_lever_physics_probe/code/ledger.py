from metrics import *
import numpy as np
import io
def csvfile(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for a in rows for k in a)),lineterminator='\n')
    w.writeheader()
    for a in rows:
        w.writerow({k:json.dumps(v,separators=(',',':')) if isinstance(v,(tuple,list,dict)) else v for k,v in a.items()})
    write(name+'.csv',buf.getvalue())
def pref(p,x):return {p+'_'+k:v for k,v in x.items()}
def chosen_oracle(res,k,arm):
    # Geometry order is fixed before post-scoring. Only the upper-bound event uses PB.
    # No energy or other chemistry score breaks ties or selects any candidate.
    indices=range(len(plan(k)[arm[0]]['candidates']))
    if not indices:return action(k,arm)
    valid=[i for i in indices if load(k,arm,i)['accept']]
    hit=[i for i in valid if res.raw(k,arm,i)['e2e_PB22']]
    return dict(source=arm,index=(hit or valid or [0])[0],accepted=int(bool(valid)),attempts=len(indices),
                reason='posthoc_any_guarded_PB22',any_rescued=int(bool(hit)))
def ledger(res,lever):
    policy=read(TMP/'policy.json')[lever]
    winner=read(TMP/'winner.json')['arm']
    output=[]
    analyses=defaultdict(dict)
    def add(k,tag,kind,decision):
        r=res.rs[k]
        arm,j=decision['source'],decision['index']
        base=res.baseline[k]
        raw=res.raw(k,arm,j)
        guard=raw if decision['accepted'] else base
        q=dict(panel=r.panel,slot=r.slot,pocket=r.pocket,seed=r.seed,lever=lever,arm=tag,record=kind,
               tier=res.pools['A'].get(k),cohort53=int(r.panel=='C2' and r.slot in res.pools['CD']),
               **decision,changed=int(guard['world_sha256']!=base['world_sha256']),candidate_rank=j+1)
        if lever!='B':
            a=plan(k)[lever]
            q.update(target=a['i'],origin=a['origin'],candidate_count=len(a['candidates']),rejected=a.get('rejected'))
        if arm not in ('Stop','A2'):
            y=load(k,arm,j)
            q.update(occ_45=y['occ'],old_occ_45=y['old_occ'],polar_35=y['polar'],route=y.get('route'),gamma=y.get('gamma'),
                    MAIN_steps=y.get('steps'),W_steps=y.get('W_steps'),selected=y.get('selected'),why=y.get('selection'),
                    failure=y['output']['failure'],bag=y['bag'])
            if lever!='B':q.update({l:v for l,v in a['candidates'][j].items() if l not in ('T','R')})
        if arm=='A2':
            q.update(target=None,origin='S0 Rule-Top1 Gentle',heavy_guard=12)
        output.append(dict(q,**pref('base',base),**pref('raw',raw),**pref('protected',guard)))
        if kind=='policy' or kind=='diagnostic':
            analyses[tag][k]=(raw,guard,decision['accepted'])
    for k,arms in policy.items():
        for tag,decision in arms.items():add(k,tag,'policy',decision)
        if lever in 'CD':
            physical='C2' if lever=='C' else winner
            add(k,'Oracle3' if lever=='C' else 'Oracle6','diagnostic',chosen_oracle(res,k,physical))
        if lever!='B':
            for arm in {'A':['A1'],'C':['C1','C2'],'D':['D1','D2','D3']}[lever]:
                for j in range(len(plan(k)[lever]['candidates'])):
                    p=job(k,arm,j)/'done.json'
                    if not p.exists():continue
                    y=load(k,arm,j)
                    add(k,arm,'candidate',dict(source=arm,index=j,accepted=y['accept'],attempts=1,reason='raw_candidate'))
    csvfile('SLOTS_LEVER_'+lever+'_S1A',output)
    return analyses
def tableblocks(res):
    panels=[sorted({r.pocket for r in res.rs.values() if r.panel==p}) for p in ('C2','D2')]
    rng=np.random.default_rng(642011)
    w={}
    for block in panels:
        check(len(block)==30,'blocks')
        draw=rng.integers(0,30,(2000,30))
        for j,h in enumerate(block):w[h]=(draw==j).sum(1).astype(float)
    check(len(w)==60,'disjoint blocks')
    return w
def means(x,w):
    n=w@np.isfinite(x).astype(float)
    return np.divide(w@np.nan_to_num(x),n,out=np.full_like(n,np.nan),where=n>0)
def field(x,k):
    if k=='cond_PB22':return x['PB22'] if x['success'] else None
    return x.get(k)
def pair(res,weights,meta,pairs):
    n=len(pairs)
    ans=dict(meta,n=n,passes=sum(x['e2e_PB22'] for _,x in pairs),
        gains=sum(x['e2e_PB22']>res.baseline[k]['e2e_PB22'] for k,x in pairs),
        losses=sum(x['e2e_PB22']<res.baseline[k]['e2e_PB22'] for k,x in pairs),
        changed=sum(x['world_sha256']!=res.baseline[k]['world_sha256'] for k,x in pairs))
    if not n:return ans,[]
    w=np.stack([weights[res.rs[k].pocket] for k,x in pairs],1)
    labels=OUT+['cond_PB22']
    old=np.array([[field(res.baseline[k],m) for m in labels] for k,x in pairs],float)
    new=np.array([[field(x,m) for m in labels] for k,x in pairs],float)
    diff=new-old
    ci=[]
    boot=means(diff,w)
    idx=labels.index('cond_PB22')
    boot[:,idx]=means(new[:,idx:idx+1],w)[:,0]-means(old[:,idx:idx+1],w)[:,0]
    def mean(x):
        v=x[np.isfinite(x)]
        return float(v.mean()) if len(v) else None
    for i,name in enumerate(labels):
        a,b=mean(old[:,i]),mean(new[:,i])
        delta=mean(diff[:,i]) if i!=idx else b-a if a!=None and b!=None else None
        valid=boot[np.isfinite(boot[:,i]),i]
        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
        ans.update({name:b,'base_'+name:a,'delta_'+name:delta,'n_'+name:int(np.isfinite(new[:,i]).sum())})
        if name=='Score':ans.update(ci95_score_low=lo,ci95_score_high=hi)
        ci.append(dict(meta,n=n,metric=name,n_before=int(np.isfinite(old[:,i]).sum()),n_after=int(np.isfinite(new[:,i]).sum()),
            n_complete_pairs=int(np.isfinite(diff[:,i]).sum()),before=a,after=b,delta=delta,ci95_low=lo,ci95_high=hi,
            clusters=len({res.rs[k].pocket for k,x in pairs}),draws=2000,valid=len(valid),seed=642011))
    return ans,ci
def aggregate(res):
    weights=tableblocks(res)
    out=[];ci=[]
    pools=res.pools
    common={'C2_53':['C2_'+str(i) for i in pools['CD']],'C2_90':[k for k,r in res.rs.items() if r.panel=='C2']}
    for lever in 'ABCD':
        results=ledger(res,lever)
        for tag,states in results.items():
            groups=dict(common,pool=list(states))
            if lever=='A':
                for label,panels in [('C2_13',['C2']),('aux_76',['D1','D2']),('D1_11',['D1']),('D2_65',['D2'])]:
                    keys=[k for k in states if res.rs[k].panel in panels]
                    groups[label]=keys
                    for tier in (1,2):groups[label+'_T'+str(tier)]=[k for k in keys if pools['A'][k]==tier]
                    for depth in (1,3):
                        groups[label+f'_shared_rescue_Top{depth}']=[k for k in keys if not res.baseline[k]['e2e_PB22']
                         and all(results[t][k][1]['e2e_PB22'] for t in (f'A1_Top{depth}','A2'))]
            if lever=='B':
                for j in range(3):groups['added_'+str(j)+('plus' if j==2 else '')]=[k for k in states if min(res.baseline[k]['added'],2)==j]
            for label,keys in groups.items():
                for policy,col in [('raw',0),('protected',1)]:
                    pairs=[(k,states[k][col] if k in states else res.baseline[k]) for k in keys]
                    accepted=[(k,x) for k,x in pairs if k in states and states[k][2]]
                    selections={'all':pairs}
                    if label in ('pool','C2_13','aux_76','D1_11','D2_65'):
                        selections.update(accepted=accepted,accepted_PB22=[(k,x) for k,x in accepted if x['e2e_PB22']],
                            rescued=[(k,x) for k,x in pairs if x['e2e_PB22'] and not res.baseline[k]['e2e_PB22']])
                    for scope,items in selections.items():
                        meta=dict(lever=lever,arm=tag,diagnostic=int(tag.startswith('Oracle')),panel=label,policy=policy,scope=scope,
                                  accepted=len(accepted),accepted_PB22=sum(v['e2e_PB22'] for _,v in accepted))
                        a,b=pair(res,weights,meta,items)
                        out.append(a);ci.extend(b)
    csvfile('SUMMARY_FOUR_LEVERS_S1A',out)
    csvfile('PAIRED_CI_FOUR_LEVERS_S1A',ci)
    return out
if __name__=='__main__':
    aggregate(Results())
    status('TABLES_PASS')
