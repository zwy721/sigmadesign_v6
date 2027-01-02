from oracle_s0 import *
from baseline_tables import *
from functools import lru_cache
METRICS=['success','e2e_PB22','cond_PB22','strict_PB22','Score','Min','Dock','LE','heavy','k','QED','SA','SA_norm','novel','scaffold_novel']
CHEM=METRICS[4:]
TESTS=read(B/'SCORING_PROTOCOL.json')['tests']
BOX=read(B/'BOXES.json')
SEL=['Rule-Top1','Oracle-Leaf']
def basevalues(r):
    a=r.a
    return dict(success=int(a['success']),PB22=int(a['PB22']),strict=int(a['strict']),e2e_PB22=int(a['joint']),
       strict_PB22=int(a['strict'])*int(a['PB22']),k=len(r.bag),clash_pairs=int(a['clash_pairs']),E_total=float(a['E_total']),
       world_sha256=a['world_sha256'],**slot(r)['stats'])
@lru_cache(None)
def measured(path):
    pb=read(path/'pb.json')
    v=read(path/'result.json')
    for file,h in v['hashes'].items():fixed(path/file,h)
    fixed(path/'raw.sdf',pb['sdf'])
    fixed(path/'mol.sdf',pb['ligand'])
    check(list(pb['tests'])==TESTS and pb['passed']==int(all(x==1 for x in pb['tests'].values())),'PB22')
    return pb,v
def outcome(r,rec):
    m=rec['output']
    path=path_energy(r,rec)
    ext={}
    if path:
        pb,v=measured(path)
        w=rec['files']['full']['sha256']
        fixed(TMP/rec['files']['full']['path'],w)
        check(pb['source']==w and pb['receptor']==BOX[r.pocket]['protein'],'measurement join')
        fixed(path/'receptor.pdbqt',BOX[r.pocket]['pdbqt'])
        check(all(read(path/'score_plan.json')[k]==BOX[r.pocket][k] for k in ['center','size']),'Vina box')
        ext=dict(world_sha256=w,PB22=pb['passed'],**pb['tests'],**{k:pb[k] for k in ['heavy','SA','QED','SA_norm','novel','scaffold_novel']},
             **{k:v[k] for k in ['Score','Min','Dock','score_status','dock_status']})
        ext['LE']=ext['Score']/ext['heavy'] if ext['Score'] is not None else None
    else:
        check(not m['success'],'no world')
        ext=dict(PB22=0,world_sha256='')
    return dict(success=m['success'],strict=m['strict'],e2e_PB22=m['success']*ext['PB22'],strict_PB22=m['strict']*ext['PB22'],
        k=len(rec['bag']),clash_pairs=rec['risk']['clash_pairs'],E_total=rec['risk']['E_total'],**ext)
def prefix(name,row):return {name+k:v for k,v in row.items()}
def allresults(rs):
    rows=[]
    arms={}
    pools=defaultdict(set)
    baseline={r.key:basevalues(r) for r in rs}
    for r in rs:
        old=baseline[r.key]
        for t,fs in tiers(r).items():
            pools[t].add(r.key)
            for start,arm in ARMS.items():
                ids=candidates(r,t,fs,start)
                attempts=[]
                for i in ids or [None]:
                    rec=read(job(r.key,i,start)) if i is not None else {}
                    raw=outcome(r,rec) if rec else old
                    ok=bool(rec and accept(r,rec,t))
                    keep=raw if ok else old
                    attempts.append((i,rec,raw,keep,ok))
                for sel in (['Solvent-Top1'] if t==30 else SEL[:1 if t==3 else 2]):
                    trials=attempts[:1] if sel==SEL[0] else attempts
                    chosen={}
                    for policy,j in [('unconditional',2),('protected',3)]:
                        win=next((u for u,a in enumerate(trials) if a[j]['e2e_PB22']),0)
                        chosen[policy]=win
                        arms[t,sel,start,policy,r.key]=trials[win][j]
                    for u,(i,rec,raw,keep,ok) in enumerate(trials):
                        f=next((f for f in fs if f['frag_idx']==i),{})
                        rows.append(dict(**index(r),tier=3 if t==30 else t,selector=sel,arm=arm,start=start,candidate_rank=u+1,frag_idx=i,
                            is_orphan_single=f.get('is_orphan_single'),zero_contact_solvent=f.get('zero_contact_solvent'),
                            triggered=int(bool(rec)),accepted=int(ok),chosen=int(u==chosen['protected']),
                            chosen_unconditional=int(u==chosen['unconditional']),any_leaf_rescued=int(not old['e2e_PB22'] and any(x[3]['e2e_PB22'] for x in trials)),
                            **{k:rec.get(k) for k in ['route','main_steps','W_steps','selected','selection','edges_equal','kept_edges','main_edges','bag','initial','terminal']},
                            new_failure=rec.get('output',{}).get('failure'),**prefix('base_',old),**prefix('raw_',raw),**prefix('protected_',keep)))
    csvout('SLOTS_DELETE_S0',rows)
    return baseline,arms,pools
def cluster(rows):
    hs=sorted({r.pocket for r in rows})
    check(len(hs) in (30,60),'bootstrap blocks')
    rng=np.random.default_rng(642011)
    blocks=[hs] if len(hs)==30 else [sorted({r.pocket for r in rows if r.panel==p}) for p in ['D1','D2']]
    w=np.zeros((2000,len(rows)))
    for block in blocks:
        draw=rng.integers(0,30,(2000,30))
        counts=np.stack([(draw==j).sum(1) for j in range(30)],1)
        for j,r in enumerate(rows):
            if r.pocket in block:w[:,j]=counts[:,block.index(r.pocket)]
    return w
def matrix(states):
    return np.asarray([[s['PB22'] if k=='cond_PB22' and s['success'] else
        None if k=='cond_PB22' or (k in CHEM and k!='k' and not s['success']) else s.get(k) for k in METRICS] for s in states],float)
def reduce(x,w):
    v=np.isfinite(x).astype(float)
    d=w@v
    return np.divide(w@np.nan_to_num(x),d,where=d>0,out=np.full_like(d,np.nan))
def pair(old,new,w,meta):
    a,b=matrix(old),matrix(new)
    diff=reduce(b,w)-reduce(a,w)
    out=[]
    s=dict(meta,n=len(a),base_pass=int(a[:,0].sum()),internal_pass=int(b[:,0].sum()),base_joint=int(a[:,1].sum()),joint=int(b[:,1].sum()),
        gains=int((b[:,1]>a[:,1]).sum()),losses=int((b[:,1]<a[:,1]).sum()),internal_losses=int((b[:,0]<a[:,0]).sum()))
    for j,k in enumerate(METRICS):
        base,val=mean(a[:,j]),mean(b[:,j])
        delta=val-base if base is not None and val is not None else None
        s.update({k:val,'base_'+k:base,'delta_'+k:delta,'n_'+k:int(np.isfinite(b[:,j]).sum())})
        valid=diff[np.isfinite(diff[:,j]),j]
        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (None,None)
        out.append(dict(meta,metric=k,n=len(a),baseline=base,estimate=val,delta=delta,ci95_low=lo,ci95_high=hi,
                        valid_bootstraps=len(valid),seed=642011,draws=2000))
    return s,out
def quality(states):
    guard=GATES['stage1_delete']['go']['quality_guard_on_rescued']
    q={k:mean(x.get(k) for x in states) for k in CHEM}
    le=[x['LE'] for x in states if x.get('LE') is not None]
    med=statistics.median(le) if le else None
    return dict(rescued=len(states),median_LE=med,**q,quality_pass=bool(states and len(le)==len(states)
       and med<=guard['max_median_LE'] and q['Score']<=guard['max_mean_vina_score']
       and q['QED']>=guard['min_mean_QED'] and q['SA']<=guard['max_mean_SA']))
def decisions(log):
    g=GATES['stage1_delete']
    go=g['go']
    c=g['conditional_selector']
    hi=g['conditional_high_k_only']
    rule,oracle=SEL
    def choose(q):
        return max(q,key=lambda x:x['rescued']) if q else None
    def both(x):
        return x['low']>=go['min_rescued_e2e_pb22_D1_plus_C2'] and x['high']>=go['min_rescued_e2e_pb22_D2']
    for x in log:
        x['eligible']=x['quality_pass'] and x['losses']==x['internal_losses']==go['max_regression_slots']
    best=choose([x for x in log if x['selector']==rule and x['eligible'] and both(x)])
    label='GO'
    if not best:
        label='CONDITIONAL_SELECTOR'
        candidates=[]
        for x in log:
            if x['selector']==oracle and x['eligible'] and both(x):
                ref=next(y for y in log if y['arm']==x['arm'] and y['selector']==rule)
                if x['rescued']>=c['min_oracle_over_rule_ratio']*ref['rescued'] or x['rescued']-ref['rescued']>=c['alt_min_oracle_minus_rule_slots']:
                    candidates.append(x)
        best=choose(candidates)
    if not best:
        label='CONDITIONAL_HIGH_K_ONLY'
        best=choose([x for x in log if x['eligible'] and x['high']>=hi['min_rescued_e2e_pb22_D2'] and x['low']<go['min_rescued_e2e_pb22_D1_plus_C2']])
    if not best:
        label='NO_GO'
        best=choose([x for x in log if x['selector']==rule])
    return dict(decision=label,best=best,arms=log)
def build():
    rs=data()
    baseline,arms,pools=allresults(rs)
    for p in ['D1','D2','C2']:
        check(sum(r.panel==p and r.key in pools[1] for r in rs)==GATES['stage1_delete']['tier1_denominators'][p],'tier1 denominator')
    summary=[]
    ci=[]
    gate=[]
    bonus=[]
    subsets={p:[r for r in rs if r.panel==p or p=='ALL' or (p=='D1+C2' and r.panel!='D2')] for p in PANEL+['D1+C2']}
    weights={p:cluster(s) for p,s in subsets.items()}
    for (t,sel),(start,arm),policy in itertools.product([(t,s) for t in (1,2,3,12) for s in SEL if t!=3 or s==SEL[0]]+[(30,'Solvent-Top1')],ARMS.items(),['protected','unconditional']):
        actual={}
        for r in rs:
            pool=(1 if not int(r.a['success']) else 2) if t==12 else t
            actual[r.key]=arms.get((pool,sel,start,policy,r.key),baseline[r.key])
        triggered=pools[1]|pools[2] if t==12 else pools[t]
        for p,subset in subsets.items():
            w=weights[p]
            old=[baseline[r.key] for r in subset]
            new=[actual[r.key] for r in subset]
            meta=dict(tier='1+2' if t==12 else 3 if t==30 else t,selector=sel,arm=arm,policy=policy,panel=p)
            mask=np.array([r.key in triggered for r in subset])
            for scope,use in [('panel',np.ones(len(old),bool)),('tier',mask)]:
                if not use.any():continue
                pre=[a for a,z in zip(old,use) if z]
                post=[a for a,z in zip(new,use) if z]
                s,b=pair(pre,post,w[:,use],dict(meta,scope=scope))
                ci.extend(b)
                summary.append(s)
                if policy=='protected':check(not s['internal_losses'],'monotone')
                if t==2 and scope=='tier' and policy=='protected' and p=='D1+C2':
                    cfg=GATES['stage1_delete']['tier2_bonus']
                    enable=s['gains']-s['losses']>=cfg['min_net_e2e_pb22_D1_plus_C2'] and s['losses']<=cfg['max_pb22_regressions_D1_plus_C2'] and s['delta_LE']<=cfg['max_delta_mean_LE']
                    bonus.append(dict(selector=sel,arm=arm,net=s['gains']-s['losses'],losses=s['losses'],delta_LE=s['delta_LE'],
                         tier2_bonus='ENABLE' if enable else 'DISABLE'))
            if t==1:
                y=[(r,state) for r,state in zip(subset,new) if r.key in pools[1] and state['e2e_PB22']]
                q=quality([v for r,v in y])
                summary.append(dict(meta,scope='rescued_PB22',n=len(y),**q))
                # Counterfactual description only: same rescued slots with a measurable baseline structure.
                match=[j for j,(r,v) in enumerate(zip(subset,new)) if r.key in pools[1] and v['e2e_PB22'] and old[j].get('LE') is not None]
                if match:
                    for metric in CHEM:
                        valid=[j for j in match if old[j].get(metric) is not None and new[j].get(metric) is not None]
                        if not valid:continue
                        base=np.array([old[j][metric] for j in valid],float)
                        v=np.array([new[j][metric] for j in valid],float)
                        wt=w[:,valid]
                        delta=reduce((v-base)[:,None],wt)[:,0]
                        ok=delta[np.isfinite(delta)]
                        lo,hi=np.quantile(ok,[.025,.975])
                        ci.append(dict(meta,scope='rescued_matched',metric=metric,n=len(valid),baseline=base.mean(),
                           estimate=v.mean(),delta=(v-base).mean(),ci95_low=lo,ci95_high=hi,
                           valid_bootstraps=len(ok),seed=642011,draws=2000))
                yy=[(r,state) for r,state in zip(subset,new) if r.key in pools[1] and state['success']]
                summary.append(dict(meta,scope='rescued_internal',n=len(yy),**{k:mean(u.get(k) for r,u in yy) for k in CHEM}))
                if p=='ALL' and policy=='protected':
                    high=sum(r.panel=='D2' for r,v in y)
                    gate.append(dict(selector=sel,arm=arm,low=len(y)-high,high=high,losses=s['losses'],internal_losses=s['internal_losses'],**q))
    csvout('SUMMARY_DELETE_S0',summary)
    csvout('PAIRED_CI_DELETE_S0',ci)
    g=decisions(gate)
    g['tier2_by_arm']=bonus
    g['tier2_bonus']=next(x['tier2_bonus'] for x in bonus if x['arm']==g['best']['arm'] and x['selector']==SEL[0])
    write(TMP/'stage1.json',g)
    return g
if __name__=='__main__':
    fixed(R/'PREREGISTERED_GATES.json',PINS[R/'PREREGISTERED_GATES.json'])
    for s in ('rule','oracle','t3'):
        check(read(TMP/(s+'_scored.json'))['unique'] and read(TMP/(s+'_done.json')),'missing stage '+s)
    g=build()
    status('DELETE_TABLES',result=g['decision'])
