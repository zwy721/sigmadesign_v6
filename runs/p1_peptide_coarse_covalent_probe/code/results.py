"""Paired contrasts on matched seeds. Set-level estimands use complexes as the unit."""
import math,hashlib,json
from collections import Counter
from statistics import fmean,median
from safety import *

FIELDS=['rmsd_A','soft75','E85','min_protein_A','CN_MAE_A','omega_plane_deg','flip_rate',
        'all_cuts_max_err_A','closure_max_err_A','ring_cuts_max_err_A','B_ring_max_A','B_all_max_A']

def finite_tree(x):
    if isinstance(x,float):check(math.isfinite(x),'nonfinite value')
    if isinstance(x,dict):
        for v in x.values():finite_tree(v)
    elif isinstance(x,(list,tuple)):
        for v in x:finite_tree(v)

def summarize(v):
    def col(k):return [r[k] for r in v if r.get(k) is not None]
    def avg(k):return fmean(col(k)) if col(k) else None
    def md(k):return median(col(k)) if col(k) else None
    def peak(k):return max(col(k),default=None)
    def per(k,s):return [r[k] for r in v if r['id']==s]
    ids=list(dict.fromkeys(r['id'] for r in v))
    flip=sum(col('flips'));centers=sum(col('centers'))
    medians=[median(per('rmsd_A',s)) for s in ids]
    return dict(n=len(v),rmsd_med_A=md('rmsd_A'),rmsd_best_A=min(col('rmsd_A')),rmsd_mean_A=avg('rmsd_A'),
        median_of_medians_A=median(medians),n_complexes=len(ids),median_pass=sum(y<=2 for y in medians),
        slot_pass=sum(y<=2 for y in col('rmsd_A')),soft_n=sum(col('soft75')),soft_rate=avg('soft75'),
        E85=avg('E85'),min_protein_A=avg('min_protein_A'),CN_MAE_A=avg('CN_MAE_A'),
        omega_plane_deg=avg('omega_plane_deg'),flips=flip,centers=centers,flip_rate=flip/centers,
        flat_CA=sum(col('flat_CA')),cut_max_A=peak('all_cuts_max_err_A'),cut_med_A=md('all_cuts_max_err_A'),
        closure_max_A=peak('closure_max_err_A'),closure_med_A=md('closure_max_err_A'),
        ring_med_A=md('ring_cuts_max_err_A'),ring_max_A=peak('ring_cuts_max_err_A'),
        ring_n=len(col('ring_cuts_max_err_A')),ring_ok_015=sum(y<.15 for y in col('ring_cuts_max_err_A')),
        ring_ok_020=sum(y<.2 for y in col('ring_cuts_max_err_A')),B_ring_max_A=peak('B_ring_max_A'),
        B_all_max_A=peak('B_all_max_A'))

def contrast(series,weights):
    # For non-additive outcomes, form the mean of paired slot differences, not a difference of unrelated medians.
    entries={}
    for arm in weights:
        entries[arm]={(r['id'],r['seed']):r for r in series[arm]}
    ids=list(entries[next(iter(weights))])
    check(all(set(z)==set(ids) for z in entries.values()),'unpaired contrast')
    out={}
    for f in FIELDS:
        delta={k:sum(w*entries[a][k][f] for a,w in weights.items()) for k in ids
               if all(entries[a][k].get(f) is not None for a in weights)}
        if delta:
            per={i:fmean(v for (name,seed),v in delta.items() if name==i) for i in TRAIN if any(k[0]==i for k in delta)}
            out[f]=dict(slots=len(delta),mean_delta=fmean(per.values()),median_delta=median(per.values()),
                        complexes_down=sum(v<0 for v in per.values()),by_id=per)
    return dict(weights=weights,metrics=out)

def certified(row,x,xyz,b):
    from geometry import metrics
    from force6 import soft
    import numpy as np, torch
    y=np.array(xyz,dtype=float)
    check(y.shape==(x.N,3),'world size')
    local=((torch.from_numpy(y)-x.origin)@x.axes).float()
    q=soft(local,x.graph.ref_pos[:x.P],x.rl,x.rp)
    geo=metrics(y,x.xyz,x.ix)
    for k in ['rmsd_A','CN_MAE_A','omega_plane_deg','flips','all_cuts_max_err_A','closure_max_err_A','ring_cuts_max_err_A']:
        check(geo[k]==row[k] or abs(geo[k]-row[k])<1e-8,'mismatch '+k)
    check(q['pairs75']==row['pairs75'] and abs(q['E85']-row['E85'])<1e-5 and int(q['pairs75']>0)==row['soft75'],'clash recheck')
    same=metrics(y,x.xyz,b.ix)
    # Also score the superset of B boundaries, retaining the protected C-alpha/beta contacts.
    check(set(map(tuple,x.ix['all_cuts']))<=set(map(tuple,b.ix['all_cuts'])),'C cut outside B')
    check(x.ix['closure']==b.ix['closure'],'different closure')
    return dict(row,B_ring_max_A=same['ring_cuts_max_err_A'],B_all_max_A=same['all_cuts_max_err_A'])

def verify_rows(rows,data,cfg,arm,step,n):
    expected=[(k,j) for k in TRAIN for j in range(n)]
    check([(r['id'],r['seed_index']) for r in rows]==expected,'grid coverage')
    output=[]
    for r in rows:
        k,j=r['id'],r['seed_index']
        check(r['arm']==arm and r['step']==step and r['seed']==cfg['seeds'][k][j] and r['mode']==arm[0],'seed/arm')
        saved=read(W/f'{arm}_{step}_{k}_{j}.json')
        check(r==saved['row'],'slot mismatched')
        output.append(certified(r,data[k][arm[0]],saved['world'],data[k]['B']))
    return output

def summary_arm(arm,cfg,data):
    doc=read(W/f'{arm}.json')
    check(doc['config']==sha(R/'CONFIG.json') and doc['arm']==arm,'wrong experiment')
    finite_tree(doc)
    curve=doc['monitor'];h=doc['history']
    check([d['step'] for d in curve]==list(range(0,1201,200)),'missing monitor')
    check(len(h)==1200 and [r[0] for r in h]==list(range(1,1201)),'step count')
    check(Counter(a for r in h for a in r[1:3])==Counter({i:300 for i in range(8)}),'training exposure')
    check(doc['active_gradient_tensors']==871,'active paths')
    for step,i,j,lr,n,loss,native,bondi,cov,norm in h:
        want=5e-5 if step<=800 else 5e-6+2.25e-5*(1+math.cos(math.pi*(step-800)/400))
        check(abs(lr-want)<1.e-12 and norm>0 and n in [0,1,2],'training schedule')
        if n==0:check(bondi==0 and cov in [None,0.],'high-noise penalty')
        check((cov is None)==(arm=='C_NoCov'),'ablation switched')
        calc=native+cfg['loss']['bondi']*bondi+cfg['calibration']['alpha']*(cov or 0)
        check(math.isclose(loss,calc,rel_tol=1e-5,abs_tol=2e-6),'composition')
    for m in curve:
        alpha=0 if arm=='C_NoCov' else cfg['calibration']['alpha']
        total=m['native']+cfg['loss']['bondi']*m['bondi']+alpha*sum(m[k] for k in cfg['loss']['cov_components'])
        check(math.isclose(total,m['objective'],rel_tol=1e-5),'diagnostic objective')
    mids=verify_rows(doc['paired_600'],data,cfg,arm,600,1)
    rows=verify_rows(doc['rows'],data,cfg,arm,1200,3)
    paired=[r for r in rows if not r['seed_index']]
    perf={k:summarize([r for r in rows if r['id']==k]) for k in TRAIN}
    groups={k:summarize([r for r in rows if r['id'] in ids]) for k,ids in
            [('PepBench',TRAIN[:3]),('NCAA',TRAIN[3:6]),('CPSea',TRAIN[6:])]}
    summary=summarize(rows)
    flags=dict(median_rmsd_le2=summary['median_of_medians_A']<=2,all_complex_medians_le2=summary['median_pass']==8,
        long_linear_le2=perf[TRAIN[2]]['rmsd_med_A']<=2,long_ring_le2=perf['CP02']['rmsd_med_A']<=2,
        all_ring_lt015=summary['ring_ok_015']==6,all_ring_lt020=summary['ring_ok_020']==6,
        omega_mean_lt5=summary['omega_plane_deg']<5,all_omega_means_lt5=all(r['omega_plane_deg']<5 for r in perf.values()),
        zero_CA_flips=summary['flips']==0)
    batches=hashlib.sha256(json.dumps([r[1:3] for r in h]).encode()).hexdigest()
    return dict(arm=arm,device=doc['uuid'],peak_GiB=doc['peak_GiB'],elapsed_s=doc['elapsed_s'],
        batch_order_sha=batches,exposures_per_example=300,active_gradient_tensors=doc['active_gradient_tensors'],
        train_steps=len(h),clip_fraction=fmean(r[-1]>1 for r in h),low_t_examples=sum(r[4] for r in h),
        train_loss_by_50=[fmean(r[5] for r in h[j:j+50]) for j in range(0,1200,50)],monitor=curve,acceptance=flags,
        overall=summary,per_complex=perf,subgroups=groups,paired_600=mids,paired_1200=paired,
        paired_summary_600=summarize(mids),paired_summary_1200=summarize(paired),rows=rows)

def compile_all(data,cfg):
    p0=read(O/'OVERFIT_PROBE.json')
    check([r['id'] for r in p0['paired']]==TRAIN,'P0 order')
    p0steps={t:[dict(p[t],B_ring_max_A=p[t]['ring_cuts_max_err_A'],B_all_max_A=p[t]['all_cuts_max_err_A'])
                    for p in p0['paired']] for t in ['before','after']}
    initial={s:verify_rows(rows,data,cfg,s+'_initial',0,1) for s,rows in read(W/'gate.json')['pre'].items()}
    arms={arm:summary_arm(arm,cfg,data) for arm in ARMS}
    check(len(set(q['batch_order_sha'] for q in arms.values()))==1,'unmatched training batches')
    for f in ['native','bondi','bond','angle13','omega','chiral']:
        check(arms['C_NoCov']['monitor'][0][f]==arms['C_Cov']['monitor'][0][f],'C initial drift')
    for f in ['native','bondi']:
        check(abs(arms['B_Cov']['monitor'][0][f]-p0['monitor'][0][f])<1e-5,'P0 objective')
    m600={'B_NoCov':p0steps['after'],**{k:d['paired_600'] for k,d in arms.items()}}
    m1200={k:d['rows'] for k,d in arms.items()}
    comps={'cov_at_C':{'C_Cov':1,'C_NoCov':-1},'C_under_cov':{'C_Cov':1,'B_Cov':-1}}
    comps600={**comps,'cov_at_B':{'B_Cov':1,'B_NoCov':-1},'C_no_cov':{'C_NoCov':1,'B_NoCov':-1},
        'combined':{'C_Cov':1,'B_NoCov':-1},'interaction':{'C_Cov':1,'C_NoCov':-1,'B_Cov':-1,'B_NoCov':1}}
    comparisons=dict(factorial_600={k:contrast(m600,w) for k,w in comps600.items()},
         matched_1200={k:contrast(m1200,w) for k,w in comps.items()})
    direct={a:{label:contrast(dict(p1=arms[a]['paired_1200'],ref=base),dict(p1=1,ref=-1))
              for label,base in [('P0_step0',p0steps['before']),('P0_step600',p0steps['after']),
                                ('same_arm_600',arms[a]['paired_600'])]} for a in ARMS}
    return dict(p0=p0steps,p0_summary={k:summarize(t) for k,t in p0steps.items()},
                step0=initial,step0_summary={k:summarize(v) for k,v in initial.items()},
                arms=arms,paired_comparisons=comparisons,paired_original_seed=direct)
