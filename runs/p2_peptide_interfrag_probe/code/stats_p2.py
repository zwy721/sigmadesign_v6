"""Audit every saved coordinate array, including the two P1 controls.
One row per (arm, step, complex, seed), with signed angular differences wrapped before taking abs.
"""
from safety import *
from results import summarize, certified, finite_tree
from geometry import omega, signed, length
from internal_geometry import read_labels
from collections import Counter
from statistics import median,fmean
import math,numpy as np,torch

BASE=('B_Cov','C_Cov')
ALL=(*BASE,*ARMS)
CONTRASTS=[('C_Inter','C_Cov'),('Bplus_Inter','Bplus_NoInter'),
           ('Bplus_NoInter','B_Cov'),('Bplus_NoInter','C_Cov')]

def slot(a,t,k,j):
    return (I/'.work' if a in BASE else W)/f'{a}_{t}_{k}_{j}.json'

def load_data():
    cfg=read('CONFIG.json')
    fixed(W/'graphs.pt',cfg['graph_sha'])
    return cfg,torch.load(W/'graphs.pt',map_location='cpu',weights_only=False)

def score(a,t,cfg,data,labels,stored=None):
    mode=MODES.get(a,a[0])
    rows=[]
    for k in TRAIN:
        x=data[k][mode]
        ref=x.xyz
        ix=x.ix
        atoms=labels[k]
        check(len(atoms)==len(ref),'label order')
        for j,seed in enumerate(cfg['seeds'][k]):
            f=slot(a,t,k,j)
            job=read(f)
            r=job['row']
            check((r['id'],r['seed'],r['arm'],r['step'],r['mode'],r['seed_index'])==(k,seed,a,t,mode,j),'slot key')
            if stored is not None:
                official=stored[len(rows)]
                check(all(official[key]==value for key,value in r.items()),'row tampering')
            z=np.array(job['world'])
            check(np.isfinite(z).all(),'world nonfinite')
            v=certified(r,x,z,data[k]['B'])
            # The absolute drift relative to the source is not the distance from the closest plane.
            dt=np.abs((omega(z,ix['omega'])-omega(ref,ix['omega'])+180)%360-180)
            check(abs(float(dt.max())-r['omega_drift_max_deg'])<1e-8,'wrapped angle')
            flips=[atoms[c[0]] for c,bad in zip(ix['ca'],signed(z,ix['ca'])*signed(ref,ix['ca'])<0) if bad]
            check(len(flips)==r['flips'],'chiral signs')
            worst=None
            if ix['ring_cuts']:
                err=np.abs(length(z,ix['ring_cuts'])-length(ref,ix['ring_cuts']))
                worst=[atoms[i] for i in ix['ring_cuts'][int(err.argmax())]]
            p=z-z.mean(0)
            q=ref-ref.mean(0)
            u,_,vt=np.linalg.svd(p.T@q)
            rot=u@np.diag([1.,1.,np.sign(np.linalg.det(u@vt))])@vt
            internal=float(np.sqrt(np.square(p@rot-q).sum(1).mean()))
            check(internal<=v['rmsd_A']+1.e-7 and np.linalg.det(rot)>.999,'proper rotation')
            keep=['arm','mode','step','id','seed_index','seed','rmsd_A','min_protein_A','soft75','E85',
                  'CN_MAE_A','omega_plane_deg','omega_drift_max_deg','flips','centers','flip_rate','flat_CA',
                  'ring_cuts_max_err_A','closure_max_err_A','all_cuts_max_err_A','B_ring_max_A','B_all_max_A']
            rows.append(dict(**{k:v[k] for k in keep},slot_sha=sha(f),omega_ref_mae_deg=float(dt.mean()),
                  n_omega=len(dt),omega_gt90=int((dt>90).sum()),worst_ring_atoms=worst,flip_sites=flips,
                  aligned_A=internal,centroid_A=float(np.linalg.norm(z.mean(0)-ref.mean(0)))))
    check(len(rows)==24,'three seeds per complex')
    return rows

def aggregate(rows):
    u=summarize(rows)
    def common(v):
        return v['rmsd_A']<=2 and v['omega_plane_deg']<5 and not v['flips'] and (v['ring_cuts_max_err_A'] or 0)<.20
    u.update(omega_ref_mae_deg=fmean(v['omega_ref_mae_deg'] for v in rows),omega_gt90=sum(v['omega_gt90'] for v in rows),
       n_omega=sum(v['n_omega'] for v in rows),geometry_pass=sum(map(common,rows)),
       median_aligned_A=median(v['aligned_A'] for v in rows),median_centroid_A=median(v['centroid_A'] for v in rows))
    return u
def group(rows):
    overall=aggregate(rows)
    per={k:aggregate([v for v in rows if v['id']==k]) for k in TRAIN}
    check(overall['centers']==234 and overall['ring_n']==6,'counts')
    flags=dict(median=overall['median_of_medians_A']<=2,short_and_long=overall['median_pass']==8,
               long_linear=per[TRAIN[2]]['rmsd_med_A']<=2,long_ring=per['CP02']['rmsd_med_A']<=2,
               all_ring_lt020=overall['ring_ok_020']==6,all_ring_lt015=overall['ring_ok_015']==6,
               absolute_plane=overall['omega_plane_deg']<5,zero_flips=overall['flips']==0)
    return dict(overall=overall,per_complex=per,flags=flags,rows=rows)

def check_ring_failure(data,labels,arms):
    # Use the maximum absolute cut error, independent of whether the bond expanded or collapsed.
    worst=max((r for r in arms[ARMS[1]]['steps']['1200']['rows'] if r['id']=='CP02'),
              key=lambda r:r['ring_cuts_max_err_A'])
    k=worst['id']
    names=labels[k]
    i,j=[names.index(label) for label in worst['worst_ring_atoms']]
    x=data[k]['Bplus']
    center=next(g for g in x.ix['ca'] if g[0] in (i,j))
    def local(y):
        return dict(distance_A=float(np.linalg.norm(y[i]-y[j])),signed_triple_A3=float(signed(y,[center])[0]))
    out=dict(seed=worst['seed'],id=k,atoms=worst['worst_ring_atoms'],oriented_atoms=[names[a] for a in center],
             reference=local(x.xyz),arms={})
    for a in ALL:
        out['arms'][a]=local(np.asarray(read(slot(a,1200,k,worst['seed_index']))['world']))
    check(abs(abs(out['arms'][ARMS[1]]['distance_A']-out['reference']['distance_A'])
              -worst['ring_cuts_max_err_A'])<1.e-7,'worst cut')
    return out

def delta(left,right):
    v,w=left['rows'],right['rows']
    check(all((x['id'],x['seed'])==(y['id'],y['seed']) for x,y in zip(v,w,strict=True)),'unpaired slots')
    cols=['rmsd_A','soft75','E85','CN_MAE_A','omega_plane_deg','omega_ref_mae_deg','flip_rate',
          'flips','B_all_max_A','B_ring_max_A','closure_max_err_A','aligned_A']
    def diffs(k):
        return {c:[x[c]-y[c] for x,y in zip(v,w) if (not k or x['id']==k) and x[c]!=None and y[c]!=None] for c in cols}
    def means(d):
        return {c:fmean(nums) for c,nums in d.items() if nums}
    def med_changes(m):
        return {c:left[m][c]-right[m][c] for c in ('median_of_medians_A','rmsd_med_A','flips','flip_rate','ring_max_A','ring_ok_020')}
    per={k:dict(mean=means(diffs(k)),rmsd_med_A=left['per_complex'][k]['rmsd_med_A']-right['per_complex'][k]['rmsd_med_A'],
          rmsd_slot_deltas=diffs(k)['rmsd_A']) for k in TRAIN}
    return dict(mean_delta=means(diffs(None)),summary_delta=med_changes('overall'),
        lower_rmsd_complexes=sum(r['rmsd_med_A']<0 for r in per.values()),
        lower_rmsd_slots=sum(d<0 for d in diffs(None)['rmsd_A']),by_id=per)

def verify_train(doc,cfg,base):
    a=doc['arm']
    check(a in ARMS and doc['config']==sha(R/'CONFIG.json'),'configuration key')
    history=doc['history']
    finite_tree(doc)
    check(len(history)==1200 and [v['step'] for v in doc['monitor']]==list(range(0,1201,200)),'training length')
    check(Counter(z for r in history for z in r[1:3])==Counter({i:300 for i in range(8)}),'exposures')
    bh=hashlib.sha256(json.dumps([v[1:3] for v in history]).encode()).hexdigest()
    check(bh==base['batch_order_sha'],'P1 training samples')
    for idx,(step,i,j,lr,n,loss,native,bondi,cov,norm) in enumerate(history,1):
        exp=5.e-5 if step<=800 else 5.e-6+2.25e-5*(1+math.cos(math.pi*(step-800)/400))
        check(step==idx and abs(lr-exp)<1e-12 and n in (0,1,2) and norm>0,'schedule')
        check(n or (not bondi and not cov),'low noise')
        check(math.isclose(loss,native+cfg['loss']['bondi']*bondi+cfg['alpha']*cov,rel_tol=1.e-5,abs_tol=2.e-6),'composition')
    expected=0 if a==ARMS[0] else 40
    check(len(doc['awakened'])==expected,'gradient routing')
    return dict(train_steps=len(history),batch_order_sha=bh,train_examples_per_id=300,peak_GiB=doc['peak_GiB'],
        low_t_examples=sum(r[4] for r in history),clip_fraction=fmean(r[-1]>1 for r in history),
        monitor=doc['monitor'],gradient_checks=doc['gradient_checks'],elapsed_except_initial_s=doc['elapsed_s'],
        active10=len(doc['awakened']),uuid=doc['uuid'],train_loss50=[fmean(r[5] for r in history[k:k+50]) for k in range(0,1200,50)])

def compile_all(cfg,data):
    p1=read(I/'OVERFIT_P1.json')['arms']
    labels=read_labels()
    arms={}
    for a in ALL:
        if a in BASE:
            rows=score(a,1200,cfg,data,labels,p1[a]['rows'])
            u=group(rows)
            check(all(u['overall'][k]==v for k,v in p1[a]['overall'].items()),'P1 statistic mismatch')
            arms[a]=dict(source='P1',steps={'1200':u},monitor=p1[a]['monitor'],peak_GiB=p1[a]['peak_GiB'])
        else:
            doc=read(W/(a+'.json'))
            check(doc['arm']==a,'arm input')
            p=verify_train(doc,cfg,p1['C_Cov'])
            out={str(t):group(score(a,t,cfg,data,labels,doc['steps'][str(t)])) for t in cfg['eval_steps']}
            arms[a]=dict(source='P2',steps=out,**p)
    for m in ('native','bondi','bond','angle13','omega','chiral'):
        for left,right in [('C_Inter','C_Cov'),('Bplus_Inter','Bplus_NoInter')]:
            u,v=[arms[k]['monitor'][0][m] for k in (left,right)]
            check(abs(u-v)<1.e-5,'initial objective mismatch '+m)
    r0=arms['C_Inter']['steps']['0']['rows'][::3]
    old=read(I/'OVERFIT_P1.json')['step0']['C']
    c_error=max(abs(p['rmsd_A']-q['rmsd_A']) for p,q in zip(r0,old,strict=True))
    bp_error=max(float(np.max(np.abs(np.array(read(slot(ARMS[0],0,k,j))['world'])-np.array(read(slot(ARMS[1],0,k,j))['world']))))
                 for k in TRAIN for j in range(3))
    end={a:v['steps']['1200'] for a,v in arms.items()}
    comp={a+' - '+b:delta(end[a],end[b]) for a,b in CONTRASTS}
    src={k:float(np.abs((omega(data[k]['B'].xyz,data[k]['B'].ix['omega'])+90)%180-90).mean()) for k in TRAIN}
    return dict(arms=arms,comparisons=comp,source_plane_deg=src,source_plane_mean_deg=fmean(src.values()),
        worst_main_ring=check_ring_failure(data,labels,arms),
        step0_checks=dict(max_Bplus_world_diff_A=bp_error,max_C_P1_seed_RMSD_diff_A=c_error))
