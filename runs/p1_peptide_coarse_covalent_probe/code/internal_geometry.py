"""Separate internal conformation errors from world-frame placement without altering any reported endpoint."""
import numpy as np
from collections import Counter
from geometry import signed,omega,length
from samples import records,res,CAP,AA
from safety import check,read,W,TRAIN,Path

def read_labels():
    result={}
    for k,_,p,pr,chain,*_ in read(W/'roster.json'):
        if k not in TRAIN: continue
        ls=[l for l in records(Path(p).read_text()) if l[21]==chain and (res(l) in AA or res(l) in CAP)]
        result[k]=[f'{res(l)}{l[22:27].strip()}.{l[12:16].strip()}' for l in ls]
    return result

def diagnostic(row,x,labels):
    k=row['id']
    xyz=read(W/f"{row['arm']}_{row['step']}_{k}_{row['seed_index']}.json")['world']
    q=x.xyz
    y=np.array(xyz)
    ix=x.ix
    check(len(labels)==len(q),'label drift')
    a=y-y.mean(0)
    b=q-q.mean(0)
    u,_,vt=np.linalg.svd(a.T@b)
    r=u@np.diag([1.,1.,np.sign(np.linalg.det(u@vt))])@vt
    internal=float(np.sqrt(np.square(a@r-b).sum(1).mean()))
    shift=float(np.linalg.norm(y.mean(0)-q.mean(0)))
    check(internal<=row['rmsd_A']+1.e-8 and np.linalg.det(r)>.999,'proper alignment')
    def worst(key):
        pairs=ix[key]
        if not pairs:return None
        e=np.abs(length(y,pairs)-length(q,pairs))
        j=int(np.argmax(e))
        return dict(pair=[labels[i] for i in pairs[j]],error_A=float(e[j]))
    plane=abs((omega(y,ix['omega'])+90)%180-90)
    flip=signed(y,ix['ca'])*signed(q,ix['ca'])<0
    labels_flip=[labels[p[0]] for p,yes in zip(ix['ca'],flip) if yes]
    check(len(labels_flip)==row['flips'],'handedness')
    return dict(aligned_rmsd_A=internal,centroid_shift_A=shift,flip_sites=labels_flip,
          max_plane_deg=float(plane.max()),worst_omega_atoms=[labels[i] for i in ix['omega'][int(plane.argmax())]],
          worst_cut=worst('all_cuts'),worst_ring_cut=worst('ring_cuts'))

def annotate(doc,data):
    from statistics import median, fmean
    names=read_labels()
    native_plane={}
    for key in TRAIN:
        x=data[key]['B']
        dev=abs((omega(x.xyz,x.ix['omega'])+90)%180-90)
        native_plane[key]=float(dev.mean())
    doc['source_omega_deg']=dict(per_complex=native_plane,mean=fmean(native_plane.values()),
                                 lt5=sum(y<5 for y in native_plane.values()))
    for arm,t in doc['arms'].items():
        for row in t['rows']:
            row['diagnostic']=diagnostic(row,data[row['id']][arm[0]],names[row['id']])
        low=[v for v in t['rows'] if v['rmsd_A']<=2]
        good=[v for v in low if v['flips']==0 and v['omega_plane_deg']<5 and
              (v['ring_cuts_max_err_A'] is None or v['ring_cuts_max_err_A']<.20)]
        t['within_2A']=dict(n=len(low),with_flips=sum(v['flips']>0 for v in low),
                            zero_flip_omega_lt5_and_ring_lt020=len(good),
                            accepted_slots=[(v['id'],v['seed']) for v in good])
        for k,rec in t['per_complex'].items():
            v=[r['diagnostic'] for r in t['rows'] if r['id']==k]
            rec['internal_median_A']=median(r['aligned_rmsd_A'] for r in v)
            rec['shift_median_A']=median(r['centroid_shift_A'] for r in v)
            counts=Counter(site for r in v for site in r['flip_sites'])
            rec['flips_by_site']=dict(counts)
            worst=[r['worst_ring_cut'] for r in v if r['worst_ring_cut'] is not None]
            if worst:
                rec['worst_ring_cut']=max(worst,key=lambda w:w['error_A'])
                check(abs(rec['worst_ring_cut']['error_A']-rec['ring_max_A'])<1.e-8,'ring summary')
