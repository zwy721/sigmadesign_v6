"""Current pose only. Project virtual tip torques onto real-atom force couples."""
import inspect
import torch
import numpy as np
from safety import check
from unittest.mock import patch
import force6,dual
from native import SCALE

def unit(y):return y/y.norm(dim=-1,keepdim=True).clamp_min(1.e-5)
def maximum(x):return float(x.norm(dim=-1).max())

def port(e,q,s,k,x,y):
    # No additional decisions. Evaluate *all* port pairs with continuous weights.
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(e.z.rng(q.i,q.seed,k,'connection_frame'))
        logits,ports=e.predict([q],k)[0]
    p=torch.tensor(logits).sigmoid().square()
    a,b=s.atoms.T
    u,v=s.opt[:,:2].T
    weights=p[s.col]*torch.cat([torch.as_tensor(z).softmax(0) for z in ports])
    f=torch.zeros_like(x)
    tau=torch.zeros_like(q.T)
    for tip,i,j in ((u,a[s.col],b[s.col]),(v,b[s.col],a[s.col])):
        d=x[j]-y[tip]
        # Smooth saturating springs, reaction at the opposite anchor.
        w=.22*weights[:,None]*d/(1.+d.square().sum(1,keepdim=True)/4.).sqrt()
        f.index_add_(0,i,w);f.index_add_(0,j,-w)
        tau.index_add_(0,s.f[i],torch.linalg.cross(y[tip]-x[i],w))
    # Real atoms receive the moments around their centroid. Ignore null rotations.
    for i in range(s.n):
        mask=s.f==i
        r=x[mask];r=r-r.mean(0)
        I=torch.eye(3)*r.square().sum()-r.T@r
        omega=torch.linalg.pinv(I,rtol=1.e-4,hermitian=True)@tau[i]
        f[mask]+=torch.linalg.cross(omega.expand_as(r),r)
    check(torch.isfinite(f).all() and f.sum(0).norm()<.002,'port couples')
    return f*min(1.,.55*q.cap/max(1.e-6,maximum(f)))

def extra(e,arm,q,k,s,h,rep):
    t=dual.protocol['grids'][q.arm]['time'][k]
    main=q.arm=='M2_OPEN_BASE'
    if main:
        if arm!=3 or k<6 or t>.35:return rep
        a=min(1.,(.35-t)/.20)
        w=a*a*(3.-2.*a)
    else:
        check(8<=k<=16 and t<=.27,'suffix only')
        w=1.
    obs=e.z.pose(s,q.T,q.R,k)
    x=obs.core_pos
    f=torch.zeros_like(x)
    if arm!=5:
        hop=dual.graph_hops(s,h)
        i,j=s.ii,s.jj
        d=x[i]-x[j]
        r=d.norm(dim=1)
        cut=.87*(s.rl[i]+s.rl[j])
        mag=((cut-r).relu()*.32).clamp_max(q.cap)*(hop>=3)
        vec=mag[:,None]*unit(torch.where((r<.05)[:,None],q.T[s.f[i]]-q.T[s.f[j]],d))
        f.index_add_(0,i,vec);f.index_add_(0,j,-vec)
        check(f.sum(0).norm()<.001,'antisymmetry')
        f*=min(1.,q.cap/max(1.e-6,maximum(f)))
        q.rep['intra_max']=maximum(f)
    if arm!=4:
        vec=q.T*SCALE-s.center
        near=(x[:,None]-s.p).norm(dim=2).amin(1)
        dist=torch.stack([near[s.f==i].min() for i in range(s.n)])
        pull=torch.maximum(dist-4.5,vec.norm(dim=1)-s.radius-1.).relu()
        back=-unit(vec)*(.16*pull).clamp_max(.45*q.cap)[:,None]
        f+=back[s.f]
        q.rep['pull_max']=maximum(back)
    if arm in [2,3]:
        g=port(e,q,s,k,x,obs.tips)
        f+=g
        q.rep['port_max']=maximum(g)
    # One common scale, retaining internal pair antisymmetry.
    result=rep.clone()
    result[:h.m]+=f*w
    result*=min(1.,1.99999*q.cap/max(1.e-6,maximum(result)))
    check(maximum(result)<=2*q.cap and torch.isfinite(result).all() and not result[h.m:].count_nonzero(),'atom cap')
    q.rep.update(extra_weight=w,peak_atom=maximum(result))
    return result

def mount(e,arm):
    # Adapt the pinned force6 insertion without changing the mechanical solver.
    ns=dict(vars(force6))
    src=inspect.getsource(force6.mount)
    src=src.replace('  vectors.append(rep[h.valid])"""','  rep=add(q,k,s,h,rep)\n  vectors.append(rep[h.valid])"""')
    src=src.replace("or q.rep.get('prot_active',0)","or q.rep.get('prot_active',0) or q.rep.get('extra_weight',0)")
    src=src.replace("'condition':condition","'condition':condition,'add':add")
    ns['add']=lambda q,k,s,h,rep:extra(e,arm,q,k,s,h,rep)
    exec(compile(src,'m28/force6.mount','exec'),ns)
    with patch.object(dual,'combine',dual.u1_base):
        return ns['mount'](dual)
