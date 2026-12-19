"""Pure geometry. Both fields returned in the native pseudo-force units."""
import torch, numpy as np,inspect
BONDI={6:1.70,7:1.55,8:1.52,9:1.47,15:1.80,16:1.80,17:1.75,35:1.85,53:1.98,34:1.90,5:1.92,1:1.20}
def radii(z):
    assert all(int(x)>1 for x in z)
    return torch.tensor([BONDI.get(int(x),1.70) for x in z],dtype=torch.float32)
def elements(m):return [a.GetAtomicNum() for a in m.GetAtoms()]
def align(s,protein):
    g=protein['graph'];z=protein['element']
    assert torch.equal(s.pk.xyz,g['pos']) and len(g['pos'])==len(z) and (z>1).all()
    assert torch.equal(g['x'][:,0],z.float()) and torch.equal(s.p,g['pos'][(z>1)&g['mask']&(g['node_entity']==4)])
    assert (z[g['node_entity']==5]==6).all()
    zz=elements(s.mol)
    assert len(zz)==len(s.f) and min(zz)>1
    assert torch.equal(s.l.x[:,0],torch.tensor(zz).float())
    s.prot_z=z;s.rl=radii(zz);s.rp=radii(z.tolist())
    return dict(protein=len(z),legacy_masked=len(s.p),C_alpha=int((g['node_entity']==5).sum()),ligand=len(zz))
def soft(x,p,rl,rp):
    assert x.dtype==p.dtype==rl.dtype==rp.dtype==torch.float32
    r=(x[:,None]-p[None]).norm(dim=2)
    assert torch.isfinite(r).all()
    d=dict(min_protein_A=float(r.min()))
    for c,label in [(.75,'75'),(.85,'85'),(.90,'90')]:
        overlap=(c*(rl[:,None]+rp[None])-r).clamp_min(0)
        d['pairs'+label]=int(overlap.count_nonzero());d['E'+label]=float(overlap.square().sum())
    return d
def field(x,p,rl,rp,centers,alpha,cap,c):
    assert x.dtype==p.dtype==rl.dtype==rp.dtype==centers.dtype==torch.float32
    delta=x[:,None]-p[None]
    r=delta.norm(dim=2)
    assert torch.isfinite(r).all()
    cut=c*(rl[:,None]+rp[None])
    i,j=torch.where(r<cut)
    mag=((cut[i,j]-r[i,j])*alpha).clamp(max=cap)
    direction=delta[i,j]/r[i,j,None].clamp_min(1e-4)
    small=r[i,j]<.05
    if small.any():
        u=centers[i[small]]-p[j[small]]
        u[u.norm(dim=-1)<1e-6]=x.new_tensor([1.,0.,0.])
        direction[small]=u/u.norm(dim=-1,keepdim=True)
    f=torch.zeros_like(x)
    f.index_add_(0,i,mag[:,None]*direction)
    before=f.norm(dim=1,keepdim=True)
    cap2=2.*cap
    # Round the scale toward the interior of the FP32 sphere on clipped rows.
    ratio=(cap2/before.clamp_min(1e-12)).clamp_max(1.)
    f=f*torch.where(before>cap2,ratio*(1-2*torch.finfo(f.dtype).eps),ratio)
    mx=float(f.norm(dim=1).max())
    assert torch.isfinite(f).all() and mx<=cap2 and (mag<=cap).all()
    return f,dict(prot_active=len(i),prot_degenerate=int(small.sum()),prot_atom_cap=int((before>cap2).sum()),prot_max=mx)
def condition(s,h,T,R,alpha,cap,c):
    from native import rigid,SCALE
    x=rigid(h.q,h.f,T,R)[:h.m]
    assert len(s.f)==h.m and torch.equal(s.f,h.f[:h.m])
    f,diag=field(x,s.pk.xyz,s.rl,s.rp,SCALE*T[s.f],alpha,cap,c)
    a=torch.zeros_like(h.q);a[:h.m]=f
    assert not a[h.m:].count_nonzero()
    diag.update(prot_alpha=alpha,prot_c=c,prot_dummy=len(a)-h.m,prot_dummy_force=float(a[h.m:].abs().max()) if len(a)>h.m else 0.)
    return a,diag
def mount(dual):
    # Inject between the old ligand term and its per-molecule mechanical envelope.
    source=inspect.getsource(dual.combine)
    at='  vectors.append(rep[h.valid])'
    skip="if not any(q.rep['pairs_active'] for q in states)"
    assert source.count(at)==source.count(skip)==1
    replace="""  alpha_p,c=control
  if alpha_p:
   new,detail=condition(s,h,q.T,q.R,alpha_p,q.cap,c)
   q.rep.update(detail)
   assert not rep[h.m:].count_nonzero()
   rep=rep+new
  vectors.append(rep[h.valid])"""
    source=source.replace(at,replace).replace(skip,"if not any(q.rep['pairs_active'] or q.rep.get('prot_active',0) for q in states)")
    # Per-step switches are externally locked. Unchanged float32 force and score path.
    ns={**vars(dual),'condition':condition,'control':(0.,.85)}
    exec(compile(source,'v6-6a/dual.combine','exec'),ns)
    def wrapped(states,k,*args):
        ns['control']=wrapped.policy(k)
        scores=ns['combine'](states,k,*args)
        for q in states:
            v=q.rep
            assert v['dT_bound_A']<=.2 and v['dR_bound_rad']<=.12 and np.isfinite(list(v.values())).all(),v
        assert all(torch.isfinite(scores[k]).all() for k in ('pred_T_score','pred_R_score'))
        return scores
    wrapped.policy=lambda k:(0.,.85)
    return wrapped

def trigger(raw,e):
    return bool(raw['eligible'] and (not raw['success'] or e>0.))
def choose_prot(raw,refined,energy0,energy1):
    if not refined or not refined['complete'] or not raw['eligible']:return False,'incomplete_or_absent'
    if raw['success']:
        if not refined['success']:return False,'protect_raw_success'
        return energy1<energy0,'lower_energy' if energy1<energy0 else 'no_improvement'
    if refined['success']:return True,'rescued'
    def key(x):
        return (int(x['pocket_clashes']==0),-sum(x[k] for k in ('pocket_clashes','nonbond_clashes','hard_overlaps')),x['min_nonbond_A'] if x['min_nonbond_A'] is not None else float('inf'))
    return key(refined)>key(raw),'both_failed_protein_then_clashes_then_distance'
