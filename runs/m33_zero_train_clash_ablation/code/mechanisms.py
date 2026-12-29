"""M33 changes are local to placement, W forces and the type-10 switch."""
from safety import check
from unittest.mock import patch
import inspect
import torch
import numpy as np
from rdkit import Chem
import geometry, force6, empty_sites, inter31

def vdw(numbers):
    pt=Chem.GetPeriodicTable()
    return np.array([pt.GetRvdw(int(z)) for z in numbers],dtype=np.float32)

def gates(r,i,xyz,dest,pocket,rp,protein_vdw,t,fail):
    z=geometry.SPEC[t][0]
    x=np.array(xyz)
    check(len(x)==r.GetNumAtoms(),'placement topology')
    lengths=Chem.GetDistanceMatrix(r,useBO=False,force=True)[i]
    hop=np.where(lengths>=98,99,1+lengths)
    new=vdw([z])[0]
    radii=vdw(force6.elements(r))+new
    d=np.linalg.norm(x-dest,axis=1)
    for mask,frac,label in [(hop==3,.75,'new_intra_hop3_gate'),(hop>=4,.80,'new_intra_hop4_gate')]:
        if np.any(mask & (d<np.float32(frac)*radii)):fail.append(label)
    cut=np.maximum(np.float32(.75)*(rp+np.float32(force6.BONDI[z])),np.float32(.78)*(protein_vdw+new))
    if np.any(np.linalg.norm(pocket-dest,axis=1)<cut):fail.append('new_protein_gate')

def placement():
    # Replace only the old Bondi block. Keep native sign choice and ranked fallback.
    src=inspect.getsource(geometry.place_decor)
    start=src.index('            if rp is not None:')
    end=src.index("            log['trials']",start)
    src=src[:start]+'            gates(r,i,xyz,dest,pocket,rp,protein_vdw,t,fail)\n'+src[end:]
    src=src.replace('gated,rp=None','gated,rp,protein_vdw')
    ns=dict(vars(geometry),gates=gates)
    exec(compile(src,'M33/place_decor','exec'),ns)
    return ns['place_decor']
enhanced=placement()

def decorate(e,s,q,v,pk,d,paired):
    # Both placements see the very same tensor. The no-ring branch stays native.
    src=inspect.getsource(empty_sites.decorate)
    modes=('D2','DI') if paired else ('DI',)
    src=src.replace("['D0','D2']",'modes').replace("('D0','D2')",'modes')
    at="place_decor(p,sample,prot,probs,True,None if d=='D0' else s.rp.numpy())"
    check(src.count(at)==1,'empty_sites API')
    src=src.replace(at,'place(d,p,sample,prot,probs,s.rp.numpy())')
    seen=[]
    def place(key,p,sample,prot,probs,rp):
        check(probs.dtype==np.float32 and (not seen or probs is seen[0]),'shared FP32 decoration')
        probs.setflags(write=False)
        seen.append(probs)
        if key=='D2':return geometry.place_decor(p,sample,prot,probs,True,rp)
        return enhanced(p,sample,prot,probs,True,rp,vdw(s.prot_z))
    ns=dict(vars(empty_sites),modes=modes,place=place)
    exec(compile(src,'M33/empty_sites','exec'),ns)
    rows=ns['decorate'](e,s,q,v,pk,d)
    check(len(seen) in (0,len(modes)),'shared probabilities')
    return list(rows.values()),seen[0] if seen else None

def radii(s):
    s.vl=torch.from_numpy(vdw(force6.elements(s.mol)))
    s.vp=torch.from_numpy(vdw(s.prot_z))

def risk(e,s,v):
    # All unique heavy-atom pairs at the chosen topology, including rigid interiors.
    x=v['core_A']
    mol=e.z.assess.compose(s,v['output'],s.l.q)
    i,j=torch.triu_indices(len(x),len(x),1)
    hop=torch.from_numpy(Chem.GetDistanceMatrix(mol,force=True).copy())[i,j]
    r=(x[i]-x[j]).norm(dim=1)
    rad=s.vl[i]+s.vl[j]
    dist=(x[:,None]-s.pk.xyz[None]).norm(dim=2)
    prot=int((dist<.78*(s.vl[:,None]+s.vp[None])).sum())
    h3=int(((r<.75*rad)&(hop==3)).sum())
    h4=int(((r<.80*rad)&(hop>=4)).sum())
    e3=float((.76*rad-r).relu()[hop==3].square().sum())
    e4=float((.82*rad-r).relu()[hop>=4].square().sum())
    ep=force6.soft(x,s.pk.xyz,s.vl,s.vp)['E90']
    return dict(pairs_prot_rvdw78=prot,pairs_hop3_rvdw75=h3,pairs_hop4_rvdw80=h4,
        clash_pairs=prot+h3+h4,E90_prot=ep,E76_hop3=e3,E82_hop4=e4,E_total=ep+e3+e4)

def choose_prot_intra(raw,ref,a,b):
    if not ref or not ref['complete']:return False,'no_complete_W'
    if raw['success'] and not ref['success']:return False,'protect_raw_success'
    if not raw['success'] and ref['success']:return True,'rescued'
    if not raw['success']:return force6.choose_prot(raw,ref,a['E_total'],b['E_total'])
    for k in ('clash_pairs','E_total'):
        if a[k]!=b[k]:return b[k]<a[k],'lower_'+k
    return False,'tie_raw'

def peak(f):return float(f.norm(dim=1).max())

def extra(e,q,k,s,h,rep):
    import dual
    check(q.arm=='M2_OPEN_W1_UNCOND' and 8<=k<=16,'suffix only')
    x=e.z.pose(s,q.T,q.R,k).core_pos
    hop=dual.graph_hops(s,h)
    i,j=s.ii,s.jj
    diff=x[i]-x[j]
    r=diff.norm(dim=1)
    cut=torch.where(hop==3,.76,.85)*(s.vl[i]+s.vl[j])
    gain=torch.where(hop==3,.18,.32)*(hop>=3)
    mag=((cut-r).relu()*gain).clamp_max(q.cap)
    d=torch.where((r<.05)[:,None],q.T[s.f[i]]-q.T[s.f[j]],diff)
    d[d.norm(dim=1)<1e-6]=d.new_tensor([1.,0.,0.])
    f=mag[:,None]*(d/d.norm(dim=1,keepdim=True))
    total=torch.zeros_like(x)
    total.index_add_(0,i,f)
    total.index_add_(0,j,-f)
    total*=min(1.,(1.-4*torch.finfo(x.dtype).eps)*q.cap/max(1e-8,peak(total)))
    residual=float(total.sum(0).norm())
    check(peak(total)<=q.cap and residual<1.e-5,'internal force cap or antisymmetry')
    out=rep.clone()
    out[:h.m]+=total
    out*=min(1.,1.99999*q.cap/max(1.e-8,peak(out)))
    check(peak(out)<=2*q.cap and torch.isfinite(out).all() and not out[h.m:].count_nonzero(),'combined atom cap')
    q.rep.update(extra_weight=1.,intra_max=peak(total),peak_atom=peak(out),peak_over_cap=peak(out)/q.cap,
                 residual=residual,split3=int(((mag>0)&(hop==3)).sum()),split4=int(((mag>0)&(hop>=4)).sum()))
    return out

def mount(e):
    # Same insertion point as m28. Leave the original W and A3 terms in rep.
    import dual
    ns=dict(vars(force6),add=lambda *a:extra(e,*a))
    src=inspect.getsource(force6.mount)
    at='  vectors.append(rep[h.valid])"""'
    check(src.count(at)==1,'force6 insertion point')
    src=src.replace(at,'  rep=add(q,k,s,h,rep)\n'+at)
    src=src.replace("or q.rep.get('prot_active',0)","or q.rep.get('prot_active',0) or q.rep.get('extra_weight',0)")
    src=src.replace("'condition':condition","'condition':condition,'add':add")
    exec(compile(src,'M33/force6.mount','exec'),ns)
    with patch.object(dual,'combine',dual.u1_base):return ns['mount'](dual)

class Switched(inter31.InterResidual):
    active=False
    def split(self,bb,args):
        if self.active:return super().split(bb,args)
        self.n=0
        batch=args[0]
        sel=batch.edge_entity==10
        if sel.any():
            batch.edge_index=batch.edge_index[:,~sel]
            batch.edge_attr=batch.edge_attr[~sel]
            batch.edge_entity=batch.edge_entity[~sel]
    def add(self,module,args,base):
        if not self.active:return base
        return super().add(module,args,base)

def enable(net):
    with patch.object(inter31,'InterResidual',Switched):inter31.enable(net)
    inter=net.backbone.inter
    inter.active=False
    production=net.production
    def checked(*args,**kw):
        check(not inter.active,'production must be off')
        out=production(*args,**kw)
        check(not inter.active and inter.n==0,'production leaked edges')
        return out
    net.production=checked
    return inter
