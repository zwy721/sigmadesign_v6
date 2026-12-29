"""40-step deterministic EDM with a post-reverse rigid correction in Angstrom."""
from safety import *
from physics import *
import torch
from copy import deepcopy

SCALE=2.7
def cap(v,m):
    return v*(m*(1.-1.e-5)/v.norm(dim=-1,keepdim=True).clamp_min(1.e-9)).clamp_max(1.)
def mat(w):
    a,b,c=w.unbind(1)
    z=torch.zeros_like(a)
    skew=torch.stack([z,-c,b,c,z,-a,-b,a,z],1).view(-1,3,3)
    theta=w.norm(dim=-1)[:,None,None]
    return torch.eye(3,device=w.device)+torch.sinc(theta/torch.pi)*skew+.5*torch.sinc(theta/(2*torch.pi)).square()*(skew@skew)
def apply(rot,x):return (rot@x.unsqueeze(-1)).squeeze(-1)

class Field:
    def __init__(self,keys,xs,bat,mols,gate):
        self.mask=(bat.frag_idx_map>=0)&(bat.node_entity<=1)
        self.center=bat.pocket_com[bat.batch[self.mask]]
        self.stats=[]
        offset=0
        data=[]
        for (k,s),x,m in zip(keys,xs,mols,strict=True):
            z=[a.GetAtomicNum() for a in m.GetAtoms()]
            f=x.frag_idx_map[(x.frag_idx_map>=0)&(x.node_entity<=1)].numpy()
            check(len(f)==len(z) and set(f)==set(range(len(x.frag_sizes))),'real atom fragments')
            het=read(TMP/'het'/(k+'.json'))
            check(digest(het)==gate['receptors'][k]['het_sha256'],'HET')
            cfg=gate['intermolecular_distance']
            i,j=np.triu_indices(len(z),1)
            h=Chem.GetDistanceMatrix(m,force=True)[i,j]
            valid=(h>=3)&(f[i]!=f[j])
            i,j,h=i[valid],j[valid],h[valid]
            rad=radii(z,'vdw')
            bounds=(rad[i]+rad[j])*np.where(h==3,.76,.85)
            pairs=np.stack([i,j,bounds,np.where(h==3,GAIN['hop3'],GAIN['hop4'])],axis=1)
            walls=[]
            for kind in NAMES:
                u=np.array(het[kind]).reshape(-1,4)
                walls.append((u[:,1:],limits(z,u[:,0],cfg[kind],kind)))
            data.append((f+offset,pairs,walls,np.array([a.GetMass() for a in m.GetAtoms()])))
            offset+=len(x.frag_sizes)
        dev=bat.x.device
        def tensor(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
        self.f=torch.tensor(np.concatenate([v[0] for v in data]),device=dev,dtype=torch.long)
        self.mass=tensor(np.concatenate([v[3] for v in data]))
        self.n=offset
        self.weight=self.mass/self.reduce(self.mass[:,None]).flatten()[self.f]
        self.walls=[]
        for c in range(2):
            indexes=[];coords=[];thresholds=[]
            for k,(_,_,walls,_) in enumerate(data):
                xyz,cut=walls[c]
                if not len(xyz):continue
                i,j=np.indices(cut.shape)
                indexes.extend((i.flatten()+sum(len(d[0]) for d in data[:k])).tolist())
                coords.append(xyz[j.flatten()])
                thresholds.append(cut.flatten())
            if indexes:self.walls.append((torch.tensor(indexes,device=dev),tensor(np.concatenate(coords)),tensor(np.concatenate(thresholds)),[GAIN['organic'],GAIN['inorganic']][c]))
        pairs=[]
        start=0
        for f,p,_,_ in data:
            p[:,:2]+=start
            pairs.append(p)
            start+=len(f)
        p=tensor(np.concatenate(pairs))
        self.i,self.j=p[:,0].long(),p[:,1].long()
        self.cut,self.gain=p[:,2],p[:,3]

    def reduce(self,v):
        return v.new_zeros((self.n,*v.shape[1:])).index_add_(0,self.f,v)

    def correct(self,pos,T,R,t):
        x=pos[self.mask]*SCALE+self.center
        i,j=self.i,self.j
        d=x[i]-x[j]
        r=d.norm(dim=1)
        v=d*((self.cut-r).relu()*self.gain/r.clamp_min(1.e-7))[:,None]
        intra=torch.zeros_like(x)
        intra.index_add_(0,i,v)
        intra.index_add_(0,j,-v)
        residual=self.reduce(intra).sum(0).norm()
        field=intra.clone()
        for idx,y,cut,gain in self.walls:
            term=wall((x[idx]-y)[:,None,:],cut[:,None],gain).squeeze(1)
            field.index_add_(0,idx,term)
        u=((.35-t)/.15).clamp(0,1)
        field*=u.square()*(3-2*u)
        # Project about each true heavy-atom COM with atomic mass weights.
        com=self.reduce(self.weight[:,None]*x)
        rel=x-com[self.f]
        shift=cap(self.reduce(self.weight[:,None]*field),.12)
        I=rel.square().sum(1)[:,None,None]*torch.eye(3,device=x.device)-rel[:,:,None]*rel[:,None,:]
        I=self.reduce(self.weight[:,None,None]*I)
        torque=self.reduce(self.weight[:,None]*torch.linalg.cross(rel,field))
        omega=cap(apply(torch.linalg.pinv(I,rtol=1.e-5,hermitian=True),torque),.06)
        rot=mat(omega)
        # Native T also includes unmasked dummies. Rotate that origin around the true COM.
        pivot=self.reduce(self.weight[:,None]*(x-self.center))-SCALE*T
        delta=shift+pivot-apply(rot,pivot)
        # Scale both changes together if the native origin would exceed the cap.
        factor=(.11999/delta.norm(dim=1,keepdim=True).clamp_min(1.e-9)).clamp_max(1.)
        omega*=factor
        shift*=factor
        rot=mat(omega)
        delta=cap(shift+pivot-apply(rot,pivot),.12)
        actual=delta-pivot+apply(rot,pivot)
        check(actual.norm(dim=1).max()<=.12 and torch.isfinite(delta).all() and residual<1e-4,'COM / internal force')
        self.stats.append(torch.stack([delta.norm(dim=1).max(),actual.norm(dim=1).max(),omega.norm(dim=1).max(),residual]))
        return T+delta/SCALE,rot@R

def edm(net,b,field):
    b=net._prepare_batch(b)
    origin,T0,R0,nums=net._get_initial_states(b)
    T,R=net.diffuser.sample_ref(torch.sum(nums),b.x.device)
    x=net._apply_transformations(origin,b,T0,R0,R,T)
    b=net._update_batch(b,origin,x)
    steps=torch.arange(41,device=x.device)
    times=(1.+steps/40*(.005**(1/3.)-1.))**3.
    zero=torch.linspace(0.,0.,41,device=x.device)**2.
    mask=b.frag_idx_map!=-1
    path=[x[mask]]
    for i,t in enumerate(times[:-1]):
        dt=times[i]-times[i+1]
        t_f=t.repeat_interleave(sum(nums))
        g=deepcopy(b)
        force,idx=net._compute_forces(batch=g,t=torch.tensor([t]*g.num_graphs,device=x.device))
        f,tau,m,I=net._compute_fragment_dynamics(batch=g,R_t=R,T_t=T,R0=R0,lig_forces=force,forces_idxs=idx)
        updates=net._predict_fragment_updates(force_per_fragment=f,torque_per_fragment=tau,frag_mass=m,frag_inertia_t=I)
        scores=net._compute_scores(dict(R_t=R,T_t=T),updates,t_f)
        Tn,Rn=net.diffuser.reverse(trans_t=T,R_t=R,trans_score=scores['pred_T_score'],rot_score=scores['pred_R_score'],
                                  noise_scale=zero[i],t=t,dt=dt)
        nxt=net._apply_transformations(x,b,T,R,Rn,Tn)
        if field is not None and t<=.35:
            Tn,Rn=field.correct(nxt,Tn,Rn,t)
            nxt=net._apply_transformations(x,b,T,R,Rn,Tn)
        T,R,x=Tn,Rn,nxt
        b=net._update_batch(b,origin,x)
        path.append(x[mask])
    return torch.stack(path)
