"""Row-vector physical frames. Only the observed geometry enters the frame."""
import copy
from dataclasses import dataclass
import torch
from safety import check

@dataclass(frozen=True)
class Frame:
    origin: torch.Tensor
    axes: torch.Tensor
    kind: str
    def local(self,x):
        return ((x.double()-self.origin)@self.axes).float()
    def world_vector(self,v):
        return v @ self.axes.T.to(v)
    def world(self,y):
        return self.world_vector(y)+self.origin.to(y)


def frame(graph,tips=None):
    real=(graph.node_entity==4)&graph.mask
    protein=bool(real.any())
    if not protein:
        real=(graph.node_entity==0)&graph.mask
    ref=graph.ref_pos[real].double()
    check(len(ref)>0 and bool(torch.isfinite(ref).all()),'missing/invalid frame points')
    origin=ref.mean(0)
    v=ref-origin
    def far(x):
        d=x.square().sum(1)
        m=d.max()
        ix=torch.nonzero(d>=m-m.clamp_min(1.)*1.e-12)[0,0]
        return x[ix]
    def orthogonal(v):
        a=far(v)
        a=a/a.norm().clamp_min(1.e-15)
        b=far(v-(v@a)[:,None]*a)
        return a,b
    a,b=orthogonal(v)
    if not protein and b.norm()<1.e-6 and tips is not None:
        a,b=orthogonal(torch.cat([v,tips.double()-origin]))
    check(b.norm()>1.e-10,'degenerate physical reference frame')
    b=b/b.norm()
    c=torch.linalg.cross(a,b)
    axes=torch.stack([a,b,c],dim=1)
    check((axes.T@axes-torch.eye(3,dtype=axes.dtype)).abs().max()<1.e-9 and
          torch.linalg.det(axes)>0,'invalid frame')
    return Frame(origin,axes,'protein' if protein else 'ligand')


def map_obs(obs,transform):
    o=copy.copy(obs)
    o.graph=obs.graph.clone()
    o.graph.ref_pos=transform(obs.graph.ref_pos)
    for k in ('core_pos','pocket_pos','tips','tip'):
        if hasattr(obs,k):
            setattr(o,k,transform(getattr(obs,k)))
    if hasattr(o,'raw'):
        from dataset import probes
        o.probe,_=probes(o,o.raw)
    return o


def canonical(obs):
    basis=frame(obs.graph,getattr(obs,'tips',getattr(obs,'tip',None)))
    local=map_obs(obs,basis.local)
    return local,basis
