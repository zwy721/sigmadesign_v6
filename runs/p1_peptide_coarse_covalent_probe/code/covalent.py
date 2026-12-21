"""Use sparse heavy-atom gathers on the existing predicted_xyz. No second denoiser call."""
from unittest.mock import patch
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from native import predicted_xyz,overlap,finite
from safety import check

def normalized(v):
    return F.normalize(v,dim=-1,eps=1.e-7)

def volume(x,ids):
    ca,n,c,cb=x[ids].unbind(1)
    return (torch.linalg.cross(normalized(n-ca),normalized(c-ca))*normalized(cb-ca)).sum(-1)

def length(x,ids):
    a,b=x[ids].unbind(1)
    return (a-b).norm(dim=-1)

def precalc(x,dev):
    ix=x.ix
    indices={k:torch.tensor(ix[k],dtype=torch.long,device=dev) for k in ['all_cuts','angle13','omega','ca']}
    ring={tuple(sorted(v)) for v in ix['ring_cuts']}
    weights=torch.tensor([2. if tuple(sorted(v)) in ring else 1. for v in ix['all_cuts']],device=dev)
    ref=torch.as_tensor(x.xyz,dtype=torch.float64)
    # Make constants once in double precision on CPU before casting for FP32 training.
    refs=[fn(ref,torch.tensor(ix[k],dtype=torch.long)).float().to(dev) for k,fn in
          [('all_cuts',length),('angle13',length),('ca',volume)]]
    check(len(indices['all_cuts'])>0 and len(indices['angle13'])>0 and len(indices['ca'])>0,'empty covalent set')
    return indices,weights,*refs

def terms(x,constants):
    ids,w,d12,d13,v0=constants
    l12=(w*(length(x,ids['all_cuts'])-d12).square()).mean()
    l13=(length(x,ids['angle13'])-d13).square().mean()
    a,b,c,d=x[ids['omega']].unbind(1)
    axis=normalized(c-b)
    normal1=normalized(torch.linalg.cross(a-b,axis))
    normal2=normalized(torch.linalg.cross(d-c,axis))
    plane=(torch.linalg.cross(normal1,normal2)*axis).sum(-1).square().mean()
    v=volume(x,ids['ca'])
    hand=((v-v0).square()+F.relu(.5*v0.abs()-v0.sign()*v).square()).mean()
    return torch.stack([l12,l13,plane,hand])

def objective(net,examples,alpha,bondi_weight,times=None,diagnose=False):
    dev=next(net.parameters()).device
    d=net.denoiser
    batch=Batch.from_data_list([x.graph.clone() for x in examples]).to(dev)
    if times is None:out=d(batch)
    else:
        with patch.object(d,'sample_time',lambda n:torch.as_tensor(times,dtype=torch.float32)):
            out=d(batch)
    losses=d.compute_losses(out)
    finite(*losses.values())
    v=d.scaled_fragmented_loss(losses,out['num_fragments'],net.hp['fragment_scaling'])
    native=(2.*v['T_score']+.5*v['R_score']).mean()
    xyz=predicted_xyz(d,batch,out)
    finite(xyz)
    b=native.new_zeros(())
    cov=native.new_zeros(4)
    count=0
    for x,q,t in zip(examples,xyz.split([len(x.graph.x) for x in examples]),out['t'].tolist(),strict=True):
        if t<=.25:
            y=q[x.P:x.P+x.N]
            b=b+overlap(y,x.graph.ref_pos[:x.P].to(dev)-x.graph.pocket_com.to(dev),x)
            if alpha or diagnose: cov=cov+terms(y,x.constants)
            count+=1
    b=b/len(examples)
    cov=cov/len(examples)
    total=native+bondi_weight*b
    if alpha: total=total+alpha*cov.sum()
    finite(total,cov)
    return total,native,b,cov,count
