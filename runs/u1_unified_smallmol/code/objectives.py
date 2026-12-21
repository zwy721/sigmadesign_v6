"""Native pose objective, differentiable 1-step repulsion and four supervised tasks."""
from safety import check
import random
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from dataset import protein
from unified_model import SCALE, M, link_loss

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed%2**32)
    torch.manual_seed(seed)

def finite(*xs):
    check(all(bool(torch.isfinite(x).all()) for x in xs),'NaN/Inf in tensor')

def predicted_xyz(d, batch, out):
    # The upstream application helper is @no_grad, so implement just this
    # rigid transform in autograd. Native T0_hat/R0_hat keep their graphs.
    f = d.get_flat_fragment_index(batch)
    rel = out['pos_0'] - out['T_0'][f]
    dr = out['R_0_hat'] @ out['R_0'].transpose(-1,-2)
    return ((dr[f] @ rel.unsqueeze(-1)).squeeze(-1) + out['T_0_hat'][f])*SCALE

def overlap(x, protein_xyz, ex):
    rl, rp = ex.rl.to(x), ex.rp.to(x)
    inter = .9 * (rl[:,None]+rp) - torch.cdist(x,protein_xyz,compute_mode='donot_use_mm_for_euclid_dist')
    intra = .9 * (rl[:,None]+rl) - torch.cdist(x,x,compute_mode='donot_use_mm_for_euclid_dist')
    return (F.relu(inter).square().sum()+F.relu(intra[ex.hop.to(x.device)]).square().sum())/len(x)

def pose(net, examples, times=None):
    dev = next(net.parameters()).device
    d = net.denoiser
    batch = Batch.from_data_list([x.graph.clone() for x in examples]).to(dev)
    if times is None:
        out = d(batch)
    else:
        with patch.object(d,'sample_time',lambda n: torch.as_tensor(times,dtype=torch.float32)):
            out = d(batch)
    losses = d.compute_losses(out)
    finite(*losses.values())
    mol = d.scaled_fragmented_loss(losses,out['num_fragments'],net.hp['fragment_scaling'])
    native = (net.hp['trans_score_weight']*mol['T_score']+net.hp['rot_score_weight']*mol['R_score']).mean()
    xyz = predicted_xyz(d,batch,out)
    finite(xyz)
    penalties = []
    for x,coords,t in zip(examples,xyz.split([len(x.graph.x) for x in examples]),out['t'].tolist(),strict=True):
        if t <= .25:
            pc = x.graph.pocket_com.to(dev)
            penalties.append(overlap(coords[x.P:x.P+x.N],x.graph.ref_pos[:x.P].to(dev)-pc,x))
    bondi = sum(penalties,native.new_zeros(()))/len(examples)
    finite(native,bondi)
    return native,bondi

def noisy(net, x, t):
    dev=next(net.parameters()).device
    ts=torch.full((x['n'],),float(t),device=dev,dtype=torch.float32)
    out=net.denoiser.diffuser.forward_marginal(torch.as_tensor(x['T0'],device=dev)/SCALE,
                                               torch.as_tensor(x['R0'],device=dev),ts)
    finite(*out.values())
    return out['R_t'].float().cpu(),out['T_t'].float().cpu()*SCALE,torch.tensor(float(t))

def linker_task(net,src,records,rng):
    obs,edges=zip(*(src.linker(x,*noisy(net,x,rng.uniform(.01,1))) for x in records))
    obs,_,h=net.production(obs)
    pred=net.linker_head(obs,h,edges)
    return link_loss(pred,obs,edges)

def editor_task(net,src,rows,kinds,rng,part,details=False):
    batch=[]
    for r,k in zip(rows,kinds,strict=True):
        for _ in range(128):
            x=src.record(r)
            pair=src.editor(x,*noisy(net,x,rng.uniform(.005,.08)),k,rng)
            if pair is not None:
                batch.append(pair)
                break
            r=src.rows[part][rng.integers(len(src.rows[part]))]
        else:
            raise RuntimeError('unfillable corruption draw')
    obs,v=zip(*batch)
    _,h=net.encode(obs)
    c,e=net.editor_head(h,v)
    y=torch.tensor([a for row in v for a in row.y],device=c.device)
    t=torch.tensor([a for row in v for a in row.target],device=c.device)
    check((e.gather(1,t[:,None])>-1e8).all().item(),'target degree illegal')
    wc=torch.where(y>0,1.,.15)
    we=torch.where(y>0,1.,.25)
    loss=(F.cross_entropy(c,y,reduction='none')*wc).sum()/wc.sum()
    loss+=(F.cross_entropy(e,t,reduction='none')*we).sum()/we.sum()
    if details:
        return loss,torch.stack([1-c.softmax(1)[:,0],(y>0).float()],1).cpu().tolist()
    return loss

def deco_task(net,src,rows,rng):
    obs=[src.deco(r,rng) for r in rows]
    obs,_,h=net.production(obs)
    return net.deco_head.loss(net.deco_head(h,obs),obs)

def bag_task(net,src,rows,rng):
    obs=[protein(src.pocket(r['pocket'])['graph'],.04 if net.training else 0.) for r in rows]
    with torch.no_grad():
        _,h=net.encode(obs)
    bags=[sorted((src.ids[k] for k in src.record(r)['keys']),key=lambda c:src.arr['rank'][c]) for r in rows]
    drop=(rng.random(len(rows))<.10) if net.training else None
    logits=net.bag_head(h,bags,drop)
    losses=[]
    for r,bag,z in zip(rows,bags,logits,strict=True):
        labels=torch.tensor(bag+[M],device=z.device)
        ce=F.cross_entropy(z[:len(labels)],labels,label_smoothing=.05)
        losses.append(ce*min(1.,10/src.weights[r['scaffold']]) if net.training else ce)
    return torch.stack(losses).mean()

def norm(gs):
    vals=[torch.linalg.vector_norm(g.detach()) for g in gs if g is not None]
    if not vals:
        return 0.
    n=torch.linalg.vector_norm(torch.stack(vals))
    finite(n)
    return n.item()

def gradient_report(net):
    groups={'backbone':net.backbone.blocks, 'pose':net.backbone.force_block,
            'linker':net.linker_head,'editor':net.editor_head,'deco':net.deco_head,'bag':net.bag_head}
    result={k:norm(p.grad for p in m.parameters()) for k,m in groups.items()}
    check(all(x>0 for x in result.values()),'zero gradients '+str(result))
    norm(p.grad for p in net.parameters())
    return result
