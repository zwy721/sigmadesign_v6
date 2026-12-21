"""Native U1 pose terms and loss-free reverse trajectory, staged in P0 for reproducibility."""
from safety import check
import random
from unittest.mock import patch
import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Batch
from unified_model import SCALE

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

@torch.no_grad()
def trajectory(net,examples,grid=None):
    """Full 17-step unguided reverse diffusion. Outputs and validation references are in the same protein frame."""
    d=net.denoiser
    batch=Batch.from_data_list([x.graph.clone() for x in examples]).to(next(net.parameters()).device)
    pos0,T0,R0,n=d._get_initial_states(batch)
    dev=pos0.device
    T,rot=d.diffuser.sample_ref(len(T0),dev)
    times=(torch.linspace(1.,.01,18,device=dev) if grid is None else
           torch.tensor(grid['time'],dtype=torch.float32,device=dev))
    for k,(now,after) in enumerate(zip(times[:-1],times[1:])):
        pos=d._apply_transformations(pos0,batch,T0,R0,rot,T)
        batch=d._update_batch(batch,pos0,pos)
        f,idx=d._compute_forces(batch,now.expand(len(n)))
        args=d._compute_fragment_dynamics(batch=batch,R_t=rot,R0=R0,T_t=T,lig_forces=f,forces_idxs=idx)
        updates=d._predict_fragment_updates(*args)
        scores=d._compute_scores({'T_t':T,'R_t':rot},updates,now.expand(len(T)))
        finite(*scores.values())
        extra={} if grid is None else dict(noise_scale=now.new_tensor(grid['noise'][k]))
        T,rot=d.diffuser.reverse(T,rot,scores['pred_T_score'],scores['pred_R_score'],now,now-after,**extra)
        finite(T,rot)
    xyz=d._apply_transformations(pos0,batch,T0,R0,rot,T)*SCALE
    return [a[x.P:x.P+x.N].cpu()+x.graph.pocket_com for x,a in
            zip(examples,xyz.split([len(x.graph.x) for x in examples]),strict=True)]

import os
from safety import CKPT,fixed,read
def original(dev):
    # Standalone Mode-1 control, never used by B or C.
    from sigmadock.net.model import EquiformerV2
    from sigmadock.diff.denoiser import SigmaDockDenoiser
    from sigmadesign.joint.native import native_model_state,read_native_checkpoint
    import torch
    fixed(CKPT,read('CONFIG.json')['ema_sha256'])
    doc=read_native_checkpoint(CKPT)
    hp=doc['hyper_parameters']
    m=EquiformerV2(**hp['equiformer_config'])
    m.load_state_dict(native_model_state(doc,ema=True),strict=True)
    container=torch.nn.Module()
    container.denoiser=SigmaDockDenoiser(m,**dict(hp['denoiser_config'],cache_path=os.environ['SIGMADOCK_CACHE']))
    return container.to(dev).eval().requires_grad_(False)
