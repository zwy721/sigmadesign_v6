"""Keep the native U1 path intact. Evaluate type 10 using the same equivariant operators
and the same node states at each layer, with its own incoming softmax denominator."""
from types import MethodType
import torch
from sigmadock.net.encoder import RadialEmbeddingBlock
from sigmadock.net.edge_rot_mat import init_edge_rot_mat
from safety import *
from sigmadock.oracle import HPARAMS
from sigmadock.diff.denoiser import SigmaDockDenoiser
EDGE,NAME,CUTOFF,SCALE=10,'inter_fragments',5.,2.7
check(HPARAMS.get_edge_idx(NAME)==10 and HPARAMS.get_edge_idx('ligand_torsional_bond')==3
    and HPARAMS.get_edge_idx('ligand_bonds')==0 and HPARAMS.general.dimensional_scale==SCALE
    and HPARAMS.get_edge_spec(NAME).r_max==4.,'native edge specification')
def local(self,pos,batch,cutoff_fragments,**kw):
    # Only the backbone builds spatial edges. Preserve the original base order.
    check(abs(cutoff_fragments-CUTOFF/SCALE)<1e-6,'cutoff')
    return SigmaDockDenoiser.get_local_graph(pos,batch,cutoff_fragments=-1.,**kw)

@torch.no_grad()
def pairs(batch):
    ids=torch.where((batch.node_entity<=1)&batch.mask&(batch.x[:,0]>1))[0]
    g=batch.batch[ids]
    f=batch.frag_idx_map[ids]
    xyz=batch.pos_t[ids]
    d=torch.cdist(xyz,xyz,compute_mode='donot_use_mm_for_euclid_dist')
    keep=(g[:,None]==g[None,:])&(f[:,None]!=f[None,:])&(d<=CUTOFF/SCALE)
    loc=torch.full_like(batch.node_entity,-1,dtype=torch.long)
    loc[ids]=torch.arange(len(ids),device=ids.device)
    typ=batch.edge_entity
    i,j=loc[batch.edge_index[:,(typ==0)|(typ==3)]]
    good=(i>=0)&(j>=0)
    i,j=i[good],j[good]
    keep[i,j]=False
    keep[j,i]=False
    return ids[torch.stack(torch.where(keep))]
def subtract_m0(module,args,out):
    return out-module.bias if module.bias is not None else out

class InterResidual:
    def __init__(self,bb):
        self.rot=bb.SO3_rotation
        self.n=0
        self.total=0
        self.max_n=0
        self.calls=0
        self.max_residual=None
        bb.register_forward_pre_hook(self.split)
        bb.edge_degree_embedding.register_forward_hook(self.add)
        for ga in [*[q.ga for q in bb.blocks],bb.force_block]:
            ga.register_forward_hook(self.add)
    def split(self,bb,args):
        batch=args[0]
        typ=batch.edge_entity
        sel=typ==EDGE
        self.ix=pairs(batch)
        self.ee=typ.new_full((self.ix.size(1),),EDGE)
        self.n=len(self.ee)
        self.max_n=max(self.max_n,self.n)
        self.total+=self.n
        self.calls+=1
        # _prune_local_edges drops the previous step on each reverse step.
        # Keep type 10 out of the pretrained softmax, random axes and dropout streams.
        batch.edge_index=batch.edge_index[:,~sel]
        batch.edge_attr=batch.edge_attr[~sel]
        batch.edge_entity=typ[~sel]
        if not self.n:
            self.emb=None
            return
        a,b=self.ix
        vectors=batch.pos_t[a]-batch.pos_t[b]
        self.emb=bb.distance_encoders[NAME](vectors.norm(dim=-1))
        with torch.random.fork_rng(devices=[self.ix.device.index]):
            # Consume a separate offset for new Wigner axes.
            torch.rand(1,device=vectors.device)
            mat=init_edge_rot_mat(vectors)
            self.extra=[]
            for rot in self.rot:
                rot.set_wigner(mat)
                self.extra.append((rot.wigner,rot.wigner_inv))
    def add(self,module,args,base):
        if not self.n:return base
        # base is the output on edges 0-9. All modules share the same Wigner objects.
        old=[(r.wigner,r.wigner_inv) for r in self.rot]
        ga=hasattr(module,'so2_conv_1')
        hooks=[]
        try:
            for r,(w,wi) in zip(self.rot,self.extra,strict=True):r.wigner,r.wigner_inv=w,wi
            if ga:
                for op in (module.so2_conv_1,module.so2_conv_2):
                    hooks.append(op.fc_m0.register_forward_hook(subtract_m0))
            # Direct forward avoids recursively invoking this hook. Native per-destination
            # softmax runs separately for the new neighbors. No second node/FFN path.
            with torch.random.fork_rng(devices=[self.ix.device.index]):
                if module.training and ga:torch.rand(1,device=self.ix.device)
                y=module.forward(args[0],self.emb,self.ix,self.ee).embedding
            if ga:
                # SO3_LinearV2 adds a shared bias on l=0. Apply it only once, on the base path.
                y=torch.cat([y[:,:1]-module.proj.bias[None,None,:],y[:,1:]],dim=1)
            if self.max_residual is not None:
                self.max_residual.append(y.detach().abs().amax())
            base.embedding=base.embedding+y
            return base
        finally:
            for h in hooks:h.remove()
            for r,(w,wi) in zip(self.rot,old,strict=True):r.wigner,r.wigner_inv=w,wi

def enable(net):
    bb=net.backbone
    d=net.denoiser
    check(not bb.ligand_ligand_interactions and d.cutoff_fragment_interactions==-1
        and d.cutoff_complex_interactions==4 and not bb.use_edge_mixer and NAME not in bb.distance_encoders,'U1 drift')
    params=dict(bb.named_parameters())
    names=sorted(k for k in params if '.rad_func.10.' in k)
    check(len(params)==949 and len(names)==40 and set(names)=={k for k in params if '.rad_func.10.' in k},'dormant weights')
    outputs=[k for k in names if k.endswith('.net.6.weight')]
    check(len(outputs)==8,'type 10 projections')
    with torch.no_grad():
        for k in outputs:params[k].zero_()
    d.cutoff_fragment_interactions=CUTOFF
    d.get_local_graph=MethodType(local,d)
    bb.ligand_ligand_interactions=True
    bb.distance_encoders[NAME]=RadialEmbeddingBlock(r_max=CUTOFF/SCALE,
        num_bessel=bb.distance_expansion_dim+bb.edge_channels,
        num_polynomial_cutoff=bb.num_polynomial_cutoff,radial_type=bb.radial_cutoff_function).to(next(bb.parameters()).device)
    bb.inter=InterResidual(bb)
    net.requires_grad_(False)
    train={}
    for k,p in net.named_parameters():
        if '.rad_func.10.' in k or k.endswith('distance_encoders.inter_fragments.bessel_fn.bessel_weights'):
            train[k]=p.requires_grad_(True)
    check(len(train)==41 and all(not params[k].count_nonzero() for k in outputs),'target set')
    return train
