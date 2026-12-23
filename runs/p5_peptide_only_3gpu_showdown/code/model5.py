"""P5 uses the frozen source of U1 and registers only scalar residuals on the new copies."""
from p3core import *
from torch import nn
from types import MethodType,SimpleNamespace as NS
from unified_model import SCALE
from fit import trainable

def zero(linear):
    nn.init.zeros_(linear.weight)
    if linear.bias is not None:nn.init.zeros_(linear.bias)
    return linear

def layout(g):
    """Global fragment indices, ragged real-atom pooling and padded per-complex attention."""
    nf=g.p5_nf
    offsets=nf.cumsum(0)-nf
    flat=g.frag_idx_map+offsets[g.batch]
    real=(g.node_entity<=1)&g.mask&(g.frag_idx_map>=0)
    indices=torch.where(real)[0]
    f=flat[indices]
    counts=torch.bincount(f,minlength=len(g.p5_frag))
    K=len(counts)
    # Gather rather than a scatter max so FP32 validation has a deterministic reduction.
    cols=torch.arange(int(counts.max()),device=f.device)[None,:]
    starts=(counts.cumsum(0)-counts)[:,None]
    mask=cols<counts[:,None]
    members=indices[torch.argsort(f,stable=True)[(starts+cols).clamp_max(len(f)-1)]]
    def pool(v):
        values=v[members]
        avg=(values*mask.unsqueeze(-1)).sum(1)/counts[:,None]
        return values,avg
    centers=pool(g.pos_t)[1]*SCALE
    col=torch.arange(int(nf.max()),device=f.device)[None,:]
    valid=col<nf[:,None]
    idx=(col+offsets[:,None]).clamp_max(K-1)
    p=centers[idx]
    dist=torch.cdist(p,p,compute_mode='donot_use_mm_for_euclid_dist')
    r=g.p5_frag[:,1][idx]
    signed=(r[:,None,:]-r[:,:,None]).clamp(-16,16)+16
    return NS(pool=pool,mask=mask,idx=idx,valid=valid,dist=dist,signed=signed,desc=g.p5_frag,
              targets=(g.frag_idx_map>=0)&g.mask,flat=flat.clamp_min(0))

class PairLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.before=nn.LayerNorm(128)
        self.qkv=nn.Linear(128,384,bias=False)
        self.rel=nn.Embedding(33,4)
        self.rad=nn.Linear(24,4,bias=False)
        self.out=nn.Linear(128,128)
        self.ff=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,128))
    def forward(self,h,l,rbf):
        B,L,_=h.shape
        q,k,v=self.qkv(self.before(h)).view(B,L,3,4,32).permute(2,0,3,1,4).unbind(0)
        bias=(self.rel(l.signed)+self.rad(rbf)).permute(0,3,1,2)
        att=(q@k.transpose(-1,-2))/(32**.5)+bias
        att=att.masked_fill(~l.valid[:,None,None,:],torch.finfo(h.dtype).min)
        z=(att.softmax(-1)@v).transpose(1,2).reshape(B,L,128)
        h=h+self.out(z)
        return h+self.ff(h)

class GlobalFragmentSeqBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.merge=nn.Linear(256,128)
        self.role=nn.Embedding(4,128)
        self.position=nn.Linear(1,128,bias=False)
        self.layers=nn.ModuleList([PairLayer(),PairLayer()])
        self.register_buffer('radii',torch.linspace(0.,23.,24))
        self.finish=nn.LayerNorm(128)
        self.project=zero(nn.Linear(128,128))
    def forward(self,x,l):
        v,avg=l.pool(x)
        mx=v.masked_fill(~l.mask.unsqueeze(-1),torch.finfo(x.dtype).min).amax(1)
        h=self.merge(torch.cat((avg,mx),dim=-1))
        role,res,length=l.desc.unbind(-1)
        h=h+self.role(role)+self.position((res.float()/(length-1))[:,None])
        h=h[l.idx]
        rbf=torch.exp(-.5*(l.dist.unsqueeze(-1)-self.radii).square())
        for layer in self.layers:h=layer(h,l,rbf)
        update=self.project(self.finish(h[l.valid]))
        return update[l.flat]*l.targets[:,None]

def residual(x,value):
    x.embedding=torch.cat(((x.embedding[:,0]+value).unsqueeze(1),x.embedding[:,1:]),1)
    return x

def install(net,arm,dev):
    bb=net.backbone
    d=net.denoiser
    enc=bb.distance_encoders['inter_complex']
    check(float(SCALE)==2.7 and d.cutoff_complex_interactions==4. and
          abs(float(enc.cutoff_fn.r_max)-4./2.7)<1e-6,'U1 cutoff scaling')
    check(d.cutoff_fragment_interactions==-1 and not bb.ligand_ligand_interactions,'unexpected inter')
    if arm==ARMS[0]:return
    bb.p5_global=nn.ModuleList([GlobalFragmentSeqBlock(),GlobalFragmentSeqBlock()]).to(dev)
    if arm==ARMS[2]:
        bb.p5_phys=zero(nn.Linear(10,128,bias=False)).to(dev)
        d.cutoff_complex_interactions=6.
        enc.cutoff_fn.r_max.fill_(6./SCALE)
        # The Bessel frequencies and their normalization stay pretrained. Only the polynomial envelope changes.
        base=bb.compute_node_embedding
        def nodes(self,g,t):
            return residual(base(g,t),self.p5_phys(g.p5_phys))
        bb.compute_node_embedding=MethodType(nodes,bb)
    def run_at(i):
        def inject(module,args,x):
            return residual(x,bb.p5_global[i](x.embedding[:,0],bb.p5_layout))
        return inject
    def begin(m,args):m.p5_layout=layout(args[0])
    def clear(m,args,out):m.p5_layout=None
    bb.register_forward_pre_hook(begin)
    bb.register_forward_hook(clear,always_call=True)
    for i,j in enumerate((1,3)):bb.blocks[j].register_forward_hook(run_at(i))

def init(dev,arm):
    seed_everything(SEED5)
    net=network(dev)
    trainable(net)
    seed_everything(SEED5+1)
    install(net,arm,dev)
    net.eval()
    check(all(p.requires_grad==n.startswith('denoiser.model.') for n,p in net.named_parameters()),'training scope')
    return net
