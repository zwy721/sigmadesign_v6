"""SigmaDock EMA plus chain and IPA residuals. All vectors are in Cartesian order."""
from data6 import *
from unified_model import Backbone,UnifiedModel,SigmaDockDenoiser,read_native_checkpoint,native_model_state,SCALE
from torch import nn
from torch.nn import functional as F
from types import MethodType
from native import seed_everything,finite,trajectory,predicted_xyz
BONDI=.986363250

def unit(x):return F.normalize(x,dim=-1,eps=1e-7)
def gsframe(bb):
    N,A,C=bb.unbind(-2)
    x=unit(C-A)
    y=unit(N-A-((N-A)*x).sum(-1,keepdim=True)*x)
    return torch.stack([x,y,torch.linalg.cross(x,y)],-1),A

def oxygen(z,geom):
    idx,edges,cyc=geom
    N,A,C=z[idx],z[idx+1],z[idx+2]
    u=unit(A-C)
    v=u+unit(N.roll(-1,0)-C)
    y=unit(N-A-((N-A)*u).sum(-1,keepdim=True)*u)
    # At psi=180 the next N is trans to N_i, and O is cis to it.
    fallback=math.cos(math.radians(120.8))*u+math.sin(math.radians(120.8))*y
    direction=torch.where(v.norm(dim=1,keepdim=True)<1e-4,fallback,-unit(v))
    if not cyc:direction=torch.cat([direction[:-1],fallback[-1:]])
    return torch.cat([z,C+1.231*direction])

def terms(z,geom):
    idx,edges,_=geom
    i,j=idx[edges.T]
    a,b,c,d=z[i+1],z[i+2],z[j],z[j+1]
    def loss(x,y,t):return ((x-y).norm(dim=-1)-t).square().mean()
    axis=unit(c-b)
    n=unit(torch.linalg.cross(a-b,axis));m=unit(torch.linalg.cross(d-c,axis))
    return torch.stack([loss(b,c,1.329),.5*(loss(a,c,2.426)+loss(b,d,2.435)),
        (torch.linalg.cross(n,m)*axis).sum(-1).square().mean(),F.relu(2.8-(a-d).norm(dim=-1)).square().mean()])

def overlap(z,p,x):
    z=oxygen(z,x.geom)
    def penalty(y,r):
        d=torch.cdist(z,y,compute_mode='donot_use_mm_for_euclid_dist')
        return F.relu(.85*(x.rl[:,None]+r)-d).square()
    return (penalty(p,x.rp).sum()+penalty(z,x.rl)[x.hop].sum())/len(z)

def zero(m):
    nn.init.zeros_(m.weight)
    if getattr(m,'bias',None) is not None:nn.init.zeros_(m.bias)
    return m

def local(r,v):return (r.transpose(-1,-2)@v.unsqueeze(-1)).squeeze(-1)

def layout(g):
    nf,nr=g.p6_nf,g.p6_nr
    A=int(nf.max());B=int(nr.max())
    def padded(n,size):
        col=torch.arange(size,device=n.device)[None]
        return (n.cumsum(0)[:,None]-n[:,None]+col).clamp_max(n.sum()-1),col<n[:,None]
    i,ok=padded(nf,A);p,keep=padded(nr,B)
    atoms=g.p6_bb_index.T;rec=g.p6_rec_index.T
    xyz=g.pos_t*SCALE
    pep=xyz[atoms][i]
    bb=torch.cat([pep,xyz[rec][p]],1)
    r,t=gsframe(bb)
    ri=r[:,:A,None];rk=r[:,None]
    dt=t[:,None]-t[:,:A,None]
    N,_,C=bb.unbind(2)
    jump=N[:,None]-C[:,:A,None]
    rev=C[:,None]-N[:,:A,None]
    rel=torch.arange(A,device=i.device)
    delta=(rel[None]-rel[:,None]).clamp(-16,16)+16
    start=(nf.square().cumsum(0)-nf.square())[:,None,None]
    ix=start+rel[None,:,None]*nf[:,None,None]+rel[None,None,:]
    topo=g.p6_topo[ix.clamp_max(len(g.p6_topo)-1)]*(ok[:,:,None]&ok[:,None,:])[...,None]
    chain=torch.cat([local(ri,jump)[:,:,:A],local(rk,-jump)[:,:,:A],local(ri,rev)[:,:,:A],
        local(rk,-rev)[:,:,:A],topo],-1)
    d=dt.norm(dim=-1,keepdim=True)
    pair=torch.cat([local(ri,dt),local(rk,-dt),(ri.transpose(-1,-2)@rk).flatten(-2),
        local(ri,jump),F.pad(topo,(0,0,0,B)),torch.exp(-.5*(d-torch.arange(24,device=i.device)).square())],-1)
    nodes=torch.where(g.p6_role>=0)[0]
    fid=g.frag_idx_map[nodes]+(nf.cumsum(0)-nf)[g.batch[nodes]]
    return NS(i=i,p=p,A=A,B=B,ok=ok,keep=torch.cat([ok,keep],1),atoms=atoms,rec=rec,r=r,t=t,chain=chain,
        adj=topo.any(-1),pair=pair,delta=delta,nodes=nodes,fid=fid,role=g.p6_role[nodes],size=len(g.x))

class IPA(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv=nn.Linear(128,384,bias=False)
        self.points=nn.Linear(128,3*4*4*3)
        self.gamma=nn.Parameter(torch.full((4,),.54132485))
        self.rel=nn.Embedding(34,4)
        self.bias=nn.Linear(47,4,bias=False)
        self.out=nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.LayerNorm(128))
    def forward(self,h,l):
        b,m,_=h.shape
        a=l.A
        q,k,v=self.qkv(h).view(b,m,3,4,32).permute(2,0,3,1,4).unbind()
        pts=self.points(h).reshape(b,m,48,3)@l.r.transpose(-1,-2)+l.t[:,:,None]
        u,w,y=pts.view(b,m,3,4,4,3).permute(2,0,3,1,4,5).unbind()
        dist=(u[:,:,:a,None]-w[:,:,None]).square().sum((-1,-2))
        bias=self.bias(l.pair)+self.rel(F.pad(l.delta,(0,l.B),value=33))
        logit=(q[:,:,:a]@k.transpose(-1,-2))/math.sqrt(32)+bias.permute(0,3,1,2)
        logit-=.5*F.softplus(self.gamma)[None,:,None,None]*dist/math.sqrt(18.)
        att=(logit/math.sqrt(3)).masked_fill(~l.keep[:,None,None],-torch.inf).softmax(-1)
        points=(att@y.flatten(-2)).transpose(1,2).reshape(b,a,16,3)
        xyz=(points-l.t[:,:a,None])@l.r[:,:a]
        return self.out(torch.cat([(att@v).transpose(1,2).reshape(b,a,128),xyz.flatten(-2),xyz.norm(dim=-1)],-1))

class Update(nn.Module):
    def __init__(self,ipa):
        super().__init__()
        self.norm=nn.LayerNorm(128)
        self.msg=nn.Sequential(nn.Linear(273,128),nn.SiLU(),nn.Linear(128,128))
        if ipa:self.ipa=nn.ModuleList([IPA(),IPA()])
        self.role=nn.Embedding(4,128)
        self.mix=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.LayerNorm(128))
        self.scalar=zero(nn.Linear(128,128))
        self.force=zero(nn.Linear(128,3))
    def forward(self,h,l):
        h=self.norm(h)
        a=h[l.atoms].mean(1)[l.i]
        src=a[:,:,None].expand(-1,-1,l.A,-1)
        v=self.msg(torch.cat([src,src.transpose(1,2),l.chain],-1))
        z=(v*l.adj[...,None]).sum(2)/l.adj.sum(2,keepdim=True).clamp_min(1)
        if hasattr(self,'ipa'):
            pocket=h[l.rec].mean(1)[l.p]
            for layer in self.ipa:z=z+layer(torch.cat([a+z,pocket],1),l)
        state=self.mix(torch.cat([z[l.ok][l.fid],h[l.nodes]+self.role(l.role)],-1))
        vec=(l.r[:,:l.A][l.ok][l.fid]@self.force(state).unsqueeze(-1)).squeeze(-1)
        def spread(x):return x.new_zeros(l.size,x.shape[-1]).index_copy(0,l.nodes,x)
        return spread(self.scalar(state)),spread(vec)

class LoRA(nn.Module):
    def __init__(self,m):
        super().__init__()
        self.A=nn.Linear(m.in_features,16,bias=False)
        self.B=zero(nn.Linear(16,m.out_features,bias=False))
    def forward(self,m,args,out):return out+2.*self.B(self.A(args[0]))

def residual(x,h):
    x.embedding=torch.cat([(x.embedding[:,0]+h)[:,None],x.embedding[:,1:]],1)
    return x

def install(bb,arm,dev):
    if arm==ARMS[2]:
        paths=[(n,m) for n,m in bb.named_modules() if n.startswith('blocks.') and
               isinstance(m,nn.Linear) and n.endswith(('fc_m0','gating_linear'))]
        check(len(paths)>=len(bb.blocks),'LoRA projections')
        bb.p6_lora=nn.ModuleList([LoRA(m) for _,m in paths]).to(dev)
        for (_,m),layer in zip(paths,bb.p6_lora):m.register_forward_hook(layer)
    bb.p6_aa=zero(nn.Embedding(21,128)).to(dev)
    bb.p6_updates=nn.ModuleList([Update(arm!=ARMS[0]) for _ in range(3)]).to(dev)
    base=bb.compute_node_embedding
    def nodes(self,g,t):return residual(base(g,t),self.p6_aa(g.p6_aa))
    bb.compute_node_embedding=MethodType(nodes,bb)
    def begin(m,args):
        m.layout6=layout(args[0]);m.extra6=[]
    def inject(j):
        def run(m,args,x):
            s,f=bb.p6_updates[j](x.embedding[:,0],bb.layout6)
            bb.extra6.append(f)
            return residual(x,s)
        return run
    def finish(m,args,y):
        m.layout6=None
        if y is None:m.extra6=[];return
        v=sum(m.extra6);m.extra6=[]
        return (y[0]+v,y[1]) if isinstance(y,tuple) else y+v
    bb.register_forward_pre_hook(begin)
    for j,k in enumerate([1,3,len(bb.blocks)-1]):bb.blocks[k].register_forward_hook(inject(j))
    bb.register_forward_hook(finish,always_call=True)

# Only training calls this branch with targets. Inference uses centered global constants, R=I.
def initial(b):
    nf=b.p6_nf
    off=(nf.cumsum(0)-nf)[b.batch]
    keep=b.frag_idx_map>=0
    f=(off+b.frag_idx_map)[keep]
    pos=b.ref_pos/SCALE
    center=pos[b.node_entity==3]
    if hasattr(b,'target_T'):
        t,r=b.target_T/SCALE,b.target_R
        pos[keep]=(r[f]@(pos[keep]-center[f]).unsqueeze(-1)).squeeze(-1)+t[f]
    else:
        t=center;r=torch.eye(3,device=t.device).expand(len(t),3,3)
    return pos,t,r,nf

def inertia(pos,batch):
    # All frames contain at least three non-collinear atoms, so no eigenvalue needs clamping.
    idx=batch.p6_bb_index.T
    fourth=idx[:,2]+1
    mask=batch.p6_role[fourth]==3
    pts=pos[torch.cat([idx,fourth[:,None]],1)]
    w=torch.ones_like(pts[:,:,0]);w[:,3]=mask
    mass=w.sum(1)
    v=(pts-(pts*w[:,:,None]).sum(1,keepdim=True)/mass[:,None,None])*w[:,:,None]
    mat=v.transpose(1,2)@v
    return mass,v.square().sum((1,2))[:,None,None]*torch.eye(3,device=v.device)-mat

class Net(nn.Module):
    inputs=UnifiedModel.inputs
    production=UnifiedModel.production
    backbone=UnifiedModel.backbone
    forward=UnifiedModel.forward

def network(dev):
    fixed(CKPT,SIGMA_SHA)
    doc=read_native_checkpoint(CKPT)
    hp=doc['hyper_parameters']
    bb=Backbone(**hp['equiformer_config'])
    bb.load_state_dict(native_model_state(doc,ema=True),strict=True)
    net=Net();net.hp=hp
    d=net.denoiser=SigmaDockDenoiser(bb,**dict(hp['denoiser_config'],cache_path=os.environ['SIGMADOCK_CACHE']))
    d._get_initial_states=initial
    d.get_fragment_mass_inertia=inertia
    net.to(dev).eval().requires_grad_(False)
    d.diffuser._so3_diffuser.set_device(dev)
    check(len(list(bb.parameters()))==948 and float(SCALE)==2.7 and d.cutoff_complex_interactions==4
        and d.cutoff_complex_virtual==15 and d.cutoff_fragment_interactions==-1 and not bb.ligand_ligand_interactions,'native model')
    check([hp[k] for k in ('fragment_scaling','trans_score_weight','rot_score_weight')]==[1.,2.,.5],'native loss')
    return net

def init(dev,arm):
    seed_everything(SEED5)
    net=network(dev)
    bb=net.backbone
    static=read(I/'CONFIG.json')['calibration']['by_mode']['B']['structural']['names']
    net.unreachable={}
    for k,p in bb.named_parameters():
        if k in static:net.unreachable[k]=static[k]
        elif re.search(r'ligand_(dummy|anchor|torsional)|fragment_triangulation|rad_func[.][345][.]',k):
            net.unreachable[k]='absent node or edge type in dummy-free graph'
        elif arm!=ARMS[2]:p.requires_grad_(True)
    seed_everything(SEED5+1)
    install(bb,arm,dev)
    return net.eval()
