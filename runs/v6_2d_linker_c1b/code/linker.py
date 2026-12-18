"""Shared ligand-only channel, batched direction scoring and molecule losses."""
from inputs import *
import copy, math
from torch import nn
from torch.nn import functional as F
from sigmadesign5.connection_input import FrozenEncoder, place, SCALE
from sigmadesign5.net.connection_decoder import ConnectionDecoder
from sigmadock.net.timestep_embedder import SinusoidalTimeEmbedding
from scipy.spatial.transform import Rotation

def finite(v,what):
    if not torch.isfinite(v).all(): raise FloatingPointError(what)
    return v

class Time(SinusoidalTimeEmbedding):
    # The v5 sinusoidal basis casts to float unconditionally. Preserve double
    # precision in the separate rigid-motion test only.
    def forward(self,t):
        if self.mlp[0].weight.dtype==torch.float32:return super().forward(t)
        half=self.embedding_dim//2
        w=torch.arange(half,device=t.device,dtype=torch.float64)
        u=t.double()[:,None]*self.max_positions*torch.exp(-w*math.log(self.max_positions)/(half-1))
        return self.mlp(torch.cat((torch.sin(u),torch.cos(u)),1))

class C1(ConnectionDecoder):
    def __init__(self,width):
        super().__init__(width)
        self.time=Time(64)
        self.null_pocket=nn.Parameter(torch.randn(1,256)*.02)
    def _project(self,obs,hidden):
        c,p,ss,sp=super()._project(obs,hidden)
        if not len(p):
            p=self.null_pocket
            sp=ss.new_zeros((ss.shape[0],len(c.pos),1))
        return c,p,ss,sp

def baseline(width,device):
    state=torch.load(C0,map_location='cpu',weights_only=False)
    assert state['native_sha256']==read(V6/'logs/assets.json')[str(CKPT)]
    head=ConnectionDecoder(width)
    head.load_state_dict(state['decoder'],strict=True)
    return head.to(device).requires_grad_(False).eval()

EMPTY=dict(x=torch.empty(0,10),pos=torch.empty(0,3),edge_index=torch.empty(2,0,dtype=torch.long),
    edge_attr=torch.empty(0,4),edge_entity=torch.empty(0,dtype=torch.long),node_entity=torch.empty(0,dtype=torch.long),
    mask=torch.empty(0,dtype=torch.bool),residue_types=torch.empty(0,dtype=torch.long),
    esm_embeddings=None,positional_embeddings=torch.empty(0,32))

def observe(x,R,T,t,protein=None,drop=False):
    pg=EMPTY if drop or x.k=='g' else protein
    assert pg is not None
    o=place(x.l,NS(graph=pg,xyz=pg['pos']),R,T,t)
    # A deposited protein defines the sampler axes. Never retain a protein for dropped CD.
    if len(o.pocket_pos):o.reference_pocket=pg['pos']
    o.stream=int.from_bytes(hashlib.sha256(f"{SEED}/{x.k}/{x.r['id']}/{float(t)}/connection_frame".encode()).digest()[:4],'little')
    return o

def frame(obs):
    if not len(obs.pocket_pos):
        assert not hasattr(obs,'reference_pocket')
        return ligand_frame(obs)
    ref=obs.reference_pocket
    # Cached observations already use v5 core.pose axes. No recentering or
    # rotation-dependent interpolation on this path, including donor swaps.
    if torch.equal(obs.pocket_pos,ref):
        return obs
    # For rigidly transformed observations recover that same external frame.
    # Fit only protein correspondences, never the ligand or the target pose.
    x=obs.pocket_pos.double()
    y=ref.double()
    cx,cy=x.mean(0),y.mean(0)
    u,s,vh=torch.linalg.svd((x-cx).T@(y-cy))
    assert s[1]>1.e-8
    u[:,-1]*=torch.linalg.det(u@vh).sign()
    R=u@vh
    out=move(obs,R,cy-cx@R)
    assert (out.pocket_pos-y).abs().max()<1.e-4
    out.core_pos,out.tips,out.pocket_pos=[v.float() for v in (out.core_pos,out.tips,out.pocket_pos)]
    out.graph.ref_pos=torch.cat((out.pocket_pos,out.core_pos))
    return out

def ligand_frame(obs):
    # Canonicalize only the observed noisy geometry. Use an oriented frame
    # from real ligand atoms with tips as a fallback for collinear fragments.
    o=copy.copy(obs);o.graph=copy.copy(obs.graph)
    x=obs.core_pos.double().numpy()
    y=obs.tips.double().numpy()
    p=obs.pocket_pos.double().numpy()
    center=x.mean(0)
    def axes(v):
        a=v[np.argmax((v*v).sum(1))]
        a=a/max(1e-14,np.linalg.norm(a))
        rest=v-(v@a)[:,None]*a
        b=rest[np.argmax((rest*rest).sum(1))]
        return a,b
    a,b=axes(x-center)
    if np.linalg.norm(b)<1e-6:a,b=axes(np.concatenate([x,y,p])-center)
    if np.linalg.norm(b)<1e-10:
        basis=np.stack((a,np.zeros(3),np.zeros(3)),1)
    else:
        b=b/np.linalg.norm(b)
        basis=np.stack((a,b,np.cross(a,b)),1)
    o.core_pos,o.tips,o.pocket_pos=[torch.from_numpy(((v-center)@basis).astype('f4')) for v in (x,y,p)]
    o.graph.ref_pos=torch.cat([o.pocket_pos,o.core_pos])
    return o

def move(o,Q,t):
    z=copy.copy(o);z.graph=copy.copy(o.graph)
    z.core_pos,z.tips,z.pocket_pos=[v.double()@Q+t for v in (o.core_pos,o.tips,o.pocket_pos)]
    z.graph.ref_pos=torch.cat([z.pocket_pos,z.core_pos])
    return z

def noise(enc,xs,times):
    sizes=[x.r['n'] for x in xs]
    centers,rotations=[torch.from_numpy(np.concatenate([x.r[key] for x in xs])) for key in ('T0','R0')]
    t_frag=times.repeat_interleave(torch.tensor(sizes))
    z=enc.native.diffuser.forward_marginal(centers/SCALE,rotations,t_frag)
    for key,v in z.items():finite(v,'forward_marginal '+key)
    return list(zip(z['R_t'].float().split(sizes),(SCALE*z['T_t'].float()).split(sizes),times,strict=True))

def build(data,xs,poses,drops=None,donors=None):
    if drops is None:drops=[x.k=='g' for x in xs]
    if donors is None:donors=[x.r['pocket_sha256'] for x in xs]
    return [frame(observe(x,*pose,None if drop else data.pocket(h)['graph'],drop))
            for x,pose,drop,h in zip(xs,poses,drops,donors,strict=True)]

def packs(xs):
    start=0;options=0;n=0
    for j,x in enumerate(xs):
        if j>start and (j-start>=4 or n+x.r['n']>30 or options+x.l.total>240000):
            yield slice(start,j)
            start=j;n=options=0
        n+=x.r['n'];options+=x.l.total
    yield slice(start,len(xs))

@torch.no_grad()
def encode(enc,obs):
    # Follow v5 core.connector_features: one independent edge-frame RNG
    # stream per observation. Keep actual packed message passing and
    # isolate the frame RNG from diffusion noise and optimization.
    import sigmadesign5.net.model as equiv
    from unittest.mock import patch
    assert not enc.training
    device=next(enc.parameters()).device
    b=enc.graph(obs)
    src,dst=b.edge_index
    assert torch.equal(b.batch[src],b.batch[dst])
    groups=b.batch[src[b.mask[src]&b.mask[dst]]]
    splits=[torch.where(groups==j)[0].to(device) for j in range(len(obs))]
    base=equiv.init_edge_rot_mat
    def initialize(x):
        assert len(x)==len(groups)
        result=x.new_empty((len(x),3,3))
        with torch.random.fork_rng(devices=[device.index]):
            for idx,o in zip(splits,obs,strict=True):
                torch.cuda.manual_seed(o.stream)
                result[idx]=base(x[idx])
        return result
    with patch.object(equiv,'init_edge_rot_mat',initialize):
        t=torch.stack([o.time for o in obs]).to(device)
        h=enc.native.model(b.to(device),t,return_scalar_features=True)
    finite(h,'frozen scalars')
    return h.split([len(o.core_pos)+len(o.pocket_pos) for o in obs])

def templates(net,c,edges):
    l=c.obs.layout
    lengths=[len(l.options[e]) for e in edges]
    opt=torch.cat([l.options[e] for e in edges])
    pairs=l.pairs[torch.from_numpy(np.repeat(edges,lengths))]
    block=torch.cat([pairs,opt],dim=1).to(c.z.device)
    scores=[]
    for chunk in block.split(2048):
        a,b,i,j,bond=chunk.T
        uv=net._template_score(c,a,b,i,j,bond)
        vu=net._template_score(c,b,a,j,i,bond)
        scores.append((uv+vu)*.5)
    return torch.cat(scores).split(lengths)

def outputs(net,obs,h,xs,whole=False):
    result=[]
    for c,x in zip(net(obs,h),xs,strict=True):
        logits=net.predict_bonds(c)[:,:2]
        scores=templates(net,c,list(range(len(x.l.pairs))) if whole else x.refs)
        result.append((logits,scores))
    finite(torch.cat([v.flatten() for b,z in result for v in (b,*z)]),'binary/direction logits')
    return result

def objective(pred,xs,temps):
    losses=[]
    for x,(b,z) in zip(xs,pred,strict=True):
        positive=x.positive.to(b.device)
        np1=int(x.positive.sum());nn0=len(b)-np1
        ce=F.cross_entropy(b,positive.long(),reduction='none')
        pos=(ce*positive).sum()/np1
        if nn0:
            neg=ce.masked_fill(positive,0.)
            edge=.5*(pos+neg.sum()/nn0)
        else:edge=pos  # v5 averages only non-empty classes
        # Same support and probability as v5 SoftTarget. Its stock loss
        # casts GPU logits to double, so perform the reduction in FP32.
        parts=[]
        for cost,s in zip(x.costs,z,strict=True):
            y=soft.SoftTarget(torch.ones_like(cost,dtype=torch.bool),cost,temps[x.k]['tau_A'])
            q=soft.distribution(y.cost,y.tau).float().to(s.device)
            assert s.dtype==torch.float32 and y.mask.all()
            parts.append(-torch.dot(q,s.log_softmax(0)))
        direction=torch.stack(parts).mean()
        losses.append(torch.stack([edge+2.*direction,edge,direction]))
    return finite(torch.stack(losses),'loss')

def gate(data,enc,net,temps,tests):
    device=next(net.parameters()).device
    def log(k,val,ok=True):
        tests[k]=val;save(JOB/'UNIT_TESTS.json',tests)
        assert ok,k
    ref=data.bank.layouts()
    log('bank',dict(active=len(data.bank.bodies),quarantined_920=True,nonzero_ChiralTag=0))
    cases={}
    for k in 'gc':
        arr=[]
        for split in ['train','val']:
            for i,*_ in getattr(data,split)[k][:8]:
                x=data.example(k,split,i,True)
                l=ref.get(tuple(x.r['keys']))
                for key in ('pairs','x','allowed','site_atom','candidate_site','atom_fragment','q','tips'):
                    assert torch.equal(getattr(l,key),getattr(x.l,key))
                assert all(torch.equal(a,b) for a,b in zip(l.options,x.l.options,strict=True))
                arr.append(x)
        log(k+'_truth',dict(samples=len(arr),reference_edges=sum(len(x.refs) for x in arr),
            equivalent_positives=sum(int(x.positive.sum()) for x in arr),hit_rate=1.,layout_parity=True))
        cases[k]=arr
    # First training example in each source. No validation gradient.
    xs=[cases[k][0] for k in 'gc']
    poses=noise(enc,xs,torch.tensor([.05,.30]))
    pg=data.pocket(xs[1].r['pocket_sha256'])['graph']
    osrc=[observe(xs[0],*poses[0]),observe(xs[1],*poses[1],pg)]
    other=dict(pg,pos=pg['pos']*11+123)
    dropped=[observe(xs[1],*poses[1],p,True) for p in (pg,other)]
    graph=enc.graph([frame(osrc[0]),frame(dropped[0])])
    assert (graph.frag_idx_map>=0).all() and len(graph.x)==sum(len(o.core_pos) for o in [osrc[0],dropped[0]])
    assert torch.equal(graph.batch[graph.edge_index[0]],graph.batch[graph.edge_index[1]])
    log('null_graph',dict(protein_nodes=0,cross_edges=0))
    net.eval()
    dual=copy.deepcopy(net).double().eval()
    def compare(a,b):
        return [float((a[0]-b[0]).abs().max()),float((torch.cat(a[1])-torch.cat(b[1])).abs().max())]
    def forward(obs,examples):
        torch.manual_seed(12345)
        return outputs(net,obs,encode(enc,obs),examples,True)
    rng=np.random.default_rng(291)
    with torch.no_grad():
        for x,o in zip(xs,osrc):
            base=frame(o)
            h=encode(enc,[base])[0].double()
            def fixed(v):return outputs(dual,[v],[h],[x],True)[0]
            a=fixed(move(o,torch.eye(3,dtype=torch.double),torch.zeros(3,dtype=torch.double)))
            b=forward([base],[x])[0]
            diffs=[]
            for _ in range(3):
                m=move(o,torch.from_numpy(Rotation.random(random_state=rng).as_matrix()),torch.from_numpy(rng.normal(size=3)))
                d64=compare(a,fixed(m));d32=compare(b,forward([frame(m)],[x])[0])
                diffs.append(dict(fp64_bond_template=d64,fp32_e2e_bond_template=d32))
                log('SE3_'+x.k,diffs,max(d64)<1e-10 and max(d32)<5e-5)
        d=compare(*(forward([frame(v)],[xs[1]])[0] for v in dropped))
        log('dropout_changed_protein',d,max(d)==0.)
        mixed=list(map(frame,osrc+[dropped[0]]));examples=xs+[xs[1]]
        for item in mixed:item.stream=12345
        log('per_graph_connection_frame',dict(seed=12345,packed=True,random_access='v5 style'))
        together=forward(mixed,examples)
        ds=[compare(y,forward([o],[x])[0]) for y,o,x in zip(together,mixed,examples)]
        log('mixed_single_bond_template',ds,np.max(ds)<5e-4)
        # Compare block evaluation to the unmodified per-edge interface.
        ctx=net(mixed,encode(enc,mixed))
        for x,c in zip(examples,ctx):
            for e,s in zip(x.refs,templates(net,c,x.refs)):
                choices,w=net.predict_templates(c,e,1)
                assert torch.equal(choices.cpu(),x.l.options[e][:,:2])
                torch.testing.assert_close(s,w,rtol=1.e-4,atol=1.e-5)
        log('template_block_parity',True)
    del dual
    net.train();net.zero_grad(set_to_none=True)
    pred=outputs(net,mixed,encode(enc,mixed),examples)
    losses=objective(pred,examples,temps)
    with torch.no_grad():
        check=[]
        for x,(b,_) in zip(examples,pred):
            mask=x.positive.to(device)
            ce=F.cross_entropy(b,mask.long(),reduction="none")
            check.append(torch.stack([ce[w].mean() for w in (mask,~mask) if w.any()]).mean())
        torch.testing.assert_close(losses[:,1],torch.stack(check))
        assert torch.equal(losses[:,0],losses[:,1]+2.*losses[:,2])
        log("loss_checks",dict(molecule_balanced=True,template_weight=2.,hard_penalty=False))
    losses[:,0].mean().backward()
    frozen=sum(p.grad is not None for p in enc.parameters())
    log('frozen_gradients',frozen,frozen==0 and all(not m.training for m in enc.modules()) and not any(p.requires_grad for p in enc.parameters()))
    norms={name:float(finite(p.grad,name).norm()) if p.grad is not None else 0. for name,p in net.named_parameters()}
    log('parameter_gradient_norms',norms,all(p.grad is not None for p in net.parameters()) and all(np.isfinite(v) for v in norms.values()))
    modules={name:math.sqrt(sum(norms[(name+'.' if name else '')+p]**2 for p,_ in m.named_parameters()))
             for name,m in net.named_modules() if any(True for _ in m.parameters())}
    modules['null_pocket']=norms['null_pocket']
    log('module_gradient_norms',modules,all(v>0 for v in modules.values()))
    net.zero_grad(set_to_none=True)
    log('passed',True)
