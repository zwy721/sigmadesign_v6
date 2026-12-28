from safety import *
import io,random,pickle,zlib,contextlib,types
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Batch
from rdkit import Chem
from sigmadock.chem import fragmentation
from dataset import Source,pose_graph
from objectives import (F,noisy,finite,predicted_xyz,seed_everything,linker_task,editor_task,deco_task,bag_task)
from unified_model import UnifiedModel,SCALE,Backbone
from frames import map_obs

def embedding(self,data,t):
    x=Backbone.compute_node_embedding(self,data,t)
    ids=getattr(data,'is_anchor',None)
    if ids is None:ids=torch.zeros_like(data.node_entity)
    x.embedding[:,0,:]=x.embedding[:,0,:]+self.b1_anchor(ids.long())
    return x

def attach(net):
    bb=net.backbone
    bb.b1_anchor=nn.Embedding(2,128,device=next(bb.parameters()).device)
    nn.init.zeros_(bb.b1_anchor.weight)
    bb.compute_node_embedding=types.MethodType(embedding,bb)
    return net

def load(device,locked=False):
    net=attach(UnifiedModel.load(U1,device))
    if locked:
        v=read('DECISION_LOCK.json')
        file=TMP/v['file']
        fixed(file,v['sha256'])
        net.load_state_dict(torch.load(file,map_location='cpu',weights_only=False)['model'],strict=True)
    net.denoiser.diffuser._so3_diffuser.set_device(device)
    return net.eval().requires_grad_(not locked)

def allow_bf16(net):
    # Narrow autocast to learned dense projections, including MHA. All
    # spherical operations, edge frames, Wigner matrices and dynamics stay FP32.
    def wrap(m,original):
        def run(*a,**kw):
            if not net.training or not net.amp:return original(*a,**kw)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=original(*a,**kw)
            if isinstance(out,tuple):return tuple(t.float() if t is not None else t for t in out)
            return out.float()
        m.forward=run
    def wigner32(fn):
        def run(*a,**kw):
            with geom32():return fn(*a,**kw)
        return run
    for rotation in net.backbone.SO3_rotation:
        rotation.set_wigner=wigner32(rotation.set_wigner)
    net.amp=False
    for n,m in net.named_modules():
        if isinstance(m,(nn.MultiheadAttention,nn.Linear)) and 'SO3_rotation' not in n:
            wrap(m,m.forward)

@contextlib.contextmanager
def geom32():
    was=torch.backends.cuda.matmul.allow_tf32
    try:
        if was:torch.backends.cuda.matmul.allow_tf32=False
        with torch.autocast('cuda',enabled=False):yield
    finally:
        if was:torch.backends.cuda.matmul.allow_tf32=True

def connect(ex,rng,size):
    f=ex.graph.frag_idx_map
    selected={int(rng.integers(ex.nfrag))}
    links=[(int(f[a]),int(f[b])) for a,b,u,v in ex.cuts.tolist()]
    while len(selected)<size:
        options=sorted({j if i in selected else i for i,j in links if (i in selected)!=(j in selected)})
        check(bool(options),'disconnected fragments')
        selected.add(int(rng.choice(options)))
    return torch.tensor([i in selected for i in range(ex.nfrag)])

def annotate(ex,rng,size=0,jitter=False):
    g=ex.graph
    p,n=ex.P,ex.N
    f=g.frag_idx_map
    # RDKit appends paired dummy atoms, each attached to its own real endpoint.
    cuts=[]
    for u in range(p+n,p+n+2*(ex.nfrag-1),2):
        v=u+1
        def real(tip):
            ids=g.edge_index[1,(g.edge_index[0]==tip)]
            ids=ids[(ids>=p)&(ids<p+n)&(f[ids]==f[tip])]
            return int(ids.unique().item())
        a,b=real(u),real(v)
        check(f[a]!=f[b] and ex.mol.GetBondBetweenAtoms(a-p,b-p) is not None,'cut topology')
        cuts.append([a,b,u,v])
    ex.cuts=torch.tensor(cuts,dtype=torch.long).reshape(-1,4)
    a,b,u,v=ex.cuts.T
    err=(g.ref_pos[torch.cat((u,v))]-g.ref_pos[torch.cat((b,a))]).norm(dim=-1)
    ex.alignment=err.max().item() if len(err) else 0.
    check(ex.alignment<1e-4,'dummy tip mismatch')
    if size is None:
        size=int(rng.integers(1,ex.nfrag)) if ex.nfrag>=2 and rng.random()<.3 else 0
    check(0<=size<ex.nfrag,'invalid anchor count')
    ex.anchor=connect(ex,rng,size) if size else torch.zeros(ex.nfrag,dtype=torch.bool)
    g.is_anchor=((f>=0)&ex.anchor[f.clamp_min(0)]).long()
    check(not g.is_anchor[:p].any(),'protein anchor')
    if jitter:g.pocket_com=torch.tensor(rng.uniform(-.75,.75,(1,3)),dtype=torch.float32)
    return ex

class B1Source(Source):
    def __init__(self,test=False):
        super().__init__(test)
        rows=read(TMP/'rows.json')
        if test:
            self.growth=rows['growth']
            return
        self.full=rows['full']
        self.val=rows['val_full']
        self.cdf=[np.cumsum([factor if int(x[key])>=7 else 1. for x in rows[part]])
                  for part,key,factor in [('train','n',2.5),('full','k',3.)]]
    def example(self,r,rng,size=0,jitter=False):
        with patch.object(fragmentation,'_frag_torsion_cache',{}):
            if 'cache' in r:
                raw=(TMP/'full'/r['cache']).read_bytes()
                check(hashlib.sha256(raw).hexdigest()==r['sha'],'full cache')
                blob,g,pdb=pickle.loads(zlib.decompress(raw))
                mol=Chem.Mol(blob)
                if g is None:
                    # Raw SDF is in world coordinates. U1 stores CD pockets in the V5 ProteinFrame.
                    pk=self.pocket(r['pocket'])
                    g=pk['graph']
                    fr=pk['frame']
                    conf=mol.GetConformer()
                    world=conf.GetPositions()
                    xyz=(world-fr['origin'].double().numpy())@fr['axes'].double().numpy()
                    check(np.max(abs(xyz@fr['axes'].double().numpy().T+fr['origin'].numpy()-world))<1e-4,'CD frame')
                    conf.SetPositions(xyz)
                seed=int(r['mol_sha'][:8],16)
                random.seed(seed);np.random.seed(seed)
                import sigmadock.data as sd
                def replay(mol,selection,ignore_conjugated,verbose):
                    check(selection=='canonical' and not ignore_conjugated,'fragment protocol')
                    return fragmentation.fragment_on_bonds_with_mapping(mol,r['cut_order'],ignore_conjugated=False)
                with patch.object(sd,'fragment_molecule',replay):
                    ex=pose_graph(mol,g,r['id'],False)
                check(ex.nfrag==r['k'],'canonical fragmentation')
            else:
                random.seed(int(r['id']));np.random.seed(int(r['id']))
                ex=self.pose(r,False)
        return annotate(ex,rng,size,jitter)
    def draw(self,j,rank,n):
        rng=np.random.default_rng([642061,j,rank])
        poses=[]
        for rows,cdf in zip([self.rows['train'],self.full],self.cdf):
            for k in cdf.searchsorted(rng.random(n//2)*cdf[-1]):
                poses.append(self.example(rows[k],rng,None,True))
        aux=[self.rows['train'][i] for i in rng.integers(len(self.rows['train']),size=n)]
        return poses,aux

def pin_states(sample,T,R,mask):
    sample['T_t']=torch.where(mask[:,None],T,sample['T_t'])
    sample['R_t']=torch.where(mask[:,None,None],R,sample['R_t'])
    return sample

def penalties(ex,xyz):
    a,b,u,v=ex.cuts.to(xyz.device).T
    seam=.5*((xyz[u]-xyz[b]).square()+(xyz[v]-xyz[a]).square()).sum()/max(len(a),1)
    lig=xyz[ex.P:ex.P+ex.N]
    prot=(ex.graph.ref_pos[:ex.P]-ex.graph.pocket_com).to(lig)
    rl,rp=ex.rl.to(lig),ex.rp.to(lig)
    def dist(y):return torch.cdist(lig,y,compute_mode='donot_use_mm_for_euclid_dist')
    inter=F.relu(.80*(rl[:,None]+rp)-dist(prot)).square().sum()
    intra=F.relu(.85*(rl[:,None]+rl)-dist(lig)).square()[ex.hop.to(lig.device)].sum()
    return seam,(inter+intra)/ex.N

def pose_loss(net,examples,times=None):
    dev=next(net.parameters()).device
    d=net.denoiser
    batch=Batch.from_data_list([x.graph.clone() for x in examples]).to(dev)
    mask=torch.cat([x.anchor for x in examples]).to(dev)
    sample=d._sample_diffusion
    def pinned(T0,R0,t_batch):return pin_states(sample(T0,R0,t_batch),T0,R0,mask)
    with contextlib.ExitStack() as ctx:
        ctx.enter_context(patch.object(d,'_sample_diffusion',pinned))
        if times is not None:ctx.enter_context(patch.object(d,'sample_time',lambda n:torch.tensor(times,dtype=torch.float32)))
        out=d(batch)
    with geom32():
        losses=d.compute_losses(out)
        counts=torch.stack([(~x.anchor).sum() for x in examples]).to(dev)
        free={k:losses[k][~mask] for k in ('T_score','R_score')}
        bymol=d.scaled_fragmented_loss(free,counts,net.hp['fragment_scaling'])
        native=sum(net.hp[w]*bymol[k] for k,w in [('T_score','trans_score_weight'),('R_score','rot_score_weight')]).mean()
        for key,cond in [('T_0',mask[:,None]),('R_0',mask[:,None,None])]:
            out[key+'_hat']=torch.where(cond,out[key],out[key+'_hat'])
        xyz=predicted_xyz(d,batch,out)
        check(xyz.dtype==torch.float32,'xyz precision')
        seam,bondi=native.new_zeros(()),native.new_zeros(())
        for x,coords,t in zip(examples,xyz.split([len(x.graph.x) for x in examples]),out['t'].tolist(),strict=True):
            if t<=.25:
                s,b=penalties(x,coords)
                seam=seam+s/len(examples)
                bondi=bondi+b/len(examples)
    return native,seam,bondi

AUX=dict(linker=.6,editor=.5,deco=.4,bag=.3)
def auxiliary(net,src,task,rows,seed,part='train',probe=False):
    rng=np.random.default_rng(seed)
    if task=='linker':
        xs=[src.record(r) for r in rows]
        if probe:xs[0]=dict(xs[0],pocket_sha256=None)
        return linker_task(net,src,xs,rng)
    if task=='editor':
        return editor_task(net,src,rows,[(seed+i)%3 for i in range(len(rows))],rng,part)
    if task=='deco':return deco_task(net,src,rows,rng if net.training else None)
    return bag_task(net,src,rows,rng)

def trainable(net):
    from audit_gradient import branch
    expected=read('FULL_THAW_AUDIT.json')['zero']
    actual=sorted(k for k,p in net.named_parameters() if branch(k))
    check(actual==expected and len(expected)==72,'unexpected graph')
    for k,p in net.named_parameters():
        p.requires_grad_(k not in expected)
    check(sum(p.requires_grad for p in net.parameters())==1120,'trainable count')
    return net
