from base31 import *
import sync31
from inter31 import enable
from b1 import pin_states,geom32,predicted_xyz,penalties,contextlib
import copy

def hide(x,ids):
    x.hidden=list(map(int,ids))
    if not len(ids):return x
    check(not x.anchor.any(),'hidden anchors')
    return x

@lru_cache(None)
def atom_masses(device,dtype):
    from rdkit import Chem
    pt=Chem.GetPeriodicTable()
    return torch.tensor([12.]+[pt.GetAtomicWeight(i) for i in range(1,119)],device=device,dtype=dtype)

def view(batch,examples,d):
    # The reference skeleton stays outside the network and only indexes rigid mechanics.
    hidden=[]
    offset=0
    for ex in examples:
        if getattr(ex,'hidden',[]):hidden.append(ex.cuts[ex.hidden]+offset)
        offset+=len(ex.graph.x)
    if not hidden:return batch,None
    a,b,u,v=torch.cat(hidden).to(batch.x.device).T
    drop=torch.zeros_like(batch.mask)
    drop[u]=True;drop[v]=True
    ids=torch.where(~drop)[0]
    rev=(~drop).long().cumsum(0)-1
    i,j=batch.edge_index
    typ=batch.edge_entity
    keep=~(drop[i]|drop[j])
    f=batch.frag_idx_map
    # The cut tree contains at most one link per fragment pair.
    rows=torch.where((typ>=3)&(typ<=5))[0]
    l,r=i[rows],j[rows]
    block=((batch.batch[l,None]==batch.batch[a])&(
        ((f[l,None]==f[a])&(f[r,None]==f[b]))|((f[l,None]==f[b])&(f[r,None]==f[a])))).any(1)
    keep[rows[block]]=False
    z=copy.copy(batch)
    for k in ('x','pos_t','pos_0','ref_pos','node_entity','residue_types','mask','is_anchor','batch','frag_idx_map'):
        z[k]=batch[k][ids]
    z.ptr=torch.cat([batch.ptr.new_zeros(1),rev[batch.ptr[1:]-1]+1])
    z.edge_index=rev[batch.edge_index[:,keep]]
    z.edge_entity=typ[keep];z.edge_attr=batch.edge_attr[keep]
    # Neither the presence of an endpoint nor its role should reveal a hidden cut.
    z.node_entity[z.node_entity==1]=0
    z.node_entity[z.edge_index[:,z.edge_entity==3].flatten()]=1
    z.frag_counter=z.frag_idx_map
    z.frag_atom_idx=torch.arange(len(ids),device=ids.device)-z.ptr[z.batch]
    # Ring centers are distinct even within one rigid fragment. Only a virtual
    # center linked to a removed dummy loses mass. Recompute it from its own
    # remaining ligand_v2a neighbors and refresh local interactions afterwards.
    changed=(typ==1)&(batch.node_entity[i]==3)&drop[j]
    vid=rev[i[changed]].unique()
    l,r=z.edge_index
    sel=(z.edge_entity==1)&(z.node_entity[l]==3)&(z.node_entity[r]<3)&z.mask[r]
    l,r=l[sel],r[sel]
    take=(vid[:,None]==l)
    check(take.any(1).all(),'empty virtual center')
    weights=atom_masses(ids.device,z.pos_t.dtype)[z.x[r,0].long()]*take
    weights=weights/weights.sum(1,keepdim=True)
    for k in ('pos_t','pos_0','ref_pos'):
        z[k][vid]=(weights.double()@z[k][r].double()).to(z[k])
    z=d._update_batch(z,z.pos_0,z.pos_t)
    return z,ids
@contextlib.contextmanager
def filtered(d,examples):
    if not any(getattr(x,'hidden',[]) for x in examples):
        yield;return
    orig=d._compute_forces
    def forces(batch,t,**kw):
        z,ids=view(batch,examples,d)
        y,ix=orig(z,t,**kw)
        return y,ids[ix]
    with patch.object(d,'_compute_forces',forces):yield
def pose_loss(net,examples,times=None):
    dev=next(net.parameters()).device
    d=net.denoiser
    batch=Batch.from_data_list([x.graph.clone() for x in examples]).to(dev)
    mask=torch.cat([x.anchor for x in examples]).to(dev)
    sample=d._sample_diffusion
    def pinned(T0,R0,t_batch):return pin_states(sample(T0,R0,t_batch),T0,R0,mask)
    with filtered(d,examples),contextlib.ExitStack() as ctx:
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
            if t<=.35:
                s,b=penalties(x,coords)
                seam=seam+s/len(examples)
                bondi=bondi+b/len(examples)
    return native,seam,bondi

def grid():
    f=S/'tmp/work/engine/PROTOCOL.json'
    fixed(f,read(A/'BACKEND_LOCK.json')['scoped_protocol_sha'])
    g=read(f)['grids'][sampler.MAIN]
    check(g['refresh']==list(range(0,17,2)),'refresh')
    return g['time']
def times(j,ts):
    rng=np.random.default_rng(942101+j)
    component=rng.choice(3,16,p=[.5,.3,.2])
    jitter=np.clip(rng.choice(ts[:17:2],16)*np.exp(rng.uniform(-.15,.15,16)),.0002,1.)
    t=np.choose(component,[jitter,np.exp(rng.uniform(np.log(.0002),np.log(.25),16)),rng.uniform(.25,1.,16)])
    return t,component
def reg(m,src,examples,j,ts):
    t=times(j,ts)[0][:8][RANK::WORLD]
    obs,edges=zip(*(src.linker(x,*noisy(m,x,tt)) for x,tt in zip(examples,t,strict=True)))
    obs,_,h=m.production(obs)
    return link_loss(m.linker_head(obs,h,edges),obs,edges)
def draw(src,j,stress=None):
    rng=np.random.default_rng([642061,j])
    poses=[]
    for group,rows in enumerate([src.rows['train'],src.full]):
        c=src.cdf[group]
        for i in c.searchsorted(rng.random(8)*c[-1]):
            if stress is not None:
                x=src.example(stress[len(poses)],rng,0,True)
                mode=2
            else:
                r=rows[i]
                mode=rng.choice(3,p=[.5,.25,.25]) if int(r['n' if not group else 'k'])>=2 else 0
                x=src.example(r,rng,0 if mode else None,True)
            n=len(x.cuts)
            if mode==2:hide(x,range(n))
            elif mode==1:
                count=min(max(1,n-1),max(1,round(rng.uniform(.3,.7)*n)))
                hide(x,rng.choice(n,count,replace=False))
            x.mode=int(mode)
            poses.append(x)
    c=src.cdf[2]
    links=[src.record(src.rows['train'][k]) for k in c.searchsorted(rng.random(8)*c[-1])]
    return poses,links
def train_mode(m):
    m.eval()
    # Use B1 training dropout for the pose objective. Frozen heads stay in eval.
    m.denoiser.train()
def step(m,src,j,ts,params,opt,coef,batch):
    ex,links=batch
    ex,links=ex[RANK::WORLD],links[RANK::WORLD]
    opt.zero_grad(set_to_none=True)
    train_mode(m)
    seed_everything(642120+j+RANK*100000)
    vals=[]
    for i in range(0,len(ex),4):
        a,b,c=pose_loss(m,ex[i:i+4])
        loss=(a+b*coef['seam']+c*coef['bondi'])*(WORLD/4)
        vals.append(loss.detach())
        if loss.requires_grad:loss.backward()
    m.eval()
    extra=reg(m,src,links,j,ts)
    if extra.requires_grad:(extra*.25).backward()
    check(all(p.grad is None for k,p in m.named_parameters() if not target(k)),'frozen grad')
    sync31.average(params)
    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
    finite(*vals,extra,norm)
    opt.step()
    return float(sum(vals)),float(extra.detach()),float(norm)

class Stream:
    def __init__(self,src):self.src=src
    def __getitem__(self,j):
        ex,links=draw(self.src,j)
        for x in ex:del x.mol
        return j,ex,links
def worker(i):
    import multiprocessing as mp
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    mp.current_process()._config['tempdir']='.work'
    src=torch.utils.data.get_worker_info().dataset.src
    src.link=db(C)
    src.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    b1.fragmentation._frag_torsion_cache.clear()
def stream(src,start,end):
    return torch.utils.data.DataLoader(Stream(src),batch_size=None,sampler=range(start,end),num_workers=4,
        prefetch_factor=2,multiprocessing_context='fork',worker_init_fn=worker,collate_fn=lambda v:v,
        generator=torch.Generator().manual_seed(642061),timeout=300)
