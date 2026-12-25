"""M2 update-indexed stream. No model or dataset from the other modality."""
from safety import *
import random,math,functools
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.utils.data import DataLoader,get_worker_info
from sigmadock.chem import fragmentation
from dataset import Source,protein
from objectives import pose,noisy,finite,seed_everything,F,M,link_loss

BASE_SEED=642061
TASKS=('linker','editor','deco','bag')
AUX=dict(linker=.6,editor=.5,deco=.4,bag=.3)
Source.pocket=functools.lru_cache(1024)(Source.pocket.__wrapped__)
def precision(training):
    torch.use_deterministic_algorithms(not training)
    torch.backends.cudnn.deterministic=not training
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('high' if training else 'highest')
    torch.backends.cuda.matmul.allow_tf32=training
    torch.backends.cudnn.allow_tf32=training
    check(not torch.is_autocast_enabled() and torch.get_default_dtype()==torch.float32 and
          torch.are_deterministic_algorithms_enabled()!=training and
          torch.backends.cuda.matmul.allow_tf32==torch.backends.cudnn.allow_tf32==training and
          'NVIDIA_TF32_OVERRIDE' not in os.environ,'mode')

class Logical:
    def __init__(self,i,tasks):self.i,self.tasks=i,tasks
    def pin_memory(self):
        for task,rows in self.tasks.items():
            if task in TASKS:continue
            for item in rows:
                x=item[0] if isinstance(item,tuple) else item
                x.graph.pin_memory()
        return self

class Stream:
    def __init__(self,src): self.src=src
    def __getitem__(self,j):
        i=j+4000
        seed=i+BASE_SEED
        rng=np.random.default_rng(seed)
        # Skip exactly the ten public bounded draws preceding the CD rows.
        for bound in [1176,26672]*3+[1176,12332]*2:rng.integers(bound)
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        pool=self.src.rows['train']
        rows=[pool[rng.integers(len(pool))] for _ in range(14)]
        with patch.object(fragmentation,'_frag_torsion_cache',{}):
            items=[self.src.pose(r) for r in rows[:6]]
        return Logical(j,{'sm_pose':items,TASKS[(j-1)%4]:rows[6:]})
def worker_init(i):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    import multiprocessing as mp
    mp.current_process()._config['tempdir']='.work'
    s=get_worker_info().dataset.src
    s.link=db(GEOM/'cd_linker_bare.sqlite')
    s.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    s.decor=db(GEOM/'cd_deco_clean.sqlite')
    s.geom=db(GEOM/'geom_linker.sqlite')
    fragmentation._frag_torsion_cache.clear()
    for conn in [*s.pdb,s.link,s.decor,s.geom]:conn.execute('pragma cache_size=-32768')
def raw(x):return x
def loader(src,first):
    return DataLoader(Stream(src),batch_size=None,sampler=range(first,14001),num_workers=4,pin_memory=True,
        persistent_workers=True,prefetch_factor=4,multiprocessing_context='fork',worker_init_fn=worker_init,
        collate_fn=raw,generator=torch.Generator().manual_seed(BASE_SEED),timeout=300)

def seed(j,t):return BASE_SEED+4000+j+30000*(t+1)
def prepare(net,src,b,rank,world):
    j=b.i
    task=TASKS[(j-1)%4]
    rows=b.tasks[task]
    seed_everything(seed(j,4))
    rng=np.random.default_rng(seed(j,4))
    if task=='editor':
        pairs=[]
        schedule=[0,1,2]*6+[0,1]
        for k,r in enumerate(rows):
            kind=schedule[(((j-1)//4)*8+k)%20]
            for _ in range(128):
                x=src.record(r)
                p=src.editor(x,*noisy(net,x,rng.uniform(.005,.08)),kind,rng)
                if p is not None:
                    pairs.append(p)
                    break
                r=src.rows['train'][rng.integers(len(src.rows['train']))]
            else:raise Stop('unfillable corruption draw')
    elif task=='deco':
        pairs=[(src.deco(r,rng),None) for r in rows]
    elif task=='linker':
        xs=[src.record(r) for r in rows[:7]]+[src.geom_record(rng)]
        pairs=[src.linker(x,*noisy(net,x,rng.uniform(.01,1))) for x in xs]
    else:
        pairs=[(protein(src.pocket(r['pocket'])['graph'],.04 if net.training else 0.),
                (sorted((src.ids[k] for k in src.record(r)['keys']),key=lambda c:src.arr['rank'][c]),
                 min(1.,10/src.weights[r['scaffold']]),rng.random()<.10)) for r in rows]
    def den(items):
        if task=='editor':
            y=torch.tensor([a for _,v in items for a in v.y],device='cuda')
            return torch.stack([torch.where(y>0,1.,v).sum() for v in (.15,.25)])
        if task=='deco':
            t=torch.cat([o.target for o,_ in items]).cuda()
            return torch.stack([net.deco_head.weights[t[t!=-100]].sum(),(t==0).sum()])
        return torch.tensor([len(items)]*2,dtype=torch.float32,device='cuda')
    all_den=den(pairs)
    if world==3:
        pairs=pairs[rank*3:rank*3+3]
        d=den(pairs)
        dist.all_reduce(d)
        check(torch.allclose(d,all_den),'denominator')
    else:d=all_den
    return task,pairs,d.clamp_min(1e-12),b.tasks['sm_pose'][rank*6//world:(rank+1)*6//world]

def auxiliary(net,task,pairs):
    obs,v=zip(*pairs)
    if task=='editor':
        _,h=net.encode(obs)
        c,e=net.editor_head(h,v)
        y=torch.tensor([a for row in v for a in row.y],device=c.device)
        t=torch.tensor([a for row in v for a in row.target],device=c.device)
        check((e.gather(1,t[:,None])>-1e8).all().item(),'target degree illegal')
        return torch.stack([(F.cross_entropy(logits,labels,reduction='none')*torch.where(y>0,1.,w)).sum()
                           for logits,labels,w in [(c,y,.15),(e,t,.25)]])
    if task=='deco':
        obs,_,h=net.production(obs)
        z=net.deco_head(h,obs)
        t=torch.cat([o.target for o in obs]).cuda()
        clash=torch.cat([o.probe[:,6:11]>0 for o in obs]).cuda()
        return torch.stack([F.cross_entropy(z,t,weight=net.deco_head.weights,reduction='sum'),
                          .5*((z.softmax(-1)[:,1:]*clash).sum(-1)*(t==0)).sum()])
    if task=='linker':
        obs,_,h=net.production(obs)
        total=len(obs)*link_loss(net.linker_head(obs,h,v),obs,v)
    else:
        with torch.no_grad():_,h=net.encode(obs)
        bags,weights,drop=zip(*v)
        logits=net.bag_head(h,bags,drop if net.training else None)
        total=sum(w*F.cross_entropy(z[:len(bag)+1],torch.tensor(bag+[M],device=z.device),label_smoothing=.05)
                  for bag,w,z in zip(bags,weights,logits))
    return torch.stack([total,total.new_zeros(())])

class Objective(nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,j,rank,world,task,pairs,d,poses):
        seed_everything(seed(j,3)+rank)
        native,b=pose(self.net,poses)
        seed_everything(seed(j,4)+rank)
        terms=auxiliary(self.net,task,pairs)
        return native+.98636325*b,terms

def step(model,src,b,rank,world,micro,reference=False):
    net=model.net if isinstance(model,Objective) else model.module.net
    task,pairs,d,poses=prepare(net,src,b,rank,world)
    if reference:
        # Same random transforms, dropout and fused op shapes on one device.
        # Integrate all eight numerators against a single unsharded denominator.
        loss=torch.zeros((),device='cuda')
        for k in range(3):
            p,v=model(b.i,k,3,task,pairs[3*k:3*k+3],d,poses[k*2:k*2+2])
            x=p/3+AUX[task]*(v/d).sum()
            x.backward()
            loss+=x.detach()
        return loss
    if micro>=max(len(pairs),len(poses)):
        p,v=model(b.i,rank,world,task,pairs,d,poses)
        x=p+(v/d).sum()*(AUX[task]*world)
        x.backward()
        loss=x.detach()
    else:
        # Split locally, then explicitly reduce gradients including unused masks.
        loss=torch.zeros((),device='cuda')
        from contextlib import nullcontext
        with model.no_sync() if world>1 else nullcontext():
            seed_everything(seed(b.i,3)+rank)
            for i in range(0,len(poses),micro):
                chunk=poses[i:i+micro]
                a,c=pose(net,chunk)
                x=(a+.98636325*c)*(len(chunk)/len(poses))
                x.backward()
                loss+=x.detach()
            seed_everything(seed(b.i,4)+rank)
            for i in range(0,len(pairs),micro):
                x=(auxiliary(net,task,pairs[i:i+micro])/d).sum()*(AUX[task]*world)
                x.backward()
                loss+=x.detach()
        if world>1:
            params=list(net.parameters())
            present=torch.tensor([p.grad is not None for p in params],device='cuda',dtype=torch.int)
            dist.all_reduce(present)
            gs=[]
            for p,ok in zip(params,present.tolist()):
                if ok:
                    if p.grad is None:p.grad=torch.zeros_like(p)
                    gs.append(p.grad)
            flat=torch._utils._flatten_dense_tensors(gs)
            dist.all_reduce(flat)
            torch._foreach_copy_(gs,torch._utils._unflatten_dense_tensors(flat.div_(world),gs))
    if world>1:
        dist.all_reduce(loss)
        loss/=world
    finite(loss)
    return loss
