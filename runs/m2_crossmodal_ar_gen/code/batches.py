"""Effective batches are indexed by update. No data-dependent skipping."""
import safety as safe
from safety import *
from pep_data import Library,edit_input,pocket,protein
from objectives import pose,linker_task,editor_task,deco_task,bag_task,seed_everything,finite,norm
from p3core import constants,BONDI
from covalent import objective
import math,gc,random,copy
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader,get_worker_info
from sigmadock.chem import fragmentation
from unittest.mock import patch
from types import SimpleNamespace as NS

BASE_SEED=642061
N1,N2=4000,14000
ARMS=[
 dict(name='Arm1_SMGuard',gpu=5,bb=2.5e-5,heads=1.5e-4,anchor=1e-4,sm=.55,pep_count=4,short=.75),
 dict(name='Arm2_Balanced',gpu=6,bb=3.5e-5,heads=1.6e-4,anchor=5e-5,sm=.52,pep_count=5,short=.72),
 dict(name='Arm3_CrossStrong',gpu=7,bb=5e-5,heads=1.8e-4,anchor=2e-5,sm=.50,pep_count=6,short=.70)]
ARM=ARMS[int(os.environ.get('ARM','0'))]
RANK=int(os.environ.get('LOCAL_RANK','0'))
TASKS=('linker','editor','deco','bag')
AUX=dict(linker=.6,editor=.5,deco=.4,bag=.3,pep_edit=.5,pep_seq=.3)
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

class Mixed(Dataset):
    def __init__(self,lib,src):
        self.lib,self.src=lib,src
        self.long=lib.bins[1]+lib.bins[2]
    def __len__(self):return N1+N2+1
    def __getitem__(self,i):
        rng=np.random.default_rng(BASE_SEED+i+(RANK*50000 if i<=N1 else 0))
        random.seed(BASE_SEED+i);np.random.seed(BASE_SEED+i)
        torch.random.default_generator.manual_seed(BASE_SEED+i)
        lib,src=self.lib,self.src
        def sample(sub):
            keys=[*lib.bins,self.long][sub]
            return keys[int(rng.integers(len(keys)))]
        def posekey():
            sub=int(rng.random()>=ARM['short'])
            return lib.bins[sub][int(rng.choice(len(lib.bins[sub]),p=lib.weights[sub] if not sub else None))]
        warm=i<=N1
        n=4 if warm else 6
        editors=[sample(int(j%2)*3) for j in range(n)]
        seq=[sample(j%2) for j in range(4)]
        rows=[src.rows['train'][int(rng.integers(len(src.rows['train'])))] for _ in range(14)] if not warm else []
        task=TASKS[(i-N1-1)%4]
        poses=[posekey() for _ in range(6)] if not warm else []
        return self.prepare(i,rng,editors,seq,poses[:ARM['pep_count']],rows,task)
    def prepare(self,i,rng,editors,seq,posekeys,rows,task):
        load=self.lib.load
        modes=rng.choice([1,2,0],size=len(editors),p=[.55,.25,.20])
        batch={}
        with patch.object(fragmentation,'_frag_torsion_cache',{}):
            batch['pep_edit']=[edit_input(load(k),int(m),rng) for k,m in zip(editors,modes,strict=True)]
            for z,_,_ in batch['pep_edit']:del z.mol
            batch['pep_seq']=[(protein(pocket(load(k))),load(k).seq) for k in seq]
            if posekeys:
                batch['pep_pose']=[copy.copy(load(k)) for k in posekeys]
                batch['sm_pose']=[self.src.pose(r) for r in rows[:6]]
                batch[task]=rows[6:]
        return Logical(i,batch)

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

def raw(x):return x
def loader(data,first):
    return DataLoader(data,batch_size=None,sampler=range(first,(N1 if first<=N1 else N1+N2)+1),num_workers=4,pin_memory=True,
        persistent_workers=True,prefetch_factor=3,multiprocessing_context='fork',worker_init_fn=worker_init,
        collate_fn=raw,generator=torch.Generator().manual_seed(BASE_SEED),timeout=300)

def recovery(reason,**fields):
    import fcntl
    lock=(W/'recovery.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    p=R/'RECOVERY.json'
    rows=read(p) if p.exists() else []
    rows.append(dict(time=datetime.datetime.now().astimezone().isoformat(),reason=reason,**fields))
    write(p,rows)
    lock.close()
    status('RECOVERY',reason=reason,**fields)

def loss_part(net,src,task,rows,rng,i,first,alpha,stress):
    dev=next(net.parameters()).device
    if task=='pep_edit':
        # Noise and graph preprocessing may mutate a transient graph. Keep the prefetched batch reusable.
        obs=[]
        for x,y,z in rows:
            q=copy.copy(x);q.graph=x.graph.clone()
            obs.append((q,y,z))
        return net.edit_loss(obs)
    if task=='pep_seq':return net.seq_loss(rows,rng,stress)
    if task=='sm_pose':
        native,b=pose(net,rows,[.12]*len(rows) if stress else None)
        return native+BONDI*b
    if task=='pep_pose':
        for x in rows:x.constants=constants(x,dev)
        return objective(net,rows,alpha,BONDI,[.12]*len(rows) if stress else None)[0]
    if task=='linker':
        return linker_task(net,src,[src.geom_record(rng) if first+j==7 else src.record(r)
                                    for j,r in enumerate(rows)],rng)
    if task=='editor':
        schedule=[0,1,2]*6+[0,1]
        q=((i-N1-1)//4)*8+first
        return editor_task(net,src,rows,[schedule[(q+j)%20] for j in range(len(rows))],rng,'train')
    if task=='deco':return deco_task(net,src,rows,rng)
    if task=='bag':return bag_task(net,src,rows,rng)
    raise ValueError(task)

def backward(net,src,batch,alpha,micro,stress=False):
    i=batch.i
    out={}
    for t,(task,items) in enumerate(batch.tasks.items()):
        seed=BASE_SEED+i+30000*(t+1)+(RANK*50000 if i<=N1 else 0)
        seed_everything(seed)
        rng=np.random.default_rng(seed)
        val=0.
        for j in range(0,len(items),micro):
            sub=items[j:j+micro]
            v=loss_part(net,src,task,sub,rng,i,j,alpha,stress)
            finite(v)
            w=len(sub)/len(items)
            factor=1. if i<=N1 else (1-ARM['sm'] if task.startswith('pep_') else ARM['sm'])*AUX.get(task,1.)
            (v*(factor*w)).backward()
            val+=v.detach().item()*w
        out[task]=val
    return out

def oom_error(e):
    return isinstance(e,torch.cuda.OutOfMemoryError) or 'out of memory' in str(e).lower()
def clear(net):
    net.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()

def calibrate(net,lib,micro):
    pars=list(net.backbone.parameters())
    rows=[]
    rng=np.random.default_rng(BASE_SEED+90000)
    n=min(4,micro)
    for j in range(8):
        keys=[lib.bins[0][int(rng.integers(len(lib.bins[0])))] for _ in range(n)]
        xs=[copy.copy(lib.load(k)) for k in keys]
        for x in xs:x.constants=constants(x,next(net.parameters()).device)
        seed_everything(BASE_SEED+90000+j)
        times=[(.12,.20)[(j+k)%2] for k in range(n)]
        _,native,_,cov,count=objective(net,xs,1.,BONDI,times)
        ng=norm(torch.autograd.grad(native,pars,retain_graph=True))
        cg=norm(torch.autograd.grad(cov.sum(),pars))
        check(min(ng,cg)>0 and count==n,'calibration')
        rows.append(dict(keys=keys,native=ng,cov=cg,t=times))
    ratio=math.sqrt(sum(r['cov']**2 for r in rows)/sum(r['native']**2 for r in rows))
    return dict(alpha=.25/ratio,ratio=.25,raw=ratio,rows=rows)
