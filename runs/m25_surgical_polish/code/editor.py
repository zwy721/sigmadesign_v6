"""Distributed frozen-feature editor training. Retry the same logical batch on every rank."""
import safety as safe
from support import *
from model_m2 import load_model,fingerprint
from pep_data import Library,edit_input,jitter
from validation import validation,assess
from torch.utils.data import Dataset,DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

def init(i):
    import multiprocessing as mp
    os.environ['CUDA_VISIBLE_DEVICES']=''
    mp.current_process()._config['tempdir']='.work'
    torch.set_num_threads(1)

def collate(x):return x

class EditorData(Dataset):
    def __init__(self,lib):
        self.lib=lib
        self.groups=[[k for k in cells if lib.meta[k]['origin']==origin]
                     for origin in ['pepbench','ProtFrag'] for cells in lib.bins]
        check(all(self.groups),'empty training cell')
    def __len__(self):return 6001
    def __getitem__(self,i):
        # Exactly stratified in blocks of 5 x 24, with the same global shuffle on each rank.
        rng=np.random.default_rng(SEED25+(i-1)//5)
        groups=rng.permutation(np.repeat(np.arange(6),[24,24,12]*2))
        modes=rng.permutation(np.repeat([1,2,0],[66,30,24]))
        start=(i-1)%5*24+RANK*8
        rng=np.random.default_rng(SEED25+i+RANK*10000)
        rows=[]
        for j in range(start,start+8):
            g=self.groups[groups[j]]
            x=self.lib.load(g[rng.integers(len(g))])
            mode=int(modes[j])
            z,y,aa=edit_input(x,mode,rng)
            if mode==1:
                check(z.seq=='A'*z.aa and z.N==z.aa*5+1,'mask before noise')
                sigma=rng.uniform(0.,.3)
                points=z.graph.ref_pos[:z.P+z.N]
                points.add_(torch.from_numpy(rng.normal(0.,sigma,points.shape)).to(points))
            del z.mol
            rows.append((z,y,aa))
        return rows

class Reduce(torch.nn.Module):
    def __init__(self,head):
        super().__init__()
        self.head=head
    def forward(self,flag):
        # Synchronize accumulated local gradients only after every rank completed safely.
        return flag.sum()+sum(p.flatten()[0]*0 for p in self.parameters())

def step(net,ddp,opt,rows,i,micro):
    dev=next(net.parameters()).device
    flag=torch.zeros(1,device=dev)
    counts=torch.tensor([sum(v!=-100 for r in rows for v in r[j]) for j in (1,2)],device=dev)
    dist.all_reduce(counts)
    while True:
        flag.zero_();opt.zero_grad(set_to_none=True)
        seed_everything(SEED25+i+RANK*10000)
        try:
            refresh()
            total=0.
            with ddp.no_sync():
                for first in range(0,8,micro):
                    subset=rows[first:first+micro]
                    xs=[]
                    for a,_,_ in subset:
                        q=copy.copy(a);q.graph=a.graph.clone()
                        xs.append(q)
                    jitter(net,xs)
                    c,aa=net.editing(xs)
                    def loss(logits,j):
                        labels=torch.tensor([v for r in subset for v in r[j]],device=dev)
                        return F.cross_entropy(logits,labels,label_smoothing=.10 if j==2 else 0.,
                            reduction='sum')*3/counts[j-1].clamp_min(1)
                    objective=loss(c,1)+loss(aa,2)
                    finite(objective)
                    objective.backward()
                    total+=objective.detach().item()
                    del objective,c,aa,xs
        except RuntimeError as e:
            if not oom_error(e):raise
            flag.fill_(1)
        dist.all_reduce(flag,op=dist.ReduceOp.MAX)
        if not flag.item():break
        clear(net)
        if not RANK:recovery('DDP retry identical 24',i=i,old=micro)
        if micro==1:time.sleep(20)
        micro=max(1,micro//2)
    ddp(flag).backward()
    norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
    finite(norm)
    opt.step()
    return total,norm.item(),micro

def run():
    preflight()
    check(not LOCK.exists() and int(os.environ['WORLD_SIZE'])==3,'DDP scope')
    dev,record=setup(RANK+5,True)
    dist.init_process_group('nccl',device_id=dev,timeout=datetime.timedelta(minutes=60))
    seed_everything(SEED25)
    lib=Library()
    net=load_model(dev,reset=True)
    frozen=fingerprint(net)
    if not RANK:
        pre=symmetry_gate(net,lib,dev)
        write('GATE0_M25.json',dict(passed=False,pre=pre,init=HASH0,split=sha(R/'SPLIT_AUDIT.json')))
        status('PRE_GATE',force=pre['max_force'],heads=pre['max_head'])
        cache=validation(net,lib)
    dist.barrier()
    config=dict(init=HASH0,seed=SEED25,split=sha(R/'SPLIT_AUDIT.json'),devices=[5,6,7],
        editor=dict(random_init=True,steps=6000,warm=300,lr=[.00025,.00002],wd=.03,ema=.995,clip=1.,
        batch=24,DDP=3,domain=[.5,.5],length=[.4,.4,.2],modes=[.55,.25,.20],noise=[0.,.30],ls=.10,drop=.25,
        selection='min domain-balanced NC rollout NLL every 500; fit T on that validation set; order by calibrated balanced NLL then AAR'),
        bag=dict(steps=2000,init=SHA,lr=[8.e-5,1.e-5],ema=.995,wd=.01,batch=16,drop=.10,ls=.05,
        seed=14317,validation=128,NLL_slack=.03,feasible=.9,criterion='joint admissibility; closest heavy count, then NLL'),
        precision='TF32 training, deterministic FP32 evaluation, no AMP',grid=read(P2/'CONFIG.json')['grid'],
        cross='II_NN',blind=dict(sm=SM_SEEDS,pep=PEP_SEEDS,bootstrap=[642011,2000],vina=[642014,200,.375]))
    if not RANK:pin('CONFIG.json',config)
    dist.barrier()
    cfg=sha(R/'CONFIG.json')
    head=net.pep_editor_head
    head.train().requires_grad_(True)
    check({p for p in net.parameters() if p.requires_grad}==set(head.parameters()),'editor isolation')
    ddp=DDP(Reduce(head),device_ids=[RANK],broadcast_buffers=False)
    opt=torch.optim.AdamW(head.parameters(),weight_decay=.03)
    ema=copy.deepcopy(head).eval().requires_grad_(False)
    states=W/'editor_progress.pt'
    best=W/'editor_best.pt'
    curves=[];micro=8;start=0
    if states.exists():
        obj=torch.load(states,map_location='cpu',weights_only=False)
        check(obj['config']==cfg,'editor resume')
        head.load_state_dict(obj['head']);opt.load_state_dict(obj['opt']);ema.load_state_dict(obj['ema'])
        curves=obj['curves'];micro=obj['micro'];start=obj['i'];del obj
    if start<6000:
        stream=DataLoader(EditorData(lib),batch_size=None,sampler=range(start+1,6001),num_workers=4,
            persistent_workers=True,pin_memory=True,multiprocessing_context='fork',worker_init_fn=init,
            prefetch_factor=2,collate_fn=collate,generator=torch.Generator().manual_seed(SEED25),timeout=360)
        iterator=iter(stream)
        precision(True)
        t=time.monotonic()
        for i in range(start+1,6001):
            safe.STEP=i
            opt.param_groups[0]['lr']=anneal(i,6000,2.5e-4,2.e-5,300)
            value,gn,micro=step(net,ddp,opt,next(iterator),i,micro)
            with torch.no_grad():torch._foreach_lerp_(list(ema.parameters()),list(head.parameters()),.005)
            if i==start+1 or i%500==0:
                v=torch.cat([p.detach().flatten() for p in head.parameters()])
                root=v.clone()
                dist.broadcast(root,0)
                check(torch.equal(v,root),'DDP out of sync')
                del root,v
            if not RANK and (i==start+1 or i%100==0):
                status('DDP',i=i,micro=micro,seconds=(time.monotonic()-t)/(i-start),loss=value,norm=gn)
            if i%500==0:
                dist.barrier()
                if not RANK:
                    precision(False)
                    row=dict(step=i,**assess(ema,cache))
                    if not curves or row['balanced']<min(q['balanced'] for q in curves):
                        save(best,dict(state=ema.state_dict(),row=row))
                    curves.append(row)
                    write(MONITOR,''.join(json.dumps(q,allow_nan=False)+'\n' for q in curves))
                    status('EMA_VALID',**row)
                    precision(True)
                dist.barrier()
            if not RANK and i%100==0:
                save(states,dict(i=i,config=cfg,micro=micro,curves=curves,head=head.state_dict(),
                                 opt=opt.state_dict(),ema=ema.state_dict()))
        del iterator,stream
    check(fingerprint(net)==frozen,'immutable editor stage')
    write(W/f'device_editor_{RANK}.json',dict(record,after=frozen,peak_GiB=torch.cuda.max_memory_allocated()/2**30,micro=micro))
    dist.barrier()
    if not RANK:
        precision(False)
        obj=torch.load(best,map_location='cpu',weights_only=False)
        check(len(curves)==12 and min(curves,key=lambda x:x['balanced'])==obj['row'],'editor selection')
        ema.load_state_dict(obj['state'])
        raw=assess(ema,cache,fit=True)
        check(abs(raw['balanced']-obj['row']['balanced'])<1.e-6,'best mismatch')
        T=raw['temperature_fit']
        options=[assess(ema,cache,o,T) for o in ('NC','confidence')]
        win=min(options,key=lambda a:(a['balanced'],-a['all38']['greedy']))
        choice=dict(step=obj['row']['step'],raw=raw,options=options,chosen=win,
                    config=cfg,curves=sha(MONITOR),best=sha(best),frozen=frozen)
        write(W/'editor_done.json',choice)
        status('EDITOR_DONE',step=choice['step'],T=T,order=win['order'])
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':guard(run)
