"""One optimizer update uses four short peptides and four U1 anchors."""
from p3core import *
from fit import trainable,save
from runtime import verify_ownership
from covalent import objective,terms
from objectives import predicted_xyz,overlap,pose,norm
from train import validate
from torch_geometric.data import Batch
from torch.utils.data import Dataset,DataLoader,get_worker_info
from types import SimpleNamespace as NS
from unittest.mock import patch
from sigmadock.chem import fragmentation
import math,statistics,random
SHORT='pep_val_4_6'
SEED4=642041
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
def rate(i):
    return 3.e-5*i/400 if i<=400 else 3.e-6+1.35e-5*(1+math.cos(math.pi*(i-400)/5600))
def offset(seed):
    rng=np.random.default_rng(SEED4+seed)
    return rng
def worker_init(i):
    # New immutable connections, no shared SQLite handles or CUDA operations in workers.
    os.environ['CUDA_VISIBLE_DEVICES']=''
    torch.set_num_threads(1)
    data=get_worker_info().dataset
    data.src.link=db(GEOM/'cd_linker_bare.sqlite')
    data.src.pdb=[db(TRAIN_DB),db(V6/'runs/v6_1_decoration/additional_pockets.sqlite')]
    data.src.decor=db(GEOM/'cd_deco_clean.sqlite')
    fragmentation._frag_torsion_cache.clear()
def raw(x):return x
def pack(xs,pep):
    graph=Batch.from_data_list([x.graph for x in xs])
    aux=[]
    for x in xs:
        row=dict(P=x.P,N=x.N,n=len(x.graph.x),hop=x.hop,rl=x.rl,rp=x.rp)
        if pep:row['key']=x.key
        aux.append(row)
    return graph,aux
class Mixed(Dataset):
    def __init__(self,src):
        self.src=src
        self.graphs=Graphs('cpu')
        self.keys=self.graphs.sets['train']
        self.pool=self.src.rows['train']
    def __len__(self):return 6001
    def __getitem__(self,i):
        rng=offset(i)
        random.seed(SEED4+i);np.random.seed(SEED4+i)
        torch.random.default_generator.manual_seed(SEED4+i)
        keys=[self.keys[j] for j in rng.integers(len(self.keys),size=4)]
        rows=[self.pool[j] for j in rng.integers(len(self.pool),size=4)]
        # Upstream cache is keyed by canonical SMILES, but its result may depend on atom order.
        with patch.object(fragmentation,'_frag_torsion_cache',{}):
            sm=[self.src.pose(r) for r in rows]
        return i,pack([self.graphs.get(k) for k in keys],True),pack(sm,False)

def transfer(item,dev):
    graph,aux=item
    check(graph.x.is_pinned() and graph.ref_pos.is_pinned(),'unpinned prefetch')
    graph=graph.to(dev,non_blocking=True)
    for row in aux:
        for k in ('hop','rl','rp'):row[k]=row[k].to(dev,non_blocking=True)
    return graph,[NS(**r) for r in aux]
def loss(net,inputs,alpha,geom):
    # Same formulas and per-example denominators as U1 pose() and P1 objective().
    # PyG graph collation happens before the pinned transfer in the four CPU workers.
    batch,meta=inputs
    d=net.denoiser
    refs=batch.ref_pos
    pc=batch.pocket_com
    y=d(batch)
    losses=d.compute_losses(y)
    finite(*losses.values())
    v=d.scaled_fragmented_loss(losses,y['num_fragments'],net.hp['fragment_scaling'])
    n=(2.*v['T_score']+.5*v['R_score']).mean()
    xyz=predicted_xyz(d,batch,y)
    finite(xyz)
    b=n.new_zeros(())
    cov=n.new_zeros(4)
    idx=0
    for j,(x,t) in enumerate(zip(meta,y['t'].tolist(),strict=True)):
        if t<=.25:
            lig=xyz[idx+x.P:idx+x.P+x.N]
            b=b+overlap(lig,refs[idx:idx+x.P]-pc[j],x)
            if alpha:cov=cov+terms(lig,geom(x.key))
        idx+=x.n
    check(len(meta)==4 and idx==len(xyz),'batch layout')
    total=n+BONDI*(b/4)
    if alpha:total=total+alpha*(cov/4).sum()
    finite(n,b,cov,total)
    return total

def calibrate(net,gs,pars,geom):
    ids=gs.sets['train']
    buckets=[[k for k in ids if gs.meta[k]['aa']==i] for i in (4,5,6)]
    rng=random.Random(SEED4)
    for b in buckets:rng.shuffle(b)
    keys=[]
    while len(keys)<32:
        for b in buckets:
            if b:keys.append(b.pop())
    results=[]
    net.train()
    for j in range(8):
        sub=keys[j*4:j*4+4]
        xs=[gs.get(k) for k in sub]
        for x in xs:x.constants=geom(x.key)
        seed_everything(SEED4+90000+j)
        _,native,_,cov,n=objective(net,xs,1.,BONDI,[.12,.20]*2)
        check(n==4,'low noise')
        ng=norm(torch.autograd.grad(native,pars,retain_graph=True))
        cg=norm(torch.autograd.grad(cov.sum(),pars))
        check(math.isfinite(ng+cg),'nonfinite calibration')
        check(min(ng,cg)>0,'zero calibration')
        results.append(dict(keys=sub,aa=[x.aa for x in xs],native=ng,cov=cg))
    raw=math.sqrt(sum(r['cov']**2 for r in results)/sum(r['native']**2 for r in results))
    return dict(alpha=.25/raw,rms_ratio=.25,raw=raw,t=[.12,.20]*2,pairs=results)
def config(a,cal):
    return dict(checkpoint_sha256=SHA,ema_sha256=SIGMA_SHA,split_sha=sha(R/'SPLIT_AUDIT.json'),
        seed=SEED4,grid=read(P2/'CONFIG.json')['grid'],backbone_tensors=948,heads_trainable=0,
        arm='Bplus_NoInter',ligand_ligand_interactions=False,A3=False,official_access=False,
        training=dict(steps=6000,optimizer='AdamW',lr=[3e-5,3e-6],warmup=400,cosine=5600,
            weight_decay=.01,clip=1.,ema=.995,micro=4,order=['short_peptide','SM'],batch=8,
            sampling='uniform with replacement, independent groups, numpy seed 642041+step',workers=4,
            pin_memory=True,persistent_workers=True,prefetch_factor=3,TF32=True,deterministic=False,AMP=False),
        loss=dict(native=[2.,.5],bondi=BONDI,threshold=.25,scale=.9,cov=['bond','angle13','omega','chiral']),
        calibration=cal,validation=dict(steps=list(range(0,6001,1000)),SM=[128,32],short=38,FP32=True,
            deterministic=True,selection='Both SM ratios <=1.05, then minimum peptide median RMSD and earlier step',
            fallback='P3 rule: minimum positive relative degradation sum on SM, diagnostic only'),
        evaluation=dict(models=['SigmaDock','U1','P3_EMA','P4_EMA'],seeds=PEP_SEEDS,sm_seeds=SM_SEEDS,
            case_ids=a['cases'],FP32=True,deterministic=True,bootstrap=[2000,642011],
            protection='relative hit2 >=0.95 and median <=1.05 versus U1 plus both validation gates',
            route1='median <=3 A and hit2 >=35%, paired CI better than P3 for both, SM retained',
            route2='median >4 A or hit2 <20%, data-scale claim requires 10000 admissible ProtFrag examples',
            contingency='intermediate or inadequate data scale: no causal attribution'))
@torch.no_grad()
def validate_step(net,gs,src,cfg,step,base):
    precision(False)
    net.eval()
    status('VALIDATING',step=step)
    with patch.object(fragmentation,'_frag_torsion_cache',{}):
        v=validate(net,src,step)
    sm={k:v[k] for k in ('pose','trajectory')}
    if step==0:
        u=read(H/'DECISION_LOCK.json')['best']['joint']
        check(max(abs(sm[k]-u[k]) for k in sm)<1e-4,'validation parity')
    ex=[gs.get(k) for k in gs.sets[SHORT]]
    seed_everything(RUN+80000)
    val=[float(pose(net,ex[i:i+2])[0]) for i in range(0,len(ex),2)]
    rows=[peptide(net,x,RUN+80000+i,cfg['grid'])[0] for i,x in enumerate(ex)]
    check(len(rows)==38,'validation count')
    pep=dict(pose=statistics.mean(val),median=statistics.median(q['rmsd'] for q in rows),
             hit2=statistics.mean(q['hit2'] for q in rows),soft=statistics.mean(q['soft'] for q in rows),
             omega=statistics.mean(q['omega'] for q in rows),flip=sum(q['flips'] for q in rows)/sum(q['centers'] for q in rows))
    ratios={k:sm[k]/(base['sm'][k] if base else sm[k]) for k in sm}
    eligible=step>0 and max(ratios.values())<=1.05
    return dict(step=step,sm=sm,sm_ratios=ratios,pep=pep,eligible=eligible,FP32=True,
                estimator='EMA' if step else 'U1',reason='reference' if not step else 'pass' if eligible else 'SM above 1.05')


def fit(dev,audit):
    start=time.time()
    safe.PHASE='train'
    precision(False)
    fixed(U1,SHA)
    gs=Graphs('cpu')
    src=source()
    check(len(gs.sets['train'])>=32 and digest(src.rows['val_select'][:128])==audit['sm']['validation_digest'],'pools')
    seed_everything(SEED4)
    net=network(dev)
    pars=trainable(net)
    @lru_cache(None)
    def geom(key):
        x=gs.get(key)
        check(key in train_ids and not x.ix['ring_cuts'] and x.source in ('pepbench','ProtFrag'),'training graph')
        return constants(x,dev)
    train_ids=set(gs.sets['train'])
    cfgpath=R/'CONFIG.json'
    cal=read(cfgpath)['calibration'] if cfgpath.exists() else calibrate(net,gs,pars,geom)
    cfg=config(audit,cal)
    pin(cfgpath,cfg)
    alpha=cal['alpha']
    status('CALIBRATED',alpha=alpha)
    opt=torch.optim.AdamW(pars,lr=3e-5,weight_decay=.01,fused=True)
    ema=[p.detach().clone() for p in pars]
    progress=W/'progress.pt'
    first=0;curves=[];hist=[];val_seconds=[]
    if progress.exists():
        v=torch.load(progress,map_location='cpu',weights_only=False)
        check(v['config']==sha(cfgpath),'resume config')
        net.load_state_dict(v['net'],strict=True);opt.load_state_dict(v['opt'])
        with torch.no_grad():
            for p,x in zip(ema,v['ema'],strict=True):p.copy_(x)
        first=v['step'];curves=v['curves'];hist=v['history'];val_seconds=v['val_seconds'];start=v['start']
        del v
        status('RESUME',step=first)
    def store(step):
        save(progress,dict(step=step,config=sha(cfgpath),net=net.state_dict(),opt=opt.state_dict(),ema=ema,
                           curves=curves,history=hist,start=start,val_seconds=val_seconds))
        write(MONITOR,''.join(json.dumps(v,allow_nan=False)+'\n' for v in curves))
    def val(step):
        t=time.monotonic()
        copy=[p.detach().clone() for p in pars]
        with torch.no_grad():
            for p,e in zip(pars,ema,strict=True):p.copy_(e)
        v=validate_step(net,gs,src,cfg,step,curves[0] if curves else None)
        if step:
            path=W/f'ema_{step}.pt'
            save(path,dict(hp=net.hp,model=net.state_dict(),step=step,config=sha(cfgpath)))
            v['sha256']=sha(path)
        with torch.no_grad():
            for p,e in zip(pars,copy,strict=True):p.copy_(e)
        net.train();curves.append(v);val_seconds.append(time.monotonic()-t)
        store(step)
        status('VALIDATED',**v)
    if not curves or (first%1000==0 and curves[-1]['step']!=first):val(first)
    net.train()
    # No device tensors enter a DataLoader worker. Workers own the CPU graph cache.
    pre=time.monotonic()
    data=Mixed(src)
    loader=DataLoader(data,batch_size=None,sampler=range(first+1,6001),num_workers=4,pin_memory=True,
        persistent_workers=True,prefetch_factor=3,multiprocessing_context='fork',worker_init_fn=worker_init,
        collate_fn=raw,generator=torch.Generator().manual_seed(SEED4))
    iterator=iter(loader)
    status('PREFETCH',workers=loader.num_workers,pin=loader.pin_memory,persistent=loader.persistent_workers)
    precision(True)
    for i in range(first+1,6001):
        safe.STEP=i
        begin=time.monotonic()
        step,peptide_pack,anchor_pack=next(iterator)
        check(step==i,'prefetch order')
        ready=time.monotonic()
        seed_everything(SEED4+i)
        opt.param_groups[0]['lr']=rate(i)
        opt.zero_grad(set_to_none=True)
        a=loss(net,transfer(peptide_pack,dev),alpha,geom)
        (.5*a).backward()
        b=loss(net,transfer(anchor_pack,dev),0,None)
        (.5*b).backward()
        g=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
        check(g.item()>0,'zero gradient')
        if i==first+1:
            check(all(p.grad is not None for p in pars) and not any(
                p.grad is not None for p in net.parameters() if not p.requires_grad),'gradient routing')
            status('ACTIVE',step=i,trainable=len(pars),TF32=torch.backends.cuda.matmul.allow_tf32,
                   deterministic=torch.are_deterministic_algorithms_enabled(),first_wait=ready-pre)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema,pars,.005)
            blocks=pars+ema+[s[k] for s in opt.state.values() for k in ('exp_avg','exp_avg_sq')]
            finite(torch.stack(torch._foreach_norm(blocks)))
        hist.append([i,rate(i),float(a.detach()),float(b.detach()),float(g),ready-begin,time.monotonic()-begin])
        if i==1 or i%50==0:
            verify_ownership()
            avg=np.mean(hist[-50:],axis=0)
            status('TRAIN',step=i,ms=round(float(avg[-1])*1000,2),wait_ms=round(float(avg[-2])*1000,2),
                   pep=float(avg[2]),SM=float(avg[3]),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            store(i)
        if i%1000==0:
            val(i)
            if i<6000:precision(True)
    del iterator,loader
    precision(False)
    safe.STEP=None
    check(len(hist)==6000 and len(curves)==7,'schedule')
    best=min(curves[1:],key=rank)
    original=W/('ema_%s.pt'%best['step'])
    fixed(original,best['sha256'])
    shutil.copyfile(original,WEIGHT.with_suffix('.part'));WEIGHT.with_suffix('.part').replace(WEIGHT)
    fixed(WEIGHT,best['sha256']);fixed(U1,SHA)
    u=torch.load(U1,map_location='cpu',weights_only=False)['model']
    v=torch.load(WEIGHT,map_location='cpu',weights_only=False)['model']
    heads=[k for k in u if k.startswith(('linker_head.','editor_head.','deco_head.','bag_head.'))]
    check(len(heads)==248 and all(torch.equal(u[k],v[k]) for k in heads),'heads')
    write(W/'fit_time.json',dict(start=start,end=time.time(),validation_seconds=val_seconds,
          peak_GiB=torch.cuda.max_memory_allocated()/2**30,update_seconds=sum(z[-1] for z in hist),
          loader_wait_seconds=sum(z[-2] for z in hist)))
    pin(LOCK,dict(selected=best,eligible=[r['step'] for r in curves if r['eligible']],head_state_equal=len(heads),
        sha256=sha(WEIGHT),config=sha(cfgpath),curves=sha(MONITOR),diagnostic_only=not best['eligible'],
        weights='.work/'+WEIGHT.name,before_blind=True))
    status('LOCKED',step=best['step'],eligible=best['eligible'])
    gs.get.cache_clear()
    geom.cache_clear()
