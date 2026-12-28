from b1 import *
import torch.distributed as dist
from scipy.spatial.transform import Rotation
from control import UUID,ownership
from stream import precision as mode
GiB=2**30

def precision(training):
    mode(training)
    for k in ('flash','mem_efficient','cudnn'):getattr(torch.backends.cuda,'enable_'+k+'_sdp')(training and k!='cudnn')
    torch.backends.cuda.enable_math_sdp(True)

def memory(rank):
    ownership(rank)
    free,_=torch.cuda.mem_get_info()
    v=dict(free=free/GiB,allocated=torch.cuda.max_memory_allocated()/GiB,reserved=torch.cuda.max_memory_reserved()/GiB)
    check(v['free']>=12 and v['reserved']<=65,'memory reserve')
    return v

def init(rank):
    ownership(rank)
    check(os.environ['CUDA_VISIBLE_DEVICES']==','.join(UUID.values()) and torch.cuda.device_count()==3,'isolation')
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    p=torch.cuda.get_device_properties(device)
    u=list(UUID.values())[rank]
    check('GPU-'+str(p.uuid).removeprefix('GPU-')==u,'device mapping')
    torch.cuda.set_per_process_memory_fraction(64*GiB/p.total_memory,device)
    precision(False)
    check(torch.arange(5.,device=device).square().sum()==30,'self test')
    write(TMP/f'device{rank}.json',dict(pid=os.getpid(),rank=rank,uuid=u,physical=list(UUID)[rank],memory=memory(rank)))
    print('GPU_SELFTEST',rank,u,os.getpid(),flush=True)
    dist.init_process_group('nccl',device_id=device,timeout=datetime.timedelta(minutes=30))
    return device

def gather(x):
    out=[None]*3
    dist.all_gather_object(out,x)
    return out

@torch.no_grad()
def features(net,x):
    _,(f,),(h,)=net.production([x])
    finite(f,h)
    return f,h

def se3(net,x,rng):
    tests=[]
    for flag in [0,1]:
        annotate(x,rng,flag)
        x.time=torch.tensor(.12)
        ref,h=features(net,x)
        for _ in range(3):
            q=torch.from_numpy(Rotation.random(random_state=rng).as_matrix())
            t=torch.from_numpy(rng.normal(size=3)*3)
            a,b=features(net,map_obs(x,lambda v:v.double()@q+t))
            tests.append(dict(mixed=flag,force=(a-ref@q.to(ref)).abs().max().item(),scalar=(b-h).abs().max().item()))
    return tests

def calibrate(net,src,large,rank):
    rows=[]
    params=[p for p in net.backbone.parameters() if p.requires_grad]
    denom=sum(p.numel() for p in params)
    for i in range(rank,8,3):
        rng=np.random.default_rng(931+i)
        xs=[src.example(r,rng) for r in large[2*i:2*i+2]]
        seed_everything(9211+i)
        losses=pose_loss(net,xs,[.12,.20])
        vals=[]
        for j,l in enumerate(losses):
            gs=torch.autograd.grad(l,params,retain_graph=j!=2,allow_unused=True)
            rms=torch.sqrt(torch.stack([g.detach().square().sum() for g in gs if g is not None]).sum()/denom)
            finite(rms)
            vals.append(rms.item())
        rows.append(dict(index=i,k=[x.nfrag for x in xs],rms=vals))
    allrows=sorted(sum(gather(rows),[]),key=lambda v:v['index'])
    a,b,c=np.sqrt(np.mean(np.square([r['rms'] for r in allrows]),axis=0))
    check(len(allrows)==8 and min(a,b,c)>0,'loss calibration')
    return dict(times=[.12,.20],rows=allrows,seam=.2*a/b,bondi=.1*a/c)

def combined(losses,coeff):
    a,b,c=losses
    return a+coeff['seam']*b+coeff['bondi']*c

def probe(net,src,ex,rows,coef,amp):
    net.zero_grad(set_to_none=True)
    net.train()
    net.amp=amp
    seed_everything(8267)
    loss=combined(pose_loss(net,ex,[.12,.20]),coef)
    loss.backward()
    values=[loss.detach()]
    for i,(task,w) in enumerate(AUX.items()):
        x=w*auxiliary(net,src,task,rows,102+i,probe=True)
        x.backward()
        values.append(x.detach())
    names,params=zip(*[(k,p) for k,p in net.named_parameters() if p.requires_grad])
    norms=torch.stack([p.grad.norm() if p.grad is not None else loss.new_zeros(()) for p in params])
    finite(norms,*values)
    bad=[n for n,g in zip(names,norms.tolist()) if g==0]
    return torch.stack(values),norms,bad

def gate(src,device,rank):
    precision(False)
    seed_everything(642061)
    rng=np.random.default_rng(642061+rank)
    # Calibrate on independent samples. Stress largest available ten-fragment crystal graphs.
    large=[r for r in src.full if 7<=r['k']<=10]
    rng0=np.random.default_rng(642061)
    rng0.shuffle(large)
    extreme=sorted([r for r in large if r['k']==10 and r.get('P')],key=lambda r:-r['P'])
    check(len(extreme)>=8,'k10 rows')
    x=src.example(extreme[0],rng)
    x.time=torch.tensor(.12)
    net=UnifiedModel.load(U1,device)
    net.denoiser.diffuser._so3_diffuser.set_device(device)
    from frames import canonical
    graph,t=net.inputs([canonical(x)[0]])
    @torch.no_grad()
    def replay():
        seed_everything(642061)
        f,h=net(graph.clone(),t,return_both=True)
        finite(f,h)
        return f.clone(),h.clone()
    def delta(a,b):return [(u-v).abs().max().item() for u,v in zip(a,b)]
    cold=replay()
    raw=replay()
    repeat=replay()
    net.requires_grad_(True)
    trainable_u1=replay()
    attach(net).eval().requires_grad_(False)
    new=replay()
    net.requires_grad_(True)
    thaw=replay()
    diffs=dict(cold=delta(cold,raw),repeat=delta(raw,repeat),anchor=delta(raw,new),thaw=delta(trainable_u1,thaw),u1_frozen_vs_trainable=delta(raw,trainable_u1))
    write(TMP/f'parity{rank}.json',diffs)
    print('PARITY',diffs,flush=True)
    step0=max(diffs['repeat']+diffs['anchor']+diffs['thaw'])
    check(all(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)) for a,b in [*zip(raw,new),*zip(trainable_u1,thaw)]),'byte parity')
    check(step0==0.,'step0 mismatch')
    write(TMP/f'verified_parity{rank}.json',diffs)
    print('STEP0',rank,step0,flush=True)
    trainable(net)
    same=replay()
    check(all(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)) for a,b in zip(trainable_u1,same)),'freeze changed forward')
    coef=calibrate(net,src,large,rank)
    write(TMP/f'calibration{rank}.json',coef)
    allow_bf16(net)
    ex=[src.example(r,rng,1) for r in extreme[:2]]
    rows=src.largest[:6]
    check(len(rows)==6,'CD k10')
    v,g,bad=probe(net,src,ex,rows,coef,False)
    write(TMP/f'gradient{rank}.json',dict(tensors=len(g),zero=bad,values=v.tolist(),rms=g.tolist()))
    check(not bad,'zero gradients '+str(bad[:30]))
    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt=torch.optim.AdamW(net.parameters(),lr=5.5e-5,weight_decay=.01)
    opt.step()
    symmetry=se3(net.eval(),x,rng)
    check(max(max(r['force'],r['scalar']) for r in symmetry)<1e-4,'SE3')
    del net,opt
    torch.cuda.empty_cache()
    net=trainable(load(device))
    allow_bf16(net)
    precision(True)
    tried={}
    try:
        va,ga,zeros=probe(net,src,ex,rows,coef,True)
        tried.update(loss_rel=float(((va-v).abs()/v.abs().clamp_min(1e-6)).max()),grad_rel=float((ga-g).norm()/g.norm()),zero=zeros)
        tried['passed']=not zeros and tried['grad_rel']<.10 and tried['loss_rel']<.05
    except torch.cuda.OutOfMemoryError:raise
    except (RuntimeError,ValueError) as e:
        if 'cuda error' in str(e).lower():raise
        tried.update(passed=False,error=str(e)[:300])
    flags=gather(tried)
    net.amp=all(t['passed'] for t in flags)
    tests=[]
    for n in [6,8]:
        if n==8 and max(max(m['reserved'],m['allocated']*1.4) for m in measures)>=52:break
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        xs=[src.example(r,rng,i%2) for i,r in enumerate(extreme[:n])]
        seed_everything(543+rank)
        loss=combined(pose_loss(net,xs,[.12]*n),coef)
        loss.backward()
        for i,(name,w) in enumerate(AUX.items()):
            (w*auxiliary(net,src,name,src.largest[:n],733+i)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        measures=gather(memory(rank))
        tests.append(dict(n=n,k=[x.nfrag for x in xs],P=[x.P for x in xs],memory=measures))
        print('STRESS',rank,tests[-1],flush=True)
    local=dict(step0=step0,se3=symmetry,grad_tensors=len(g),zero=bad,dummy_max=max(x.alignment for x in xs))
    gates=gather(local)
    cfg=dict(devices=list(UUID.values()),frozen=read('FULL_THAW_AUDIT.json')['zero'],trainable=1120,steps=6000,warmup=300,bb=5.5e-5,heads_anchor=2.4e-4,ema=.996,decay=.01,clip=1.,floor=.1,
             calibration=coef,bf16=net.amp,n=tests[-1]['n'],interval=1000,weights=AUX,p_anchor=.3,
             pocket_A=10,jitter_A=.75,split_sha=sha(R/'SPLIT_AUDIT.json'),input_sha=sha(R/'INPUT_LOCK.json'),
             selection='V1 pose and trajectory <= 1.05 x U1, minimize .5 V2 median RMSD + .5 V3 mean free RMSD, earliest tie, no fallback',
             code=sha(R/'CODE_LOCK.json'),seed=642061)
    if rank==0:
        pin('CONFIG.json',cfg)
        write('GATE0.json',dict(passed=True,workers=gates,autocast=flags,stress=tests,config=sha(R/'CONFIG.json')))
    dist.barrier()
    return cfg
