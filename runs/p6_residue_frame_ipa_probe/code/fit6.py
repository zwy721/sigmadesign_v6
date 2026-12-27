"""Restartable per-arm fit. The only criterion is held-out selection-set median RMSD."""
from batch6 import *

from device6 import verify

def rate(i):
    return 1.e-4*i/600 if i<=600 else 5.e-6+4.75e-5*(1+math.cos(math.pi*(i-600)/15400))

@torch.no_grad()
def validate(net,gs,step,cfg):
    precision(False)
    net.eval()
    rows=[]
    for i,k in enumerate(gs.sets[VAL]):
        x=gs.get(k)
        safe.PHASE='infer'
        z=infer(net,x,RUN+80000+i,cfg['grid'])
        safe.PHASE='train'
        ca=z[x.geom[0]+1].double()
        rms=float((ca-gs.label(k).ca).square().sum(1).mean().sqrt())
        rows.append(dict(id=k,rmsd=rms,hit2=int(rms<2)))
    check(len(rows)==24,'selector')
    write(work()/f'val_{step}.json',rows)
    return dict(arm=ARM,step=step,median=statistics.median(r['rmsd'] for r in rows),
        hit2=statistics.mean(r['hit2'] for r in rows),FP32=True,ema=bool(step),time=time.time())

def update(net,pars,opt,ema,logical,micro,alpha,i,history):
    n=micro
    attempts=[]
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            vec=logical.backward(net,n,alpha)
            normval=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
            finite(normval,vec)
            check(normval.item()>0,'zero gradient')
            break
        except RuntimeError as exc:
            if not oom(exc):raise
            attempts.append(n)
            if n==1:
                write(work()/'oom_failed.json',dict(step=i,arm=ARM,attempts=attempts,**logical.describe()))
                raise
        cleanup(net,opt)
        n//=2
    if attempts:
        previous=sum(len(r['attempts']) for r in history if r['default']==micro)
        new=max(1,micro//2) if previous+len(attempts)>=5 else micro
        row=dict(arm=ARM,step=i,stage='train',default=micro,attempts=attempts,success=n,
                 new_default=new,accum=8//n,**logical.describe())
        history.append(row);write(work()/'recoveries.json',history)
        status('RETRY_SUCCESS',**{k:v for k,v in row.items() if k!='stage'})
        micro=new
    if i==1:
        check(all(p.grad is not None for p in pars) and all(p.grad is None for p in net.parameters() if not p.requires_grad),
              'gradient routing')
    opt.step()
    with torch.no_grad():
        torch._foreach_lerp_(ema,pars,.002)
        states=pars+ema+[s[k] for s in opt.state.values() for k in ('exp_avg','exp_avg_sq')]
        finite(torch.stack(torch._foreach_norm(states)))
    return micro,n,vec.tolist(),float(normval)

def fit(dev,arm):
    start=time.time()
    precision(False)
    cfg=read('CONFIG.json')
    cfgsha=sha(R/'CONFIG.json')
    d=work()
    fixed(d/'gate.json',cfg['arms'][arm]['gate_sha'])
    micro=cfg['arms'][arm]['micro']
    alpha=cfg['calibration']['alpha']
    gs=Pool()
    net=init(dev,arm)
    pars=[p for p in net.backbone.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(pars,lr=1.e-4,weight_decay=.01,fused=True)
    ema=[p.detach().clone() for p in pars]
    progress=d/'progress.pt'
    first=0;history=[];curves=[];val_time=[];events=[]
    if progress.exists():
        doc=torch.load(progress,map_location='cpu',weights_only=False)
        check(doc['arm']==arm and doc['config']==cfgsha,'resume context')
        net.load_state_dict(doc['model'],strict=True);opt.load_state_dict(doc['opt'])
        with torch.no_grad():
            for p,q in zip(ema,doc['ema'],strict=True):p.copy_(q)
        first=doc['step'];start=doc['start'];curves=doc['curves'];history=doc['history']
        val_time=doc['val_time'];micro=doc['micro'];events=doc['events']
        del doc
        status('RESUME',arm=arm,step=first)
    def store(i):
        save(progress,dict(arm=arm,step=i,config=cfgsha,start=start,model=net.state_dict(),opt=opt.state_dict(),ema=ema,
                           micro=micro,history=history,curves=curves,val_time=val_time,events=events))
        write(d/'curves.json',curves)
        write(d/'recoveries.json',events)
    def evaluate(i):
        t=time.monotonic()
        status('VALIDATING',arm=arm,step=i)
        opt.zero_grad(set_to_none=True)
        copy=[p.detach().clone() for p in pars]
        with torch.no_grad():
            for p,q in zip(pars,ema,strict=True):p.copy_(q)
        v=validate(net,gs,i,cfg)
        if i:
            dest=d/f'ema_{i}.pt'
            save(dest,dict(arm=arm,step=i,config=cfgsha,model=net.state_dict()))
            v['sha256']=sha(dest)
        with torch.no_grad():
            for p,q in zip(pars,copy,strict=True):p.copy_(q)
        curves.append(v)
        val_time.append(time.monotonic()-t)
        store(i)
        status('VALIDATED',result=v)
        net.train()
    if not curves or (first in STEPS and curves[-1]['step']!=first):evaluate(first)
    net.train()
    loader=DataLoader(gs,batch_size=None,sampler=range(first+1,16001),num_workers=4,pin_memory=True,
        persistent_workers=True,timeout=180,prefetch_factor=3,multiprocessing_context='fork',worker_init_fn=worker,
        collate_fn=passthrough,generator=torch.Generator().manual_seed(SEED5))
    iterator=iter(loader)
    precision(True)
    status('PREFETCH',arm=arm,workers=loader.num_workers,micro=micro,pin=loader.pin_memory)
    for i in range(first+1,16001):
        safe.STEP=i
        begin=time.monotonic()
        step,item=next(iterator)
        ready=time.monotonic()
        check(step==i and item[0].x.is_pinned() and item[0].ref_pos.is_pinned(),'prefetch order/pin')
        opt.param_groups[0]['lr']=rate(i)
        logical=LogicalBatch(net,item,SEED5+i)
        check(logical.keys==gs.plan[i-1],'sample order')
        micro,actual,vec,grad=update(net,pars,opt,ema,logical,micro,alpha,i,events)
        del logical,item
        history.append([i,rate(i),*vec,grad,actual,ready-begin,time.monotonic()-begin])
        if i==first+1 or i%50==0:
            verify()
            avg=np.mean(history[-50:],axis=0)
            status('TRAIN',arm=arm,step=i,loss=avg[2],grad=avg[9],micro=micro,
                   ms=round(avg[-1]*1000,2),wait_ms=round(avg[-2]*1000,3),peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        if i%100==0:store(i)
        if i%2000==0:
            evaluate(i)
            if i<16000:precision(True)
    del iterator,loader
    precision(False);safe.STEP=None
    check([r['step'] for r in curves]==STEPS and len(history)==16000,'schedule')
    best=min(curves[1:],key=lambda v:(v['median'],v['step']))
    path=d/f"ema_{best['step']}.pt"
    fixed(path,best['sha256']);fixed(CKPT,SIGMA_SHA)
    frozen={}
    if arm==ARMS[2]:
        native=native_model_state(read_native_checkpoint(CKPT),ema=True)
        v=torch.load(path,map_location='cpu',weights_only=False)['model']
        for k,p in net.backbone.named_parameters():
            if k.startswith('p6_'):continue
            raw=native[k].contiguous().numpy().tobytes()
            check(not p.requires_grad and raw==p.detach().cpu().contiguous().numpy().tobytes()==v['denoiser.model.'+k].contiguous().numpy().tobytes(),'changed tensor '+k)
            frozen[k]=hashlib.sha256(raw).hexdigest()
        check(len(frozen)==948,'frozen scope')
        write(d/'frozen.json',frozen)
    write(d/'timing.json',dict(start=start,end=time.time(),validation_seconds=val_time,
        peak_GiB=torch.cuda.max_memory_allocated()/2**30,update_seconds=sum(z[-1] for z in history),
        loader_wait_seconds=sum(z[-2] for z in history),final_micro=micro,actual_micro=dict(Counter(z[10] for z in history))))
    pin(d/'decision.json',dict(arm=arm,selected=best,config=cfgsha,sha256=best['sha256'],
        file=str(path.relative_to(W)),frozen_verified=len(frozen),curves=sha(d/'curves.json'),before_blind=True))
    status('LOCKED',arm=arm,step=best['step'])
