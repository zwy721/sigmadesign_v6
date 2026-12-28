"""Synchronous replicas with one gradient reduction per global optimizer step."""
from validation31 import *
from decision31 import *
from batch31 import stream,recheck

def run():
    cfg=approved()
    check(not (R/'DECISION_LOCK.json').exists() and WORLD==1 and IDS[0] in cfg["devices"],'locked or wrong GPU')
    from serial31 import serial_step as step
    dev=device('serial31')
    seed_everything(642011)
    precision(False)
    src=Pool()
    m=load(dev)
    params=enable(m)
    m.eval()
    ts=grid()
    frozen=read('FROZEN_SHA256.json')|read('GATE0.json')['new_constant_buffers']
    check(frozen==fingerprint(m.state_dict()) and list(params)==cfg['trainable'],'start')
    opt=torch.optim.AdamW(list(params.values()),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    def snapshot():return {k:p.detach().clone() for k,p in params.items()}
    @torch.no_grad()
    def install(values):
        check(set(values)==set(params),'trainable keys')
        for k,p in params.items():p.copy_(values[k])
    ema=snapshot()
    limit=cfg['epochs_steps']
    s=0;trace=[];secs=0.
    meta=dict(gate=sha(R/'GATE0.json'),code=sha(R/'code/fit.sha256'),world=cfg["world"],steps=limit,
        vl2_seed='842031+1000*k+i',checkpoint_interval=25,validation_interval=500,
        gradient_reduction='all_reduce mean then clip',selection=cfg['selection'])
    idx=TMP/'progress.json'
    if not RANK:pin('TRAIN_LOCK.json',meta)
    if idx.exists():
        q=read(idx)
        f=TMP/q['file']
        fixed(f,q['sha256'])
        doc=torch.load(f,map_location='cpu',weights_only=False)
        s=doc['step']
        check(doc['meta']==meta and s==q['step'] and 0<s<=limit,'resume')
        install(doc['raw'])
        opt.load_state_dict(doc['opt'])
        ema={k:v.to(dev) for k,v in doc['ema'].items()}
        trace=doc['trace'];secs=doc['seconds']
        status('RESUME',step=s)
    check(s>=1500 and cfg['world']==2 and limit==4000,'resume source')
    write(TMP/f"resume_{s}_{os.getpid()}.json",dict(step=s,uuid=CARDS[IDS[0]],code=sha(R/'code/resume.sha256'),state=q))
    curve=read('VALIDATION.json') if (R/'VALIDATION.json').exists() else []
    check([v['step'] for v in curve]==list(range(0,500*len(curve),500)) and (not curve or curve[-1]['step']<=s),'curve')
    for v in curve[1:]:fixed(TMP/v['file'],v['sha256'])
    sync31.join()
    sync31.verify_same(params)
    if not (R/'LOADER_AUDIT.json').exists():
        check(s==0,'missing loader audit')
        recheck(src,params,m,ts,cfg)
        precision(False)
    audit=read('LOADER_AUDIT.json')
    check(audit['passed'] and audit['fit']==meta['code'] and audit['gate']==meta['gate'],'loader lock')
    if curve:check(read(TMP/'val_input_0.json')==dict(weights='base',gate=meta['gate']),'unmodified validation')
    ev=GridEval(src) if not RANK else None
    data=None
    for j in range(s,limit+1):
        if j>s:
            if data is None:data=iter(stream(src,s+1,limit+1))
            t0=time.monotonic()
            rate=cfg['lr']*(j/300 if j<=300 else .1+.45*(1+math.cos(math.pi*(j-300)/(limit-300))))
            opt.param_groups[0]['lr']=rate
            k,xs,ys=next(data)
            check(k==j,'data order')
            loss,extra,norm=step(m,src,j,ts,params,opt,cfg['calibration'],(xs,ys))
            for key,w in params.items():ema[key].lerp_(w.detach(),1-cfg['EMA'])
            torch.cuda.synchronize()
            secs+=time.monotonic()-t0
            trace.append([j,rate,loss,extra,norm,np.bincount([x.mode for x in xs],minlength=3).tolist()])
            if j%25==0:
                owner()
                sync31.verify_same(params)
                measures=sync31.gather(np.mean([r[2:5] for r in trace[-25:]],axis=0).tolist())
                if not RANK:
                    f=TMP/f'state_{(j//25)%2}.pt'
                    atomic_save(f,dict(meta=meta,step=j,raw=snapshot(),opt=opt.state_dict(),ema=ema,trace=trace,seconds=secs))
                    write(idx,dict(step=j,file=f.name,sha256=sha(f)))
                    status('TRAIN',step=j,losses_norm=np.mean(measures,axis=0).tolist(),seconds=secs)
        if j%500==0:
            sync31.verify_same(ema)
            check(fingerprint(m.state_dict())==frozen,'frozen changed')
            if not RANK and len(curve)==j//500:
                owner()
                raw=snapshot()
                install(ema)
                name='base'
                if j:
                    path=TMP/f'ema_{j}.pt'
                    if path.exists():
                        prior=torch.load(path,map_location='cpu',weights_only=False)
                        check(prior['step']==j and all(torch.equal(v.cpu(),prior['model'][k]) for k,v in m.state_dict().items()),'resume EMA mismatch')
                        del prior
                    else:atomic_save(path,dict(model=m.state_dict(),hp=m.hp,step=j))
                    name=sha(path)
                pin(TMP/f'val_input_{j}.json',dict(weights=name,gate=meta['gate']))
                v=validate(m,src,ev,j)
                if j:v.update(file=path.name,sha256=name,eligible=eligible(v,curve[0]))
                curve.append(v)
                write('VALIDATION.json',curve)
                status('VALID',step=j,score=v['score'],eligible=v.get('eligible'))
                install(raw)
            sync31.sync()
        if j==s or j%500==0:precision(True)
    sync31.finish()
    if RANK:return
    check(len(trace)==limit and all(t[0]==i+1 for i,t in enumerate(trace)),'trace')
    write('FIT_STATS.json',dict(steps=len(trace),seconds=secs,pose=16*limit,linker=8*limit,
        modes=np.sum([r[5] for r in trace],axis=0).tolist(),frozen_changed=0,initial_replicas=2,serial_from=1501,logical_shards=2))
    best=winner(curve)
    d=dict(eligible=bool(best),validation=sha(R/'VALIDATION.json'),training=sha(R/'TRAIN_LOCK.json'),
        config=sha(R/'CONFIG.json'),selection=cfg['selection'],frozen=sha(R/'FROZEN_SHA256.json'),frozen_changed=0)
    if best:
        f=TMP/best['file']
        w=torch.load(f,map_location='cpu',weights_only=False)
        check(w['step']==best['step'] and fingerprint(w['model'])==frozen,'locked state')
        d.update(file=f.name,sha256=sha(f),step=w['step'],score=best['score'])
    else:d.update(step=None,decision='Fallback_Seal_B1',reason='No eligible EMA')
    pin('DECISION_LOCK.json',d)
    status('LOCKED',step=d['step'],eligible=d['eligible'])
if __name__=='__main__':run()
