from valid30 import *

def validate_lock():
    verify()
    g=read('GATE0.json')
    check(g['passed'] and g['step']==0 and g['canaries']==6 and g['frozen_changed']==0,'gate')
    for k,file in [('split','SPLIT_AUDIT.json'),('config','CONFIG.json'),('code','code/gate.sha256'),('frozen_sha','FROZEN_SHA256.json')]:
        fixed(R/file,g[k])
    return g

def select(curve):
    check([v['step'] for v in curve]==list(range(0,4001,500)),'incomplete validation')
    limit=1.02*curve[0]['vl1_linker_loss']
    ok=[v for v in curve[1:] if v['vl1_linker_loss']<=limit]
    if not ok:return None
    best=min(v['vl2_linker_loss'] for v in ok)
    return min((v for v in ok if v['vl2_linker_loss']-best<.001),key=lambda v:(-v['vl2_edge_f1'],v['step']))

def lr(j):return .00015*(j/200 if j<=200 else .1+.45*(1+math.cos(math.pi*(j-200)/3800)))

def run():
    gate=validate_lock()
    check(not (R/'DECISION_LOCK.json').exists(),'locked')
    dev=device('fit30')
    seed_everything(642011)
    src=Data()
    ev=GridEval(src)
    precision(False)
    m=load(dev)
    ts=grid()
    frozen=read('FROZEN_SHA256.json')
    check(frozen==fingerprint(m.state_dict()),'start')
    params=train_mode(m)
    head=m.linker_head
    opt=torch.optim.AdamW(params,lr=.00015,weight_decay=.01)
    def snapshot():return {k:v.clone() for k,v in head.state_dict().items()}
    ema=snapshot()
    check(all(x.is_floating_point() for x in ema.values()),'EMA buffers')
    s=0;trace=[];secs=0.
    meta=dict(gate=sha(R/'GATE0.json'),code=sha(R/'code/fit.sha256'),vl2_seed='842031 + 1000 * refresh + batch_start',
        vl2_batch=8,vl2_times=[ts[k] for k in ev.ix],port_dir_acc='pooled predicted endpoints cosine >= 0.35',
        forest_floor=-4.59511985,training_steps=4000,checkpoint_interval=50)
    pin('TRAIN_LOCK.json',meta)
    idx=TMP/'progress.json'
    if idx.exists():
        q=read(idx)
        f=TMP/q['file']
        fixed(f,q['sha256'])
        doc=torch.load(f,map_location='cpu',weights_only=False)
        s=doc['step']
        check(doc['meta']==meta and s==q['step'] and 0<s<=4000,'resume')
        head.load_state_dict(doc['raw'])
        opt.load_state_dict(doc['opt'])
        ema={k:v.to(dev) for k,v in doc['ema'].items()}
        trace=doc['trace'];secs=doc['seconds']
        status('RESUME',step=s)
    curve=read('VALIDATION.json') if (R/'VALIDATION.json').exists() else []
    check([v['step'] for v in curve]==list(range(0,500*len(curve),500)) and (not curve or curve[-1]['step']<=s),'curve')
    for v in curve[1:]:fixed(TMP/v['file'],v['sha256'])
    from prefetch30 import Ahead
    queue=Ahead(src,s+1,4000) if s<4000 else None
    for j in range(s,4001):
        if j>s:
            start=time.monotonic()
            rate=lr(j)
            opt.param_groups[0]['lr']=rate
            loss,norm,com,t,ks=update(m,queue,j,ts,params,opt)
            for key,w in head.state_dict().items():ema[key].lerp_(w,.005)
            torch.cuda.synchronize()
            secs+=time.monotonic()-start
            check(secs<=6000,'100 minute training budget')
            trace.append([j,rate,loss,norm,np.bincount(com,minlength=3).tolist(),float(min(t)),float(max(t)),ks])
            if j%50==0:
                owner()
                f=TMP/f'state_{(j//50)%2}.pt'
                atomic_save(f,dict(meta=meta,step=j,raw=head.state_dict(),opt=opt.state_dict(),ema=ema,trace=trace,seconds=secs))
                write(idx,dict(step=j,file=f.name,sha256=sha(f)))
                status('TRAIN',step=j,loss50=float(np.mean([v[2] for v in trace[-50:]])),seconds=secs)
        if j%500==0 and len(curve)==j//500:
            owner()
            raw=snapshot()
            head.load_state_dict(ema)
            check(fingerprint(m.state_dict())==frozen,'frozen changed')
            if j:
                path=TMP/f'ema_{j}.pt'
                atomic_save(path,dict(model=m.state_dict(),hp=m.hp,step=j))
            v=ev.evaluate(m,j)
            if not j:check(abs(v['vl1_linker_loss']-gate['VL1'])<1e-6,'Gate VL1 changed')
            else:v.update(file=path.name,sha256=sha(path))
            curve.append(v)
            write('VALIDATION.json',curve)
            status('VALID',step=j,vl1=v['vl1_linker_loss'],vl2=v['vl2_linker_loss'],f1=v['vl2_edge_f1'])
            head.load_state_dict(raw)
        if j==s or j%500==0:
            precision(True)
            params=train_mode(m)
    if queue:queue.close()
    check(len(trace)==4000 and all(t[0]==i+1 for i,t in enumerate(trace)),'trace')
    write('FIT_STATS.json',dict(steps=len(trace),seconds=secs,batch_size=16,CD=48000,GEOM=16000,
        components=np.sum([v[4] for v in trace],axis=0).tolist(),min_time=min(v[5] for v in trace),max_time=max(v[6] for v in trace),
        high_k=sum(k>=7 for v in trace for k in v[-1])))
    winner=select(curve)
    check(winner,'no eligible EMA, dev prohibited')
    f=TMP/winner['file']
    fixed(f,winner['sha256'])
    w=torch.load(f,map_location='cpu',weights_only=False)
    check(w['step']==winner['step'] and fingerprint(w['model'])==frozen,'locked state')
    pin('DECISION_LOCK.json',dict(eligible=True,step=w['step'],file=f.name,sha256=sha(f),training=sha(R/'TRAIN_LOCK.json'),
        config=gate['config'],vl1_max=curve[0]['vl1_linker_loss']*1.02,curve_sha256=sha(R/'VALIDATION.json'),
        nonlinker_manifest_sha256=gate['frozen_sha'],nonlinker_count=len(frozen),selection=read('CONFIG.json')['selection']))
    status('LOCKED',step=w['step'])

if __name__=='__main__':run()
