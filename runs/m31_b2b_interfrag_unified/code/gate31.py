from objective31 import *
import inter31
from scipy.spatial.transform import Rotation
STATE={'passed':False,'stage':'admission','training_steps':0}
def section(label,**kw):
    STATE.update(kw,stage=label)
    write(TMP/'gate_progress.json',STATE)
    status(label)
def independent(g,actual):
    from scipy.spatial import cKDTree
    ids=torch.where((g.node_entity<=1)&g.mask&(g.x[:,0]>1))[0].cpu().tolist()
    pts=g.pos_t[ids].cpu().double().numpy()
    b=g.batch.tolist();f=g.frag_idx_map.tolist()
    ban={tuple(sorted(a)) for a in g.edge_index[:,(g.edge_entity==3)|(g.edge_entity==0)].T.tolist()}
    want={(ids[i],ids[j]) for i,j in cKDTree(pts).query_pairs(5/2.7) if b[ids[i]]==b[ids[j]] and f[ids[i]]!=f[ids[j]]}-ban
    check(set(map(tuple,actual.T.tolist()))==want|{(j,i) for i,j in want},'independent edge set')
def pb_graph():
    ids,pins=pb_panel()
    k=ids[-1]
    file=M27/'.work/G2/inputs'/k/'0/graph.pt'
    PB_FILES.add(str(file))
    fixed(file,pins[k+'/0'][0])
    return torch.load(file,map_location='cpu',weights_only=False)[0]
def instantiate(m,x,dev):
    d=m.denoiser
    batch=Batch.from_data_list([x.graph.clone()]).to(dev)
    p,t,r,n=d._get_initial_states(batch)
    g=d._update_batch(batch,p,p)
    return view(g,[x],d)[0],t,r

@torch.no_grad()
def parity(off,on,src,dev,large):
    sp=on.backbone.inter
    sp.max_residual=[]
    rows=[];ref=None;maxima=[]
    def compare(tag,g,t):
        independent(g,inter31.pairs(g))
        with torch.random.fork_rng(devices=[g.pos_t.device.index]):
            out=[]
            for m in [off,on]:
                torch.cuda.manual_seed(642031)
                y=m(g.clone(),t)
                finite(*y)
                out.append(y)
            f,h=[float((a-b).abs().max()) for a,b in zip(*out)]
        STATE['last_comparison']=dict(path=tag,n=sp.n,force=f,h=h)
        check(sp.n>0 and max(f,h)<=1e-5,'parity '+tag)
        check(len(sp.max_residual)==8,'eight messages')
        maxima.append(float(torch.stack(sp.max_residual).max()))
        sp.max_residual=[]
        check(max(maxima)==0.,'branch message')
        used=g.node_entity[sp.ix.flatten()].unique().tolist()
        rows.append(dict(path=tag,n=sp.n,force=f,h=h,entities=used,
            torsional=int((g.edge_entity==3).sum()),dummies=int((g.node_entity==2).sum())))
        print(rows[-1],flush=True)
    for i,name in enumerate(['full_cut','partial_cut','zero_cut']):
        x=src.example(large,None)
        n=len(x.cuts)
        hide(x,[[],list(range(0,n,2)),list(range(n))][i])
        z,t,r=instantiate(on,x,dev)
        if ref is None:ref=t,r
        err=max(float((q-p).abs().max()) for q,p in zip(ref,[t,r]))
        check(err<1e-5 and int((z.node_entity==2).sum())==2*(n-len(x.hidden)),'mask frame')
        check({tuple(sorted(pair)) for pair in z.edge_index[:,z.edge_entity==3].T.tolist()}==
            {tuple(sorted(pair[:2])) for j,pair in enumerate(x.cuts.tolist()) if j not in x.hidden},'visible endpoints')
        captured=[]
        def record(bb,args):captured.append((args[0].clone(),args[1].clone()))
        hook=off.backbone.register_forward_pre_hook(record)
        seed_everything(8401)
        try:vals=pose_loss(off,[x],[.05])
        finally:hook.remove()
        compare('pose_loss/'+name,*captured[0])
        sp.max_residual=None
        seed_everything(8401)
        test=pose_loss(on,[x],[.05])
        finite(*vals,*test)
        check(max(float((a-b).abs()) for a,b in zip(vals,test))<1e-5,'loss mismatch')
        rows[-1].update(frame_max=err,losses=list(map(float,test)))
        sp.max_residual=[]
        check(sp.n>0,'inactive pose')
    g=Batch.from_data_list([pb_graph()]).to(dev)
    d=off.denoiser
    p,T,R0,_=d._get_initial_states(g)
    seed_everything(551)
    pos=d._apply_transformations(p,g,T,R0,R0,T+.12*torch.randn_like(T))
    compare('PB30_G2',d._update_batch(g,p,pos),p.new_tensor([.12]))
    # Only real, preselected inputs. No output metrics or labels for Gate-0.
    rec=read(B/'DEV_K7_10_PANEL.json')['slots'][0]
    s0=Pool(dev=True)
    e=sampler.Sampler(s0,off,.79)
    precision(False)
    h,bag,sd=rec['pocket'],rec['bag'],rec['seed']
    torch.manual_seed(sd)
    folder=TMP/'gate_D2'
    s=e.sample(h,bag,s0.pocket(h),folder)
    prior=e.z.start(s.i,sd)
    seen=set()
    def capture(bb,args):
        g,t=args[:2]
        kind=active[-1]
        if kind not in seen and inter31.pairs(g).size(1)>0:
            # Compare two clones without recursion or perturbing the real sampler RNG.
            handle.remove()
            # move.advance registers per-step boundary-distance overrides on off.
            # Apply those exact closures to the same named modules of the replay.
            with contextlib.ExitStack() as ctx:
                overrides=[]
                for key,mod in off.backbone.distance_encoders.items():
                    for hook in mod._forward_pre_hooks.values():
                        ctx.callback(on.backbone.distance_encoders[key].register_forward_pre_hook(hook).remove)
                        overrides.append(key)
                if kind=='Sampler.forces':check(set(overrides)==set(e.z.basepath.move.names) and bool(overrides),'conditioned boundary hooks '+str(overrides))
                compare(kind,g,t)
                rows[-1]['boundary_overrides']=overrides
            seen.add(kind)
            if len(seen)<2:handles.append(bb.register_forward_pre_hook(pre))
    handles=[]
    def pre(bb,args):
        nonlocal handle
        handle=handles[-1]
        capture(bb,args)
    handle=off.backbone.register_forward_pre_hook(pre)
    handles.append(handle)
    # Scope the labels to the two production methods, even when the input has no virtual node.
    active=[]
    def wrapper(label,fn):
        def run(*a,**kw):
            active.append(label)
            try:return fn(*a,**kw)
            finally:active.pop()
        return run
    try:
        with patch.object(e,'forces',wrapper('Sampler.forces',e.forces)),patch.object(e,'predict',wrapper('Sampler.predict',e.predict)):
            e.simulate(s,sd,sampler.MAIN,folder,prior)
    finally:
        for h0 in handles:h0.remove()
    check(len(seen)==2,'D2 captures')
    sp.max_residual=None
    return rows,max(maxima)

def wake(m,src,params,large,dev,frozen):
    x=src.example(large,None)
    hide(x,range(len(x.cuts)))
    terminal={k for k in params if k.endswith('.net.6.weight')}
    opt=torch.optim.AdamW([params[k] for k in sorted(terminal)],lr=.0003,weight_decay=.01)
    log=[]
    for j in [0,1]:
        seed_everything(642411)
        m.zero_grad(set_to_none=True)
        vals=pose_loss(m,[x],[.13])
        loss=sum(vals)
        loss.backward()
        check(all(p.grad is None for k,p in m.named_parameters() if k not in params),'frozen gradients')
        norms={k:float(v.grad.norm()) for k,v in params.items() if v.grad is not None}
        log.append(norms);STATE['wake']=log
        check(len(norms)==41 and all(math.isfinite(q) for q in norms.values()),'finite grads')
        active={k for k,v in norms.items() if v>0}
        print('ACTIVE',j,len(active),flush=True)
        check(active==(set(params) if j else terminal),'wake')
        if not j:
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
    check(fingerprint(m.state_dict())==frozen,'frozen SHA')
    return log

import equivalence31 as eq

def calibrate(m,src,params,large):
    rows=[]
    for i in range(8):
        ex=[src.example(r,None) for r in large[2*i:2*i+2]]
        for j,x in enumerate(ex):
            mode=(2*i+j)%4
            if mode==2:hide(x,range(0,len(x.cuts),2))
            if mode==3:hide(x,range(len(x.cuts)))
        seed_everything(9211+i)
        vals=pose_loss(m,ex,[.12,.20])
        rms=[]
        for q,loss in enumerate(vals):
            gs=torch.autograd.grad(loss,list(params.values()),retain_graph=q<2,allow_unused=True)
            rms.append(math.sqrt(float(sum(v.square().sum() for v in gs if v is not None))/sum(p.numel() for p in params.values())))
        rows.append(rms)
    a,b,c=np.sqrt(np.mean(np.square(rows),axis=0))
    check(min(a,b,c)>0 and np.isfinite(rows).all(),'calibration')
    return dict(rms=rows,times=[.12,.20],seam=.2*a/b,bondi=.1*a/c,at='zero projections, 41 tensors')
def primary():
    verify()
    dev=device('gate31')
    seed_everything(642011);precision(False)
    src=Pool()
    off=load(dev)
    frozen=fingerprint(off.state_dict())
    pin('FROZEN_SHA256.json',frozen)
    m=load(dev)
    params=enable(m);m.eval()
    post=fingerprint(m.state_dict())
    added={'denoiser.model.distance_encoders.inter_fragments.'+k for k in
        ['cutoff_fn.p','cutoff_fn.r_max','bessel_fn.r_max','bessel_fn.prefactor']}
    check(post.keys()-frozen.keys()==added and all(post[k]==v for k,v in frozen.items()),'old frozen changed')
    STATE.update(new_constant_buffers={k:post[k] for k in sorted(added)},frozen_original=len(frozen))
    frozen=post
    check(set(params)=={n for n,p in m.named_parameters() if p.requires_grad} and
        fingerprint(m.state_dict())==frozen,'freeze')
    large=[r for r in src.full if 7<=r['k']<=10]
    np.random.default_rng(642061).shuffle(large)
    heavy=sorted([r for r in large if r['k']==10 and r.get('P')],key=lambda r:-r['P'])[:16]
    check(len(heavy)==16,'stress pool')
    section('PARITY',uuid=CARDS[IDS[0]],uuids=[CARDS[i] for i in IDS],start=W_SHA,rows=ROWS,canaries=boundary_tests(),trainable=list(params),numel=sum(p.numel() for p in params.values()))
    comparisons,maximum=parity(off,m,src,dev,heavy[0])
    zero=load(dev)
    enable(zero);zero.eval()
    section('CALIBRATION',parity=comparisons,max_branch_message=maximum)
    coef=calibrate(m,src,params,large)
    section('WAKE',calibration=coef)
    wake(m,src,params,heavy[0],dev,frozen)
    section('EQUIVARIANCE',frozen_changed=0)
    x=src.example(heavy[0],None)
    check(heavy[0]['sha']==read('GEOMETRY_AUDIT.json')['input_sha'],'original failing input')
    attributed=eq.attribute(off,zero,m,instantiate(m,x,dev)[0])
    section('NOISY_AND_PRODUCTION',equivariance_attribution=attributed)
    eq.strict(m,x,dev,STATE,off)
    section('STRESS')

def run():
    if not RANK:primary()
    sync31.join()
    dev=device('stress31')
    import gc
    gc.collect()
    src=Pool()
    seed_everything(642011)
    precision(False)
    m=load(dev)
    params=enable(m)
    m.eval()
    progress=read(TMP/'gate_progress.json')
    check(progress['stage']=='STRESS','out of order')
    coef=progress['calibration']
    frozen=read('FROZEN_SHA256.json')|progress['new_constant_buffers']
    large=[r for r in src.full if 7<=r['k']<=10]
    np.random.default_rng(642061).shuffle(large)
    heavy=sorted([r for r in large if r['k']==10 and r.get('P')],key=lambda r:-r['P'])[:16]
    sync31.verify_same(params)
    precision(True)
    opt=torch.optim.AdamW(params.values(),lr=.0003,weight_decay=.01)
    ts=grid()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0=time.monotonic()
    result=step(m,src,31000,ts,params,opt,coef,draw(src,31000,heavy))
    torch.cuda.synchronize()
    stress=dict(seconds=time.monotonic()-t0,peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        k=10,pose=16,pose_micro=4,linker=8,mode='zero_cut',pocket_sizes=[r['P'] for r in heavy])
    stress.update(physical=IDS[RANK],uuid=CARDS[IDS[RANK]],local_pose=16//WORLD,local_linker=8//WORLD)
    stats=sync31.gather(stress)
    if not RANK:section('THROUGHPUT',stress=stats)
    check(max(stress['peak_GiB'],stress['reserved_GiB'])<48,'memory')
    loader=iter(stream(src,32000,32009))
    times_s=[]
    for j in range(32000,32009):
        t0=time.monotonic()
        k,xs,ys=next(loader)
        check(k==j,'data order')
        step(m,src,j,ts,params,opt,coef,(xs,ys))
        torch.cuda.synchronize()
        times_s.append(time.monotonic()-t0)
        print('MIXED',j,times_s[-1],flush=True)
    sync31.verify_same(params)
    times_s=np.max(sync31.gather(times_s),axis=0).tolist()
    check(fingerprint(m.state_dict())==frozen,'freeze after stress')
    sync31.sync()
    sync31.finish()
    if RANK:return
    sec=float(np.mean(times_s[1:]))
    hours=sec*4000/3600
    section('TIMING',warmup=times_s[0],mixed_seconds=times_s[1:],seconds_per_step=sec,estimated_hours=hours)
    check(hours<=8 or (WORLD==1 and hours<=11),'timing outside approved budget')
    budget=4000 if hours<=8 else 3000
    STATE.update(steps=budget,estimated_selected_hours=budget*sec/3600)
    owner()
    cfg=dict(physical=list(map(int,IDS)),devices=IDS,uuid=CARDS[IDS[0]],uuids=[CARDS[i] for i in IDS],world=WORLD,raw_delta=.005,production_limit=1.e-4,estimated_hours_4000=hours,checkpoint=W_SHA,rows=ROWS,cutoff_A=5.,scale=2.7,
        code=sha(R/'code/gate.sha256'),split=sha(R/'SPLIT_AUDIT.json'),mask=sha(R/'V2_PARTIAL_MASK.json'),vl2=VHASH,
        trainable=list(params),calibration=coef,epochs_steps=budget,lr=.0003,lr_final=.00003,warmup=300,
        weight_decay=.01,clip=1.,EMA=.996,pose=16,pose_microbatch=4,linker=8,linker_reg=.25,loss_t_max=.35,
        topology=[.5,.25,.25],anchor=.30,validate_every=500,selection=dict(V1=[1.03,1.03,1.02],V2=1.90,V3=1.55,
        score='0.5 * (partial median RMSD + hidden seam), earlier on ties'),decision=dict(D1=69,conditional=.89,PB30=19,
        Growth_CD=14,Growth_crystal=22,D2=30,D2_alt=28,CI_lower_gt=0,bootstrap=[2000,642011]))
    pin('CONFIG.json',cfg)
    STATE.update(passed=True,stage='PASS',config=sha(R/'CONFIG.json'),frozen_sha=sha(R/'FROZEN_SHA256.json'))
    write('GATE0.json',STATE)
    status('GATE0_PASS',estimated_hours=hours)
if __name__=='__main__':
    try:run()
    except Exception as e:
        STATE.update(passed=False,reason=str(e),error=type(e).__name__)
        write(TMP/'worker_failure.json' if RANK else 'GATE0.json',STATE)
        raise
