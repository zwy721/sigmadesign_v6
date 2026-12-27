"""One common calibration, production-frame symmetry, projection wake-up and allocator stress."""
from batch6 import *
from frames import map_obs
from scipy.spatial.transform import Rotation
import fcntl

def calibrate(dev,gs):
    with (W/'calibrate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=W/'calibration.json'
        if path.exists():return read(path)
        net=network(dev).train()
        net.backbone.requires_grad_(True)
        pars=list(net.backbone.parameters())
        rows=[]
        for j in range(8):
            # Avoid an outlier during reference calibration. Each batch uses all length strata.
            keys=next(k for k in gs.plan[j*12:j*12+12] if len({(gs.meta[s]['aa']-4)//3 for s in k})==3)
            logical=LogicalBatch(net,gs.pack(keys),SEED5+90000+j,[.12,.20]*4)
            def gradients(n):
                net.zero_grad(set_to_none=True)
                gn=gcov=None
                for i,b in logical.pieces(n):
                    _,native,v,_=logical.compute(net,b,i,1.)
                    u=torch.autograd.grad(native,pars,retain_graph=True,allow_unused=True)
                    w=torch.autograd.grad(v.sum(),pars,allow_unused=True)
                    u,w=([t if t is not None else torch.zeros_like(p) for t,p in zip(g,pars)] for g in (u,w))
                    if gn is None:gn,gcov=list(u),list(w)
                    else:torch._foreach_add_(gn,u);torch._foreach_add_(gcov,w)
                return norm(gn),norm(gcov)
            for n in [8,4,2,1]:
                try:
                    ng,cg=gradients(n)
                    break
                except RuntimeError as e:
                    if not oom(e) or n==1:raise
                cleanup(net)
            check(math.isfinite(ng+cg) and min(ng,cg)>0,'nonfinite or zero calibration')
            rows.append(dict(keys=keys,aa=[gs.meta[k]['aa'] for k in keys],native=ng,cov=cg,micro=n))
            status('CALIBRATE',index=j+1,native=ng,cov=cg)
        raw=math.sqrt(sum(q['cov']**2 for q in rows)/sum(q['native']**2 for q in rows))
        result=dict(batches=rows,alpha=.25/raw,raw_ratio=raw,weighted_ratio=.25,seed=SEED5+90000,
                    reference='SigmaDock_orig native, pooled RMS of 8 gradients across the 948 backbone tensors',times=[.12,.20]*4)
        pin(path,result)
        return result

@torch.no_grad()
def symmetry(net,gs,dev,compare=False):
    net.eval()
    rows=[]
    ref=network(dev) if compare else None
    rng=np.random.default_rng(SEED5)
    for j,aa in enumerate((6,9,12)):
        k=next(k for k in gs.sets['train'] if gs.meta[k]['aa']==aa)
        x=gs.get(k)
        verify_input(x)
        batch=Batch.from_data_list([x.graph.clone()]).to(dev)
        d=net.denoiser
        seed_everything(SEED5+j)
        pos,t0,r0,n=d._get_initial_states(batch)
        t,r=d.diffuser.sample_ref(aa,dev)
        check(t.shape==t0.shape and torch.allclose(r0,torch.eye(3,device=dev)),'pure prior')
        z=d._apply_transformations(pos,batch,t0,r0,r,t)
        old=SigmaDockDenoiser.get_fragment_mass_inertia(z,batch)
        fast=inertia(z,batch)
        check(all(torch.allclose(a,b,atol=1e-5,rtol=1e-5) for a,b in zip(old,fast)),'rigid inertia')
        obs=map_obs(x,lambda y:(z*SCALE).cpu().double()@x.axes.T+x.origin)
        obs.time=torch.tensor(.12)
        def predict(model,o):
            seed_everything(SEED5+j)
            _,(f,),(h,)=model.production([o])
            finite(f,h)
            return f.double().cpu(),h.double().cpu()
        f,h=predict(net,obs)
        if compare:
            f0,h0=predict(ref,obs)
            parity=dict(force=float((f-f0).abs().max()),scalar=float((h-h0).abs().max()))
            check(max(parity.values())<=1e-5,'Step-0 SigmaDock_orig parity '+str(parity))
        else:parity=None
        for i in range(3):
            Q=torch.from_numpy(Rotation.random(random_state=rng).as_matrix())
            shift=torch.from_numpy(10.*rng.normal(size=3))
            u,v=predict(net,map_obs(obs,lambda y:y@Q+shift))
            row=dict(id=k,aa=aa,trial=i,force=float((u-f@Q).abs().max()),scalar=float((v-h).abs().max()),SigmaDock_orig=parity)
            rows.append(row)
            check(max(row['force'],row['scalar'])<1.e-4,'SE(3) production '+str(row))
    return rows

def stress(net,gs,audit,alpha,arm):
    params={k:p for k,p in net.backbone.named_parameters() if p.requires_grad}
    new={k for k in params if k.startswith('p6_')}
    check(len(params)-len(new)==(0 if arm==ARMS[2] else 948-len(net.unreachable)),'native scope')
    head=[p for k,p in params.items() if k in new and ('.scalar.' in k or '.force.' in k or '.B.' in k or k=='p6_aa.weight')]
    check(all(not p.count_nonzero() for p in head),'nonzero initialization')
    # One disposable projection step is necessary before upstream layers can receive gradients.
    opt=torch.optim.AdamW(head,lr=1e-4,weight_decay=.01) if head else None
    passed=set();rows=[];recovery=[]
    def attempt(label,keys,trial,micro,tf32):
        precision(tf32)
        net.train();net.zero_grad(set_to_none=True)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        logical=LogicalBatch(net,gs.pack(keys),SEED5+70000+trial,[.12,.20]*4)
        begin=time.monotonic()
        v=logical.backward(net,micro,alpha)
        grads=[p.grad for p in params.values()]
        check(all(g is not None for g in grads),'unconnected parameter '+str([k for k,p in params.items() if p.grad is None]))
        norms=torch.stack(torch._foreach_norm(grads))
        finite(norms,v)
        active={n for n,x in zip(params,norms.tolist()) if x>0}
        passed.update(active)
        if opt and label=='long' and trial==0:
            torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
            opt.step()
        torch.cuda.synchronize()
        row=dict(label=label,attempt=trial,micro=micro,TF32=tf32,loss=v.tolist(),finite=len(params),
                 nonzero=len(active),new_nonzero=len(new&active),new_total=len(new),ms=1000*(time.monotonic()-begin),
                 peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                 **logical.describe())
        status('STRESS',batch=label,trial=trial,micro=micro,TF32=tf32,peak=row['peak_GiB'],active=len(active))
        return row
    def run(label,keys,trial,n,tf32):
        try:row=attempt(label,keys,trial,n,tf32)
        except RuntimeError as exc:
            if not oom(exc):raise
            row=dict(label=label,attempt=trial,micro=n,TF32=tf32,oom=True,ids=keys,
                     peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            recovery.append(dict(arm=arm,stage='gate',**row))
        rows.append(row)
        cleanup(net)
        write(work()/'stress.json',rows)
        return 1.e6 if row.get('oom') else row['peak_GiB']
    stress_sets=audit['stress']
    def worst(n):
        return max(run(label,stress_sets[label],j,n,bool(j)) for label in ('atoms','edges') for j in (0,1))
    peak=worst(8);n=8
    if peak>68:
        typical=max(run('random',gs.plan[110+i],i,8,True) for i in range(5))
        # Use the conservative side of the otherwise unspecified 62..65 GiB band.
        if typical>62:
            n=4
            while worst(n)>68:
                if n==1:raise RuntimeError('single graph fails stress')
                n//=2
        recovery.append(dict(stage='reserve',arm=arm,worst_exceeded=True,regular_peak_GiB=typical,
                             micro=n,accum=8//n))
    for trial in range(2):
        m=n
        while run('long',stress_sets['long'],trial,m,bool(trial))>=1e6:
            if m==1:raise RuntimeError('long stress at one graph failed')
            m//=2
    for label in ('atoms','edges'):
        if not any(q['label']==label and not q.get('oom') for q in rows):
            for j in range(2):
                m=4
                while run(label,stress_sets[label],j,m,bool(j))>=1e6:
                    if m==1:raise RuntimeError('stress retry failed')
                    m//=2
    missing=set(params)-passed
    check(not missing,'inactive reachable parameters '+str(sorted(missing)))
    precision(False)
    return dict(micro=n,accum=8//n,tests=rows,recovery=recovery,parameters=len(params),
                reachable_nonzero=len(passed),structural_frozen=net.unreachable,
                new_nonzero=sorted(new&passed),new_count=len(new),all_reachable=True)

def gate(dev,arm):
    precision(False)
    gs=Pool()
    cal=calibrate(dev,gs)
    gc.collect();torch.cuda.empty_cache()
    net=init(dev,arm)
    first=symmetry(net,gs,dev,True)
    status('SE3',force=max(q['force'] for q in first),scalar=max(q['scalar'] for q in first))
    g=stress(net,gs,read('SPLIT_AUDIT.json'),cal['alpha'],arm)
    after=symmetry(net,gs,dev)
    if arm==ARMS[2]:
        # Deterministic repeated short fit on the disposable copy at the common LR.
        pars=[p for p in net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(pars,lr=1e-4)
        losses=[]
        for j in range(5):
            net.train();opt.zero_grad(set_to_none=True)
            lb=LogicalBatch(net,gs.pack(gs.plan[0]),SEED5,[.12,.2]*4)
            v=lb.backward(net,g['micro'],cal['alpha'])
            torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
            finite(v);losses.append(v[0].item());opt.step()
        g['pilot']=losses
        check(min(losses[1:])<losses[0],'Arm C pilot unstable')
    d=net.denoiser
    doc=dict(passed=True,arm=arm,initial=first,after_disposable_projection_step=after,
             calibration=sha(W/'calibration.json'),device=read(work()/'device.json'),
             cutoff_A=d.cutoff_complex_interactions,envelope=float(net.backbone.distance_encoders['inter_complex'].cutoff_fn.r_max),
             **g)
    write(work()/'gate.json',doc)
    status('GATE_PASS',arm=arm,micro=g['micro'])
