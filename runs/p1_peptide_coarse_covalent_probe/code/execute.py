"""Isolated runs, deterministic matching and per-arm atomic release of results."""
from safety import *
from device_p1 import exclusive,setup,verify_ownership,SECOND,free,cards
import gc,math,statistics,subprocess

def load_net(device):
    from unified_model import UnifiedModel
    from native import seed_everything
    seed_everything(SEED)
    net=UnifiedModel.load(U1,device)
    net.denoiser.diffuser._so3_diffuser.set_device(device)
    check([net.hp[k] for k in ('trans_score_weight','rot_score_weight','fragment_scaling')]==[2.,.5,1.],'native parameters')
    net.backbone.requires_grad_(True)
    net.train()
    check(len(list(net.backbone.parameters()))==948,'backbone')
    return net

def finite_grads(grads):
    import torch
    check(len(grads)==948 and all(g is not None for g in grads),'missing gradient')
    norms=torch.stack(torch._foreach_norm(list(grads)))
    check(torch.isfinite(norms).all().item(),'nonfinite gradients')
    return norms

def cal(net,graphs,cfg):
    import torch
    from native import seed_everything
    from covalent import objective
    params=list(net.backbone.parameters())
    raw={}
    for mode in 'BC':
        records=[]
        for j in range(0,8,2):
            seed_everything(SEED+8000+j)
            xs=[graphs[k][mode] for k in TRAIN[j:j+2]]
            _,n,b,terms,count=objective(net,xs,1.,cfg['loss']['bondi'],[.12,.20])
            check(count==2 and terms.requires_grad,'low-noise gate')
            def norm(y,retain):
                return finite_grads(torch.autograd.grad(y,params,retain_graph=retain)).norm().item()
            records.append(dict(pair=TRAIN[j:j+2],native=norm(n,True),cov=norm(terms.sum(),False),terms=terms.detach().tolist()))
        raw[mode]=records
    # Use a single multiplier across B and C so the segmentation contrast holds the loss fixed.
    def ratio(rows):return math.sqrt(sum(x['cov']**2 for x in rows)/sum(x['native']**2 for x in rows))
    alpha=.25/ratio(raw['B']+raw['C'])
    from path_audit import trace,confirm
    tests={}
    for mode in 'BC':
        nonzero=torch.zeros(948,dtype=torch.bool,device=params[0].device)
        traces,hook=trace(net)
        counts=[]
        for j in range(0,8,2):
            seed_everything(SEED+8000+j)
            xs=[graphs[k][mode] for k in TRAIN[j:j+2]]
            net.zero_grad(set_to_none=True)
            y,n,b,v,count=objective(net,xs,alpha,cfg['loss']['bondi'],[.12,.20])
            y.backward()
            norm=finite_grads([p.grad for p in params])
            counts.append(int((norm>0).sum()))
            nonzero|=norm>0
        hook.remove()
        report=confirm(net,nonzero,traces)
        tests[mode]=dict(all_finite=948,structural=report,ratio=alpha*ratio(raw[mode]),finite_nonzero=int(nonzero.sum()),per_pair=counts,rows=raw[mode])
    net.zero_grad(set_to_none=True)
    with torch.no_grad():
        seed_everything(SEED)
        y,n,b,v,count=objective(net,[graphs['CP02']['C']],alpha,cfg['loss']['bondi'],[.251])
        check(count==0 and torch.equal(y,n) and not v.any().item() and not b.item(),'high noise covalent term leaked')
    status('CALIBRATED',alpha=alpha,ratios=[tests[m]['ratio'] for m in 'BC'])
    return dict(alpha=alpha,target=.25,pooled_ratio=alpha*ratio(raw['B']+raw['C']),
                method='ratio of RMS backbone gradient norms, 4 matched microbatches per strategy',times=[.12,.20],
                calibration_seed=SEED+8000,by_mode=tests,high_noise_excluded=True)

def stress(net,graphs,cfg):
    import torch
    from native import seed_everything
    from covalent import objective
    pars=list(net.backbone.parameters())
    def bench(x,seed,scale):
        seed_everything(seed)
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        y,*_=objective(net,[x],scale,cfg['loss']['bondi'],[.13])
        torch.cuda.synchronize()
        mid=time.perf_counter()
        fw=torch.cuda.max_memory_allocated()/2**30
        y.backward()
        torch.cuda.synchronize()
        end=time.perf_counter()
        peak=torch.cuda.max_memory_allocated()/2**30
        norms=finite_grads([p.grad for p in pars])
        return dict(forward_ms=(mid-start)*1000,backward_ms=(end-mid)*1000,step_ms=(end-start)*1000,
            fwd_GiB=fw,peak_GiB=peak,finite=len(norms),nonzero=int((norms>0).sum()))
    results={}
    for mode in 'BC':
        bench(graphs[cfg['stress'][0]][mode],SEED,0.)
    for i,k in enumerate(cfg['ids']):
        results[k]={}
        for mode in ('BC' if i%2==0 else 'CB'):
            x=graphs[k][mode]
            for cov in ([0.,cfg['calibration']['alpha']] if k in cfg['stress'] else [0.]):
                reps=[bench(x,SEED+j,cov) for j in range(3 if k in cfg['stress'] else 1)]
                results[k][mode+('_Cov' if cov else '')]=dict(samples=reps,
                    peak_GiB=max(r['peak_GiB'] for r in reps),step_ms=statistics.median(r['step_ms'] for r in reps))
        if (i+1)%5==0:verify_ownership();status('STRESS',completed=i+1)
    net.zero_grad(set_to_none=True)
    return results

def evaluate(net,data,cfg,mode,arm,step,allseeds):
    from native import seed_everything,trajectory,finite
    from force6 import soft
    from geometry import metrics
    net.eval()
    result=[]
    for k in TRAIN:
        x=data[k][mode]
        for j,seed in enumerate(cfg['seeds'][k] if allseeds else cfg['seeds'][k][:1]):
            seed_everything(seed)
            y=trajectory(net,[x],cfg['grid'])[0]
            finite(y)
            world=(y.double()@x.axes.T+x.origin).numpy()
            clash=soft(y,x.graph.ref_pos[:x.P],x.rl,x.rp)
            row=dict(id=k,arm=arm,step=step,seed=seed,seed_index=j,mode=mode,soft75=int(clash['pairs75']>0),
                     **clash,**metrics(world,x.xyz,x.ix))
            result.append(row)
            write(W/f'{arm}_{step}_{k}_{j}.json',dict(row=row,world=world.tolist()))
        verify_ownership()
        status('REPLAY',arm=arm,step=step,done=len(result),id=k)
    return result

def gate(dev,data,cfg):
    import torch
    u=load_net(dev)
    status('GRADIENT_TEST')
    cfg['calibration']=cal(u,data,cfg)
    write('CONFIG.json',cfg)
    report=read('CLEAVAGE_C_AUDIT.json')
    report['stress']=stress(u,data,cfg)
    write('CLEAVAGE_C_AUDIT.json',report)
    u=load_net(dev).eval().requires_grad_(False)
    refs=read(O/'OVERFIT_PROBE.json')['paired']
    pre={m:evaluate(u,data,cfg,m,m+'_initial',0,False) for m in 'BC'}
    errs={f:max(abs(r[f]-pair['before'][f]) for r,pair in zip(pre['B'],refs,strict=True))
          for f in ('rmsd_A','min_protein_A','E85','omega_plane_deg','all_cuts_max_err_A')}
    check(max(errs.values())<1e-4 and all(p['before']['flips']==r['flips'] for r,p in zip(pre['B'],refs)),'P0 seed replay '+str(errs))
    complete=all(r['finite_nonzero']==948 for r in cfg['calibration']['by_mode'].values())
    write(W/'gate.json',dict(all_948_nonzero=complete,cfg=sha(R/'CONFIG.json'),audit=sha(R/'CLEAVAGE_C_AUDIT.json'),p0_deltas=errs,pre=pre))
    status('DIAGNOSTICS_DONE',p0_deltas=errs,all_948_nonzero=complete)

def lr(step):
    return 5.e-5 if step<=800 else 5.e-6+2.25e-5*(1+math.cos(math.pi*(step-800)/400))

def train_arm(dev,data,cfg,arm):
    import torch,numpy as np
    from native import seed_everything
    from covalent import objective
    mode=arm[0]
    net=load_net(dev)
    pars=list(net.backbone.parameters())
    alpha=cfg['calibration']['alpha'] if arm.endswith('_Cov') else 0.
    opt=torch.optim.AdamW(pars,lr=5.e-5,weight_decay=.01)
    ema=[p.detach().clone() for p in pars]
    examples=[data[k][mode] for k in TRAIN]
    reference=read(O/'OVERFIT_PROBE.json')['training']
    curve=[];history=[];mid=[]
    @torch.no_grad()
    def monitor(step):
        net.eval()
        vals=[]
        for j in range(0,8,2):
            seed_everything(SEED+5000+j)
            total,n,b,v,active=objective(net,examples[j:j+2],alpha,cfg['loss']['bondi'],[.12,.48],True)
            check(active==1,'fixed diagnostic gate')
            vals.append([total.item(),n.item(),b.item(),*v.tolist()])
        numbers=dict(zip(['objective','native','bondi','bond','angle13','omega','chiral'],np.mean(vals,0).tolist()))
        rec=dict(step=step,weights='EMA' if step in (600,1200) else 'online',**numbers)
        curve.append(rec)
        write(W/f'{arm}_curve.json',curve)
        status('MONITOR',arm=arm,**rec)
        net.train()
    status('ARM_START',arm=arm,device=os.environ['CUDA_VISIBLE_DEVICES'],alpha=alpha)
    from path_audit import structurally_zero
    excluded=structurally_zero(net)
    check(excluded==cfg['calibration']['by_mode'][mode]['structural']['names'],'gradient route changed')
    available=torch.tensor([k not in excluded for k,p in net.backbone.named_parameters()],device=dev)
    used=torch.zeros_like(available)
    monitor(0)
    rng=np.random.default_rng(SEED)
    order=[]
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for step in range(1,1201):
        if not order:order=rng.permutation(8).tolist()
        ix=[order.pop(),order.pop()]
        if step<=600:check(ix==reference[step-1][1:3],'P0 sampler')
        seed_everything(SEED+10000+step)
        opt.param_groups[0]['lr']=lr(step)
        opt.zero_grad(set_to_none=True)
        y,n,b,v,low=objective(net,[examples[i] for i in ix],alpha,cfg['loss']['bondi'])
        y.backward()
        if step==1 or step%200==0:
            vec=finite_grads([p.grad for p in pars])
            used|=vec>0
            check(not (used & ~available).any().item(),'unexpected gradient path')
        norm=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
        check(norm.item()>0,'zero gradient')
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(ema,pars,.01)
        history.append([step,*ix,lr(step),low,y.item(),n.item(),b.item(),v.sum().item() if alpha else None,norm.item()])
        del y,n,b,v
        if step%50==0:
            verify_ownership()
            status('TRAIN',arm=arm,step=step,loss50=statistics.fmean(r[5] for r in history[-50:]),
                   GiB=torch.cuda.max_memory_allocated()/2**30)
        if step in (600,1200):
            opt.zero_grad(set_to_none=True)
            if step==600:saved=[p.detach().clone() for p in pars]
            with torch.no_grad():
                for p,a in zip(pars,ema):p.copy_(a)
            monitor(step)
            rows=evaluate(net,data,cfg,mode,arm,step,step==1200)
            if step==600:
                mid=rows
                with torch.no_grad():
                    for p,q in zip(pars,saved):p.copy_(q)
                del saved
                net.train()
        elif step%200==0:monitor(step)
    check(torch.equal(used,available),'unreached training parameters')
    write(W/f'{arm}.json',dict(arm=arm,active_gradient_tensors=int(used.sum()),config=sha(R/'CONFIG.json'),uuid=os.environ['CUDA_VISIBLE_DEVICES'],
            monitor=curve,columns=['step','i','j','lr','low_n','objective','native','bondi','cov_unscaled_if_active','preclip_norm'],
            history=history,paired_600=mid,rows=rows,elapsed_s=time.monotonic()-start,
            peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    status('ARM_DONE',arm=arm)

def process(dev,info,cfg):
    import torch
    from covalent import precalc
    data=torch.load(W/'graphs.pt',weights_only=False,map_location='cpu')
    for ex in data.values():
        for x in ex.values():x.constants=precalc(x,dev)
    if not (W/'gate.json').exists():
        check(not SECOND,'primary precheck first')
        gate(dev,data,cfg)
    g=read(W/'gate.json')
    fixed(R/'CONFIG.json',g['cfg']);fixed(R/'CLEAVAGE_C_AUDIT.json',g['audit'])
    if sys.argv[1:]==['--diagnose-only']:return
    # Preserve the original literal 948-nonzero outcome separately. Accept precisely
    # the audited structural zeros and fail any extra zero, missing, or nonfinite tensor.
    from path_audit import check_policy
    check_policy(cfg,g)
    if not SECOND:
        write('GRADIENT_GATE.json',dict(passed=True,policy='948 finite, every structurally reachable tensor nonzero',
              literal_948_nonzero=g['all_948_nonzero'],calibration_sha256=g['cfg'],audit_sha256=g['audit'],
              p0_step0_max_deltas=g['p0_deltas'],initialization_only=str(U1.relative_to(R.parents[1]))))
    def arm(k):
        if (W/f'{k}.json').exists():
            check(read(W/f'{k}.json')['config']==g['cfg'],'cannot reuse arm')
            return
        gc.collect();torch.cuda.empty_cache()
        train_arm(dev,data,cfg,k)
    if SECOND:
        arm('B_Cov')
        return
    other=None
    if info['physical']==3 and any(r[0]=='4' and free(r) for r in cards()) and not (W/'B_Cov.json').exists():
        other=subprocess.Popen([sys.executable,'-B','-u',__file__],env=dict(os.environ,P1_SECONDARY='1',CUDA_VISIBLE_DEVICES=''))
    try:
        arm('C_Cov')
        arm('C_NoCov')
    finally:
        if other:check(other.wait() in (0,72),'secondary arm failed')
    arm('B_Cov')
    check(all((W/f'{k}.json').is_file() for k in ARMS),'incomplete arms')

if __name__=='__main__':
    cfg=read('CONFIG.json')
    check(verify()==cfg['p0_sha'] and read('CLEAVAGE_C_AUDIT.json')['cpu_pass'],'audit')
    fixed(W/'graphs.pt',cfg['graph_sha'])
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU entry')
    with exclusive() as info:process(setup(info),info,cfg)
    fixed(U1,HASHES[U1])
    status('RELEASED',physical=info['physical'])
