"""Joint U1 fine tuning. Every step has four separately backpropagated microbatches."""
from p3core import *
from runtime import verify_ownership
from objectives import pose,norm
from covalent import objective
from train import validate
import math,statistics,random

def rate(step):
    if step<=500:return 2e-5*step/500
    return 2.e-6+9.e-6*(1.+math.cos(math.pi*(step-500)/5500))

def plan(gs):
    rng=random.Random(RUN)
    src=gs.sets['train']
    strata=[]
    for a,b in [(4,6),(7,9),(10,12)]:
        ids=[k for k in src if a<=gs.meta[k]['aa']<=b]
        rng.shuffle(ids)
        strata.append(ids)
    ids=[strata[j%3].pop() for j in range(16)]
    return [ids[i:i+2] for i in range(0,16,2)]
def calibrate(net,gs,pars):
    net.train()
    rows=[]
    for j,keys in enumerate(plan(gs)):
        examples=[gs.get(k) for k in keys]
        seed_everything(RUN+90000+j)
        _,n,_,terms,count=objective(net,examples,1.,BONDI,[.12,.20])
        check(count==2,'calibration noise')
        ng=norm(torch.autograd.grad(n,pars,retain_graph=True))
        cg=norm(torch.autograd.grad(terms.sum(),pars))
        check(min(ng,cg)>0,'calibration norms')
        rows.append(dict(id=keys,aa=[x.aa for x in examples],native=ng,cov=cg))
    raw=math.sqrt(sum(r['cov']**2 for r in rows)/sum(r['native']**2 for r in rows))
    alpha=.25/raw
    return dict(pairs=rows,t=[.12,.20],raw_rms_ratio=raw,alpha=alpha,rms_ratio=alpha*raw)
def configuration(audit,cal):
    return dict(arm='Bplus_NoInter',checkpoint_sha256=SHA,ema_sha256=SIGMA_SHA,
        seed=RUN,split_sha=sha(R/'SPLIT_AUDIT.json'),grid=read(P2/'CONFIG.json')['grid'],calibration=cal,
        backbone_tensors=948,heads_trainable=0,ligand_ligand_interactions=False,
        joint=dict(steps=6000,microbatch=2,order=['peptide','peptide','SM','SM'],loss_divisor=4,
           sampling='uniform with replacement per modality, seed=642031+step',lr=[2e-5,2e-6],
           optimizer='AdamW',warmup=500,cosine=5500,weight_decay=.01,clip=1.,ema=.995),
        loss=dict(translation=2.,rotation=.5,t_max=.25,bondi=BONDI,bondi_scale=.9,
            cov='P1 bond (2x ring), angle13, sin^2 omega, signed normalized volume with inversion penalty',
            gly_only='empty chiral term contributes zero'),
        fp32=True,tf32=False,amp=False,deterministic=True,official_access=False,A3=False,
        validation=dict(steps=list(range(0,6001,1000)),sm='U1 validate, canonical 128, first 32 linear trajectories, mean',
            pep='24 canonical B+ native loss, median 24 cubic trajectories',seed_pep=RUN+80000,
            threshold=1.05,selection='steps 1000..6000, both SM ratios <=1.05 then lowest peptide median; earlier breaks ties',
            fallback='minimum sum of positive SM ratio excess above 1, then peptide median and earlier step, diagnostic only'),
        evaluation=dict(models=MODELS,grid='17 steps M2_OPEN_BASE, no A3',seeds_peptide=PEP_SEEDS,
            seeds_sm=SM_SEEDS,bootstrap=dict(draws=2000,seed=642011,unit='complex or pocket',paired=True),
            case_ids=audit['eval_cases'],case_seed=PEP_SEEDS[0],case_choice=audit['case_rule'],
            protection='SM hit2 >=95% of U1, median <=105% of U1. Also report percentage points.',
            primary='median heavy-atom RMSD, no alignment; CPSea additionally all ring cuts below 0.20 A',
            robust='paired 95% upper limit <0 for median RMSD, lower limit >0 for hit2, versus U1',
            key='one draw resamples whole complexes including all three seeds, percentile CI'))
def save(p,obj):
    tmp=p.with_suffix('.part')
    torch.save(obj,tmp);tmp.replace(p)
def trainable(net):
    net.requires_grad_(False)
    net.backbone.requires_grad_(True)
    check(len([p for p in net.parameters() if p.requires_grad])==948,'frozen heads')
    return list(net.backbone.parameters())
@torch.no_grad()
def validation(net,gs,src,cfg,step,base):
    status('VALIDATING',step=step)
    # All native U1 validation calls retained in order to preserve its stochastic streams.
    rep=validate(net,src,step)
    sm={k:rep[k] for k in ['pose','trajectory']}
    if not step:
        ref=read(H/'DECISION_LOCK.json')['best']['joint']
        status('SM_VAL_REFERENCE',actual=sm,expected={k:ref[k] for k in sm})
        check(all(abs(sm[k]-ref[k])<1.e-4 for k in sm),'SM validation parity')
    examples=[gs.get(k) for k in gs.sets[VAL]]
    check(len(examples)==24,'pep validation count')
    seed_everything(RUN+80000)
    vals=[float(pose(net,examples[j:j+2])[0]) for j in range(0,24,2)]
    rows=[peptide(net,x,RUN+80000+i,cfg['grid'])[0] for i,x in enumerate(examples)]
    pep=dict(pose=statistics.mean(vals),median=statistics.median(q['rmsd'] for q in rows),
             soft=statistics.mean(q['soft'] for q in rows),omega=statistics.mean(q['omega'] for q in rows),
             flip=sum(q['flips'] for q in rows)/sum(q['centers'] for q in rows))
    ratios={k:v/(base['sm'][k] if base else v) for k,v in sm.items()}
    eligible=step>0 and max(ratios.values())<=1.05
    return dict(step=step,estimator='EMA' if step else 'U1',sm=sm,sm_ratios=ratios,pep=pep,
                eligible=eligible,reason='reference' if not step else 'pass' if eligible else 'SM above 1.05')
def one(net,src,gs,alpha,step):
    seed_everything(RUN+step)
    rng=np.random.default_rng(RUN+step)
    totals=[]
    for j in range(4):
        if j<2:
            pool=gs.sets['train']
            ex=[gs.get(pool[i]) for i in rng.integers(len(pool),size=2)]
            value,n,b,c,_=objective(net,ex,alpha,BONDI)
        else:
            pool=src.rows['train']
            ex=[src.pose(pool[i]) for i in rng.integers(len(pool),size=2)]
            n,b=pose(net,ex)
            value=n+BONDI*b
        finite(value)
        totals.append(float(value.detach()))
        (value*.25).backward()
    return totals
def fit(dev,audit):
    safe.PHASE='train'
    test_boundary()
    gs=Graphs(dev)
    src=source()
    check(digest(src.rows['val_select'][:128])==audit['sm']['validation_digest'],'val drift')
    net=network(dev)
    pars=trainable(net)
    file=R/'CONFIG.json'
    if not file.exists():
        cal=calibrate(net,gs,pars)
        check(abs(cal['rms_ratio']-.25)<1.e-9,'calibration')
        write(file,configuration(audit,cal))
    cfg=read(file)
    pin(file,configuration(audit,cfg['calibration']))
    alpha=cfg['calibration']['alpha']
    status('CALIBRATED',alpha=alpha)
    opt=torch.optim.AdamW(pars,lr=2.e-5,weight_decay=.01)
    ema=[p.detach().clone() for p in pars]
    progress=W/'progress.pt'
    start=0;curves=[];history=[]
    if progress.is_file():
        state=torch.load(progress,map_location='cpu',weights_only=False)
        check(state['config']==sha(file),'cannot restore changed config')
        net.load_state_dict(state['net'],strict=True)
        opt.load_state_dict(state['opt'])
        with torch.no_grad():
            for p,v in zip(ema,state['ema'],strict=True):p.copy_(v)
        start=state['step'];curves=state['curves'];history=state['history']
        del state
        status('RESUME',step=start)
    def persist(step):
        save(progress,dict(config=sha(file),step=step,net=net.state_dict(),ema=ema,opt=opt.state_dict(),
                           curves=curves,history=history))
        write(MONITOR,''.join(json.dumps(r,allow_nan=False)+'\n' for r in curves))
    def validate_step(step):
        net.eval()
        copy=[p.detach().clone() for p in pars]
        with torch.no_grad():
            for p,v in zip(pars,ema,strict=True):p.copy_(v)
        v=validation(net,gs,src,cfg,step,curves[0] if curves else None)
        if step:
            path=W/f'ema_{step}.pt'
            save(path,dict(hp=net.hp,model=net.state_dict(),step=step,config=sha(file)))
            v.update(sha256=sha(path))
        with torch.no_grad():
            for p,a in zip(pars,copy,strict=True):p.copy_(a)
        curves.append(v);persist(step);net.train()
        status('VALIDATED',**v)
    if not curves:validate_step(0)
    net.train()
    if start and start%1000==0 and curves[-1]['step']!=start:validate_step(start)
    for step in range(start+1,6001):
        safe.STEP=step
        opt.param_groups[0]['lr']=rate(step)
        opt.zero_grad(set_to_none=True)
        totals=one(net,src,gs,alpha,step)
        g=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
        check(g.item()>0.,'zero gradient')
        if step==1:
            check(all(p.grad is not None for p in pars) and
                  not any(p.grad is not None for p in net.parameters() if not p.requires_grad),'gradient routing')
            status('ACTIVE',trainable=len(pars),nonzero=sum(bool(p.grad.count_nonzero()) for p in pars))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema,pars,.005)
            # Include optimizer moments and actual weights in every step's finite check.
            blocks=pars+ema+[s[k] for s in opt.state.values() for k in ('exp_avg','exp_avg_sq')]
            finite(torch.stack(torch._foreach_norm(blocks)))
        history.append([step,rate(step),*totals,float(g)])
        if step%50==0 or step==1:
            verify_ownership()
            status('TRAIN',step=step,lr=rate(step),mean_loss=float(np.mean([row[2:6] for row in history[-50:]])),
                  peak_GiB=torch.cuda.max_memory_allocated()/2**30)
            persist(step)
        if step%1000==0:validate_step(step)
    check([v['step'] for v in curves]==list(range(0,6001,1000)),'training schedule')
    best=min(curves[1:],key=rank)
    file0=W/f"ema_{best['step']}.pt"
    fixed(file0,best['sha256'])
    shutil.copyfile(file0,WEIGHT.with_suffix('.part'));WEIGHT.with_suffix('.part').replace(WEIGHT)
    fixed(WEIGHT,best['sha256'])
    fixed(U1,SHA)
    # All four discrete heads must still be byte-identical to their U1 counterparts.
    u=torch.load(U1,map_location='cpu',weights_only=False)['model']
    v=torch.load(WEIGHT,map_location='cpu',weights_only=False)['model']
    heads=[k for k in u if k.startswith(('linker_head.','deco_head.','bag_head.','editor_head.'))]
    check(heads and all(torch.equal(u[k],v[k]) for k in heads),'head changes')
    pin(LOCK,dict(selected=best,sha256=sha(WEIGHT),config=sha(file),curves=sha(MONITOR),
        weights='.work/'+WEIGHT.name,diagnostic_only=not best['eligible'],head_state_equal=len(heads),
        eligible=[r['step'] for r in curves if r['eligible']],before_blind=True))
    status('LOCKED',step=best['step'],eligible=best['eligible'])
    gs.get.cache_clear()
    safe.STEP=None
