"""Two-stage optimization, atomic restarts and EMA-only selection."""
from batches import *
import train as u1
from p3core import peptide
from runtime import verify_ownership
from torch.nn import functional as F
from model_m1 import ids

def config(gate,grid):
    return dict(init=SHA,split=sha(R/'SPLIT_AUDIT.json'),gate=sha(R/'GATE0_M1.json'),seed=BASE_SEED,
        backbone_tensors=948,inter_fragments=False,global_attention=False,grid=grid,
        stage1=dict(steps=N1,lr=[3e-4,1e-4],pep_edit=[4,4],pep_seq=[4,4],only='two peptide heads'),
        stage2=dict(steps=N2,warmup=500,backbone=[2.5e-5,2.5e-6],heads=[1.5e-4,1.5e-5],ema=.998,
            sm_pose=4,sm_auxiliary=8,rotate=TASKS,pep_pose=4,short_pose_prob=.7,short_PepBench_weight=3,
            pep_edit=4,pep_seq=4,modal_weights=[.5,.5],aux_loss=AUX),
        optimizer='AdamW',weight_decay=.01,clip=1.,bondi=BONDI,calibration=gate['calibration'],TF32='training only',
        workers=4,pinned=True,micro=gate['stress']['micro'],AMP=False,detach=['bag','pep_bag'],
        selection=dict(SM_max=1.05,SM_head_ratio='mean of three component ratios',pep_flip_max=.01,
            score='.5 median / initial + .5 CE / warm',fallback='least SM excess subject to flip <= 1%',
            rollback='two consecutive max ratios above 1.15, at most twice'),
        blind=dict(pep_seeds=PEP_SEEDS,sm_seeds=SM_SEEDS,bootstrap=[642011,2000],vina=[642014,200,.375],
            sm_proposal=[.85,.9,8,25000],peptide_proposal=[.85,.90],inverse_design=[.7,.90],
            cross_length_SM=[4,5,6],cross_arm='panel 3 A3, most raw passes then fewest soft contacts then lower mean max-cut error',
            pocket_center='mean of receptor pocket heavy atoms',pep_box_A=42,train_sequences=28211))

def lr(i,shrinks):
    def cosine(hi,lo,f):return lo+(hi-lo)*.5*(1+math.cos(math.pi*f))
    if i<=N1:return [cosine(3e-4,1e-4,(i-1)/(N1-1))]
    j=i-N1
    b=2.5e-5*j/500 if j<=500 else cosine(2.5e-5,2.5e-6,(j-500)/9500)
    return [b*.5**shrinks,cosine(1.5e-4,1.5e-5,(j-1)/(N2-1))]

@torch.no_grad()
def validate(net,data,i,grid):
    net.eval()
    precision(False)
    status('VALIDATE',step=i)
    seed_everything(BASE_SEED)
    with patch.object(fragmentation,'_frag_torsion_cache',{}):
        sm=u1.validate(net,data.src,i)
    sm['ema']=i>N1
    rng=np.random.default_rng(BASE_SEED+9000)
    rows=[]
    pred=[]
    nll=correct=n=0
    for j,k in enumerate(data.lib.val):
        x=data.lib.load(k)
        m,_=peptide(net,x,PEP_SEEDS[0],grid)
        rows.append(m)
        z,_,lab=edit_input(x,1,rng,True)
        _,a=net.editing([z])
        y=torch.tensor(lab,device=a.device)
        nll+=F.cross_entropy(a,y,reduction='sum').item()
        correct+=int((a.argmax(1)==y).sum());n+=len(y)
        for mode in (0,2):
            z,targets,_=edit_input(x,mode,rng)
            from pep_data import jitter
            jitter(net,[z])
            c,_=net.editing([z])
            finite(c,a)
            pred.extend(zip(c.softmax(1)[:,1].tolist(),targets))
    centers=sum(v['centers'] for v in rows)
    pep=dict(count=len(rows),median=float(np.median([v['rmsd'] for v in rows])),flips=sum(v['flips'] for v in rows),
        centers=centers,inv_ce=nll/n,aar=correct/n,threshold=u1.calibrate(pred),
        soft=float(np.mean([v['soft'] for v in rows])),omega=float(np.mean([v['omega'] for v in rows])))
    pep['flip']=pep['flips']/centers
    check(len(rows)==38 and np.isfinite(list(pep.values())).all(),'nonfinite validation')
    return dict(step=i,joint_step=max(0,i-N1),sm=sm,pep=pep)

def assess(v,curves):
    base=curves[0] if curves else v
    ratios={k:v['sm'][k]/base['sm'][k] for k in ['pose','trajectory','linker','editor','deco']}
    ratios['heads']=sum(ratios[k] for k in TASKS[:3])/3
    hard=[ratios[k] for k in ['pose','trajectory','heads']]
    warm=next((r for r in curves if r['step']==N1),v)
    v.update(ratios=ratios,sm_ok=max(hard)<=1.05,flip_ok=v['pep']['flip']<=.01,
        bad=max(hard)>1.15,excess=sum(max(0,x-1.05) for x in hard),
        score=.5*v['pep']['median']/base['pep']['median']+.5*v['pep']['inv_ce']/warm['pep']['inv_ce'])
    v['eligible']=v['joint_step']>0 and v['sm_ok'] and v['flip_ok']

def optimizer(net,stage):
    net.stage(stage)
    if stage==1:groups=[dict(params=[p for p in net.parameters() if p.requires_grad])]
    else:
        b=list(net.backbone.parameters())
        keys=set(b)
        groups=[dict(params=b),dict(params=[p for p in net.parameters() if p not in keys])]
    return torch.optim.AdamW(groups,lr=1e-4,weight_decay=.01,foreach=True)

def fit(net,data,cfg):
    check(read('GATE0_M1.json')['passed'],'mandatory gate')
    last=W/'progress.pt';good=W/'healthy.pt'
    grid,alpha=cfg['grid'],cfg['calibration']['alpha']
    hp=sha(R/'CONFIG.json')
    params=list(net.parameters())
    def store(p):
        u1.save(p,dict(model=net.state_dict(),opt=opt.state_dict(),ema=ema,i=i,stage=stage,curves=curves,
            cuts=cuts,bad=bad,micro=micro,config=hp))
    def resume(path):
        obj=torch.load(path,map_location='cpu',weights_only=False)
        check(hp==obj['config'],'resume mismatch')
        net.load_state_dict(obj['model'],strict=True)
        opt=optimizer(net,obj['stage'])
        opt.load_state_dict(obj['opt'])
        avg=[a.to(p) for a,p in zip(obj['ema'],params)] if obj['ema'] else []
        return obj['i'],obj['stage'],opt,avg,obj['curves'],obj['cuts'],obj['bad'],obj['micro']
    def log_curves():
        write(MONITOR,''.join(json.dumps(v,allow_nan=False)+'\n' for v in curves))
    if last.exists():i,stage,opt,ema,curves,cuts,bad,micro=resume(last)
    else:
        i=cuts=bad=0;stage=1;opt=optimizer(net,1);ema=[];curves=[];micro=cfg['micro']
        v=validate(net,data,0,grid)
        assess(v,curves);curves.append(v)
        log_curves();store(last)
        status('BASELINE',**v)
    while i<N1+N2:
        if i==N1 and stage==1:
            stage=2
            opt=optimizer(net,stage)
            ema=[p.detach().clone() for p in params]
            store(good);store(last)
        target=N1 if stage==1 else N1+N2
        net.stage(stage)
        precision(True)
        stream=loader(data,i+1)
        it=iter(stream)
        status('PREFETCH',stage_id=stage,first=i+1,micro=micro)
        rollback=False
        t0=time.monotonic();count=0
        while i<target:
            batch=next(it)
            check(batch.i==i+1 and batch.tasks['pep_edit'][0][0].graph.x.is_pinned(),'prefetch contract')
            safe.STEP=i+1
            for group,rate in zip(opt.param_groups,lr(i+1,cuts),strict=True):group['lr']=rate
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    losses=backward(net,data.src,batch,alpha,micro)
                    gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    finite(gn)
                    break
                except RuntimeError as e:
                    if not oom_error(e) or micro==1:raise
                    recovery('retry same examples',step=i+1,previous=micro,micro=micro//2)
                    micro//=2
                clear(net)
            opt.step()
            if stage==2:
                with torch.no_grad():torch._foreach_lerp_(ema,params,.002)
            i+=1;count+=1
            if i%50==0 or count==1:
                verify_ownership()
                status('TRAIN',step=i,stage_id=stage,losses=losses,grad=gn.item(),micro=micro,
                       lr=lr(i,cuts),sec_per_step=(time.monotonic()-t0)/count,peak=torch.cuda.max_memory_allocated()/2**30)
            if i==N1 or (i>N1 and (i-N1)%2000==0):
                save_params=[p.detach().clone() for p in params] if ema else []
                with torch.no_grad():
                    for p,a in zip(params,ema):p.copy_(a)
                v=validate(net,data,i,grid);assess(v,curves)
                if stage==2:
                    path=W/f'joint_{i-N1}_{cuts}.pt'
                    u1.save(path,dict(hp=net.hp,model=net.state_dict(),step=i,config=hp))
                    v.update(path=path.name,sha256=sha(path))
                with torch.no_grad():
                    for p,a in zip(params,save_params):p.copy_(a)
                del save_params
                curves.append(v)
                log_curves()
                bad=(bad+1 if v['bad'] else 0)
                status('VALIDATED',**v)
                if stage==2 and not v['bad']:store(good)
                if stage==2 and bad>=2 and cuts<2:
                    rollback=True
                    break
                net.stage(stage);precision(True)
                store(last);t0=time.monotonic();count=0
            elif i%100==0:store(last)
        del it,stream
        if rollback:
            old=cuts
            write(W/f'withdrawn_{old}.json',curves)
            i,stage,opt,ema,curves,_,_,micro=resume(good)
            cuts=old+1;bad=0
            recovery('SM two consecutive ratios above 1.15',restored=i,backbone_scale=.5**cuts)
            log_curves();store(last)
    del opt,ema
    check([v['step'] for v in curves]==[0,N1,5000,7000,9000,11000,13000],'validation schedule')
    eligible=[v for v in curves if v['eligible']]
    candidates=eligible or [v for v in curves if v['joint_step'] and v['flip_ok']]
    check(candidates,'no stage 2 candidate passes the 1% chirality gate')
    best=min(candidates,key=lambda v:(v['excess'],v['score'],v['step']))
    fixed(W/best['path'],best['sha256'])
    tmp=W/'selected.part'
    shutil.copyfile(W/best['path'],tmp);tmp.replace(WEIGHT)
    fixed(WEIGHT,best['sha256'])
    pin(LOCK,dict(config=hp,sha256=sha(WEIGHT),winner=best,curves=sha(MONITOR),
        eligible=[r['joint_step'] for r in eligible],SM_fallback=not eligible,backbone_halvings=cuts))
    status('LOCKED',winner=best['joint_step'],fallback=not eligible)
