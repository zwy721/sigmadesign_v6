"""Two-stage optimization, atomic restarts and EMA-only selection."""
from batches import *
import train as u1
from p3core import peptide
from device_m2 import refresh
from torch.nn import functional as F
from model_m2 import ids,autoreg

def config(gate,grid):
    return dict(init=SHA,split=sha(R/'SPLIT_AUDIT.json'),gate=sha(R/'GATE0_M2.json'),seed=BASE_SEED,
        backbone_tensors=948,inter_fragments=False,global_attention=False,grid=grid,
        stage1=dict(steps=N1,lr=[3e-4,8e-5],pep_edit_per_rank=4,pep_seq_per_rank=4,DDP=3,only='two peptide heads'),
        stage2=dict(steps=N2,warmup=500,arms=ARMS,ema=.998,floor_fraction=.1,
            sm_pose=6,sm_auxiliary=8,rotate=TASKS,short_PepBench_weight=3,pep_edit=6,pep_seq=4,aux_loss=AUX),
        editor=dict(radius=8.5,neighbors=48,cone=[2,3.5,5,6.5],modes=[.55,.25,.2],decode='N to C, rollout CE',layers=[2,3]),
        optimizer='AdamW',weight_decay=.01,clip=1.,bondi=BONDI,calibration=gate['calibration'],TF32='training only',
        workers=4,pinned=True,micro=gate['stress']['micro'],AMP=False,detach=['bag','pep_bag'],
        selection=dict(SM_max=1.05,hit_drop=1,SM_head_ratio='mean of three component ratios',pep_flip_max=.01,
            score='.5 median / initial + .5 CE / warm',fallback='least SM excess subject to flip <= 1%',
            rollback='two consecutive max ratios above 1.15, at most twice'),
        blind=dict(pep_seeds=PEP_SEEDS,sm_seeds=SM_SEEDS,bootstrap=[642011,2000],vina=[642014,200,.375],
            sm_proposal=[.85,.9,8,25000],peptide_proposal=[.85,.90],inverse_design=[.7,.90],
            cross_length_SM=[4,5,6],cross_arm='panel 3 GeomPocket, then prefer II then A3Pep',
            pocket_center='mean of receptor pocket heavy atoms',pep_box_A=42,train_sequences=27848,novelty_bank=28211,elastic_relative=.5,elastic_threshold=.15,best_of_three='blind_pass then geom then min max_risk, E85, cut, seed'))

def lr(i,shrinks):
    def cosine(hi,lo,f):return lo+(hi-lo)*.5*(1+math.cos(math.pi*f))
    if i<=N1:return [cosine(3e-4,8e-5,(i-1)/(N1-1))]
    j=i-N1
    b=ARM['bb']*(j/500 if j<=500 else cosine(1.,.1,(j-500)/(N2-500)))
    return [b*.5**shrinks,ARM['heads']*cosine(1.,.1,(j-1)/(N2-1))]

@torch.no_grad()
def validate(net,data,i,grid):
    net.eval()
    precision(False)
    status('VALIDATE',step=i)
    seed_everything(BASE_SEED)
    original=u1.trajectory
    rmsds=[]
    def measure(model,ex):
        xyz=original(model,ex)
        for a,x in zip(xyz,ex):
            rmsds.append((a-x.graph.ref_pos[x.P:x.P+x.N]).square().sum(-1).mean().sqrt().item())
        return xyz
    with patch.object(fragmentation,'_frag_torsion_cache',{}),patch.object(u1,'trajectory',measure):
        sm=u1.validate(net,data.src,i)
    check(len(rmsds)==32 and abs(np.mean(rmsds)-sm['trajectory'])<1e-6,'trajectory definition')
    sm.update(ema=i>N1,hits=sum(v<2. for v in rmsds),rmsds=rmsds)
    rng=np.random.default_rng(BASE_SEED+9000)
    rows=[]
    pred=[]
    nll=correct=n=0
    for j,k in enumerate(data.lib.val):
        x=data.lib.load(k)
        m,_=peptide(net,x,PEP_SEEDS[0],grid)
        rows.append(m)
        z,_,lab=edit_input(x,1,rng,True)
        _,a=autoreg(net,z)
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
    lost=base['sm']['hits']-v['sm']['hits']
    v.update(ratios=ratios,lost_hits=lost,sm_ok=max(hard)<=1.05 and lost<=1,flip_ok=v['pep']['flip']<=.01,
        bad=max(hard)>1.15,excess=sum(max(0,x-1.05) for x in hard)+max(0,lost-1)/32,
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
    check(read('GATE0_M2.json')['passed'],'mandatory gate')
    folder=W/ARM['name']
    folder.mkdir(exist_ok=True)
    last=folder/'progress.pt';good=folder/'healthy.pt'
    base=[p.detach().clone() for p in net.backbone.parameters()]
    nparam=sum(p.numel() for p in base)
    warm=W/'stage1_shared.pt'
    sealed=read(W/'warm_done.json')
    fixed(warm,sealed['sha256'])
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
        write(folder/'rows.json',curves)
        write(folder/'val.jsonl',''.join(json.dumps(v,allow_nan=False)+'\n' for v in curves))
    if last.exists():i,stage,opt,ema,curves,cuts,bad,micro=resume(last)
    else:
        init=torch.load(warm,map_location='cpu',weights_only=False)
        check(hp==init['config']==sealed['config'],'warm linkage')
        net.load_state_dict(init['model'])
        check(all(torch.equal(a,b) for a,b in zip(base,net.backbone.parameters())),'backbone drift')
        i=N1;stage=2;cuts=bad=0;micro=cfg['micro']
        opt=optimizer(net,stage)
        curves=init['curves']
        del init
        ema=[p.detach().clone() for p in params]
        log_curves();store(good);store(last)
    while i<N1+N2:
        target=N1+N2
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
                    refresh()
                    losses=backward(net,data.src,batch,alpha,micro)
                    # Exact gradient of lambda * mean squared change over all backbone elements.
                    bb=list(net.backbone.parameters())
                    with torch.no_grad():
                        change=torch._foreach_sub(bb,base)
                        losses['anchor']=float(torch.stack(torch._foreach_norm(change)).square().sum()*ARM['anchor']/nparam)
                        for p in bb:
                            if p.grad is None:p.grad=torch.zeros_like(p)
                        torch._foreach_add_([p.grad for p in bb],change,alpha=2*ARM['anchor']/nparam)
                        del change
                    gn=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    finite(gn)
                    break
                except RuntimeError as e:
                    if not oom_error(e):raise
                    recovery('retry same examples',arm=ARM['name'],step=i+1,previous=micro,micro=max(1,micro//2))
                    if micro==1:time.sleep(20)
                    micro=max(1,micro//2)
                clear(net)
            opt.step()
            if stage==2:
                with torch.no_grad():torch._foreach_lerp_(ema,params,.002)
            i+=1;count+=1
            if i%50==0 or count==1:
                check(not (R/'STOP.json').exists(),'stop')
                status('TRAIN',step=i,stage_id=stage,losses=losses,grad=gn.item(),micro=micro,
                       lr=lr(i,cuts),sec_per_step=(time.monotonic()-t0)/count,peak=torch.cuda.max_memory_allocated()/2**30)
            if i==N1 or (i>N1 and (i-N1)%2000==0):
                save_params=[p.detach().clone() for p in params] if ema else []
                with torch.no_grad():
                    for p,a in zip(params,ema):p.copy_(a)
                v=validate(net,data,i,grid);assess(v,curves)
                v.update(arm=ARM['name'],cuts=cuts)
                if stage==2:
                    path=folder/f'joint_{i-N1}_{cuts}.pt'
                    u1.save(path,dict(hp=net.hp,model=net.state_dict(),step=i,config=hp))
                    v.update(path=str(path.relative_to(W)),sha256=sha(path))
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
            write(folder/f'withdrawn_{old}.json',curves)
            i,stage,opt,ema,curves,_,_,micro=resume(good)
            cuts=old+1;bad=0
            recovery('SM two consecutive ratios above 1.15',restored=i,backbone_scale=.5**cuts)
            log_curves();store(last)
    del opt,ema
    check([r['step'] for r in curves]==[0,N1,*range(N1+2000,N1+N2+1,2000)],'curve coverage')
    pin(folder/'done.json',dict(config=hp,rows=sha(folder/'rows.json'),arm=ARM['name'],cuts=cuts))
    status('ARM_DONE',arm=ARM['name'])

def select():
    from device_m2 import preflight
    preflight()
    curves=[];best_by_arm={}
    hp=sha(R/'CONFIG.json')
    order=lambda v:(v['excess'],v['score'],v['step'],v['arm'])
    for spec in ARMS:
        name=spec['name']
        d=W/name
        end=read(d/'done.json')
        fixed(d/'rows.json',end['rows'])
        check(end['config']==hp,'arm config')
        rows=read(d/'rows.json')
        if not curves:curves.extend(rows[:2])
        check(rows[:2]==curves[:2] and len(rows)==9,'warm start')
        for i,row in enumerate(rows[2:],2):
            cp=dict(row)
            assess(cp,rows[:i])
            check(cp==row and row['arm']==name,'arm ratios')
            fixed(W/row['path'],row['sha256'])
        valid=[r for r in rows[2:] if r['flip_ok']]
        best_by_arm[name]=min(valid,key=order) if valid else None
        curves.extend(rows[2:])
    check(len(curves)==23,'21 EMA candidates')
    candidates=[r for r in curves[2:] if r['flip_ok']]
    check(candidates,'no chirality-compliant candidate')
    eligible=[r for r in candidates if r['eligible']]
    winner=min(eligible or candidates,key=order)
    write(MONITOR,''.join(json.dumps(r,allow_nan=False)+'\n' for r in curves))
    tmp=W/'selected.part'
    shutil.copyfile(W/winner['path'],tmp);tmp.replace(WEIGHT)
    fixed(WEIGHT,winner['sha256'])
    pin(LOCK,dict(config=hp,sha256=sha(WEIGHT),winner=winner,curves=sha(MONITOR),best_by_arm=best_by_arm,
        eligible=[[r['arm'],r['joint_step']] for r in eligible],SM_fallback=not eligible))
    status('LOCKED',arm=winner['arm'],joint=winner['joint_step'],fallback=not eligible)

def main():
    from device_m2 import preflight,setup
    from dataset import Source
    from model_m2 import load_model
    if sys.argv[1]=='select':return select()
    preflight()
    check(not LOCK.exists(),'decision sealed')
    cfg=read('CONFIG.json')
    fixed(R/'GATE0_M2.json',cfg['gate'])
    check(cfg['stage2']['arms']==ARMS and read('GATE0_M2.json')['passed'],'config')
    if (W/ARM['name']/'done.json').is_file():return
    dev,_=setup(ARM['gpu'])
    seed_everything(BASE_SEED)
    fit(load_model(dev),Mixed(Library(),Source()),cfg)

if __name__=='__main__':guard(main)
