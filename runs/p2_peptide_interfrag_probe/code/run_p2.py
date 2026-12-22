"""Isolated runs, deterministic matching and per-arm atomic release of results."""
from safety import *
from device_p2 import exclusive,setup,verify_ownership,SECOND,free,cards
import gc,math,statistics,subprocess

def evaluate(net,data,cfg,mode,arm,step,allseeds):
    from native import seed_everything,trajectory,finite
    from force6 import soft
    from geometry import metrics
    net.eval()
    if all((W/f'{arm}_{step}_{k}_{j}.json').is_file() for k in TRAIN for j in range(3)):
        return [read(W/f'{arm}_{step}_{k}_{j}.json')['row'] for k in TRAIN for j in range(3)]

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

def lr(step):
    return 5.e-5 if step<=800 else 5.e-6+2.25e-5*(1+math.cos(math.pi*(step-800)/400))

def train_arm(dev,data,cfg,arm):
    import torch,numpy as np
    from native import seed_everything
    from covalent import objective
    from interfrag import load,named10
    from gate_p2 import norms
    mode=MODES[arm]
    active=arm!=ARMS[0]
    net=load(dev,active)
    initial=evaluate(net,data,cfg,mode,arm,0,True)
    net.train()
    pars=list(net.backbone.parameters())
    alpha=cfg['alpha']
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
    names=[k for k,p in net.backbone.named_parameters()]
    hit=set()
    dormant=named10()
    gradient_checks=[]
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
        if step in (1,2,3) or step%200==0:
            vec={k:v for k,v in zip(names,norms([p.grad if p.grad is not None else p.new_zeros(()) for p in pars]).tolist())}
            nonzero={k for k in dormant if vec[k]>0}
            hit.update(nonzero)
            gradient_checks.append(dict(step=step,edges=net.backbone.inter.n if active else 0,
                  active10=len(nonzero),all_active=sum(v>0 for v in vec.values())))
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
            rows=evaluate(net,data,cfg,mode,arm,step,True)
            if step==600:
                mid=rows
                with torch.no_grad():
                    for p,q in zip(pars,saved):p.copy_(q)
                del saved
                net.train()
        elif step%200==0:monitor(step)
    check(len(hit)==(40 if active else 0),'dormant gradient roster')
    write(W/f'{arm}.json',dict(arm=arm,config=sha(R/'CONFIG.json'),uuid=os.environ['CUDA_VISIBLE_DEVICES'],
            monitor=curve,gradient_checks=gradient_checks,awakened=sorted(hit),mode=mode,inter=active,
            history=history,steps={0:initial,600:mid,1200:rows},elapsed_s=time.monotonic()-start,
            peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    status('ARM_DONE',arm=arm)

def process(dev,info,plan):
    import torch
    from gate_p2 import precheck
    from covalent import precalc
    data=torch.load(W/'graphs.pt',weights_only=False,map_location='cpu')
    for ex in data.values():
        for mode in ('Bplus','C'):
            x=ex[mode]
            x.constants=precalc(x,dev)
    if not (R/'INTERFRAG_GATE.json').exists() or not read('INTERFRAG_GATE.json')['passed']:
        check(not SECOND,'preflight required')
        precheck(dev,data,plan)
        gc.collect()
        torch.cuda.empty_cache()
    g=read('INTERFRAG_GATE.json')
    check(g['passed'],'preflight')
    fixed(R/'CONFIG.json',g['config_sha'])
    cfg=read('CONFIG.json')
    check(plan['graph_sha']==cfg['graph_sha'],'graph drift')
    status('GATE_PASS',physical=info['physical'])
    def arm(key):
        if (W/f'{key}.json').exists():
            check(read(W/f'{key}.json')['config']==g['config_sha'],'cannot resume changed config')
            return
        gc.collect()
        torch.cuda.empty_cache()
        train_arm(dev,data,cfg,key)
    if SECOND:
        arm(ARMS[2])
        return
    child=None
    if info['physical']==3 and any(r[0]=='4' and free(r) for r in cards()) and not (W/'C_Inter.json').exists():
        child=subprocess.Popen([sys.executable,'-B','-u',__file__],env=dict(os.environ,P2_SECONDARY='1',CUDA_VISIBLE_DEVICES=''))
    try:
        arm(ARMS[1])
        arm(ARMS[0])
    finally:
        if child:check(child.wait() in (0,72),'secondary arm failed')
    arm(ARMS[2])
    check(all((W/f'{a}.json').exists() for a in ARMS),'incomplete')

if __name__=='__main__':
    plan=read(W/'plan.json')
    check(verify_inputs()==plan['inputs'] and read('CLEAVAGE_BPLUS_AUDIT.json')['passed'],'preflight')
    fixed(R/'CLEAVAGE_BPLUS_AUDIT.json',plan['cpu_sha'])
    fixed(W/'graphs.pt',plan['graph_sha'])
    check(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU entry')
    with exclusive() as info:process(setup(info),info,plan)
    fixed(U1,HASHES[U1])
    status('RELEASED',physical=info['physical'])
