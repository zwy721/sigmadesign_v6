"""Only the isolated temporary copy of U1 is updated. No optimizer or weight leaves RAM."""
from safety import R,W,H,U1,CKPT,check,read,write,fixed,sha,status,HASHES,SEED
from device import exclusive,setup,verify_ownership
import time

def verify():
    cfg=read('CONFIG.json')
    for f,s in HASHES.items(): fixed(f,s)
    fixed(W/'graphs.pt',cfg['graph_sha256'])
    for f in ('DATA_AUDIT.json','CLEAVAGE_AUDIT.json'):
        fixed(R/f,cfg['audits'][f])
        check(read(f)['passed'],f)
    check(cfg['steps']==600 and cfg['batch']==2 and len(cfg['train'])==8,'probe plan')
    return cfg

def run(dev,cfg):
    import numpy as np
    import torch
    from native import seed_everything,pose,finite,trajectory,original
    from unified_model import UnifiedModel
    from force6 import soft
    from geometry import metrics
    data=torch.load(W/'graphs.pt',map_location='cpu',weights_only=False)
    ck=cfg['graph_sha256']
    check(len(data)==30 and list(data)==cfg['ids'],'frozen panel')
    seed_everything(SEED)
    u=UnifiedModel.load(U1,dev)
    u.denoiser.diffuser._so3_diffuser.set_device(dev)
    pars=list(u.backbone.parameters())
    def loss(batch,t=None):
        a,b=pose(u,batch,t)
        return a+cfg['bondi_weight']*b,a,b
    def gradnorm():
        norm=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
        check(bool(norm>0),'zero gradient')
        return float(norm)
    def peak():
        return torch.cuda.max_memory_allocated()/2**30
    status('STRESS_BEGIN')
    stress=[]
    u.backbone.requires_grad_(True)
    u.train()
    for key in cfg['stress']:
        x=data[key]['B']
        vals=[]
        for rep in range(4): # warm-up plus three synchronised measurements
            seed_everything(SEED+rep)
            u.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0=time.perf_counter()
            obj,a,b=loss([x],[.13])
            torch.cuda.synchronize()
            t1=time.perf_counter()
            fwd=peak()
            obj.backward()
            torch.cuda.synchronize()
            t2=time.perf_counter()
            row=dict(forward_ms=(t1-t0)*1000,backward_ms=(t2-t1)*1000,step_ms=(t2-t0)*1000,
                     forward_GiB=fwd,peak_GiB=peak(),reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                     grad_norm=gradnorm(),native=float(a.detach()),bondi=float(b.detach()))
            if rep: vals.append(row)
            del obj,a,b
        skip=[k for k,p in u.backbone.named_parameters() if p.grad is None]
        stress.append(dict(id=key,aa=x.aa,N_lig=x.N,N_prot=x.P,finite=True,backbone_tensors=len(pars),
                           unused=skip,median_step_ms=float(np.median([v['step_ms'] for v in vals])),
                           peak_GiB=max(v['peak_GiB'] for v in vals),measurements=vals))
        status('STRESS_PASS',id=key,ms=stress[-1]['median_step_ms'],GiB=stress[-1]['peak_GiB'])
    write('STRESS.json',stress)
    u.zero_grad(set_to_none=True)
    u.requires_grad_(False).eval()
    def evaluate(net,key,strategy,grid,arm):
        x=data[key][strategy]
        seed=cfg['seeds'][key]
        seed_everything(seed)
        y=trajectory(net,[x],cfg['grids'][grid])[0]
        finite(y)
        world=(y.double()@x.axes.T+x.origin).numpy()
        clash=soft(y,x.graph.ref_pos[:x.P],x.rl,x.rp)
        row=dict(id=key,source=x.source,aa=x.aa,strategy=strategy,grid=grid,model=arm,seed=seed,
                 soft75=int(clash['pairs75']>0),**clash,**metrics(world,x.xyz,x.ix))
        return row,world
    status('ZEROSHOT_BEGIN')
    ref=original(dev)
    ref.denoiser.diffuser._so3_diffuser.set_device(dev)
    rows=[]
    pre={}
    for grid,ids in [('cubic17',cfg['ids']),('linear40',cfg['grid6'])]:
        for key in ids:
            verify_ownership()
            for s in 'AB':
                for arm,net in [('SigmaDock',ref),('U1',u)]:
                    slot=W/f'{ck[:12]}-{key}-{s}-{grid}-{arm}.json'
                    if not slot.exists():
                        row,world=evaluate(net,key,s,grid,arm)
                        write(slot,dict(row=row,world=world.tolist(),graph_sha=ck))
                    result=read(slot)
                    check(result['graph_sha']==ck,'resume digest')
                    rows.append(result['row'])
                    if grid=='cubic17' and s=='B' and arm=='U1': pre[key]=result
            status('ZEROSHOT',id=key,done=len(rows),total=144)
    check(len(rows)==144,'missing comparisons')
    write('ZEROSHOT_DOCK.json',dict(rows=rows))
    del ref
    torch.cuda.empty_cache()
    ids=cfg['train']
    batch=[data[k]['B'] for k in ids]
    u.backbone.requires_grad_(True)
    opt=torch.optim.AdamW(pars,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    ema=[p.detach().clone() for p in pars]
    curve=[]
    @torch.no_grad()
    def monitor(step):
        u.eval()
        diag=[]
        for j in range(0,len(ids),2):
            seed_everything(SEED+5000+j)
            diag.append([float(v) for v in loss(batch[j:j+2],[.12,.48])])
        v=np.mean(diag,0)
        curve.append(dict(step=step,objective=float(v[0]),native=float(v[1]),bondi=float(v[2])))
        status('FIXED_NOISE',**curve[-1])
        u.train()
    monitor(0)
    status('OVERFIT_BEGIN',ids=ids)
    history=[]
    rng=np.random.default_rng(SEED)
    order=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(1,601):
        if not order: order=rng.permutation(8).tolist()
        ix=[order.pop(),order.pop()]
        seed_everything(SEED+10000+step)
        opt.zero_grad(set_to_none=True)
        total,native,bondi=loss([batch[i] for i in ix])
        total.backward()
        norm=gradnorm()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema,pars,1.-cfg['ema'])
        history.append([step,*ix,float(total.detach()),float(native.detach()),float(bondi.detach()),norm])
        if step%25==0:
            verify_ownership()
            status('OVERFIT',step=step,mean25=float(np.mean([r[3] for r in history[-25:]])),GiB=peak())
        if step%100==0 and step!=600: monitor(step)
    train_peak=peak()
    with torch.no_grad():
        for p,a in zip(pars,ema,strict=True): p.copy_(a)
    monitor(600)
    u.eval().requires_grad_(False)
    post=[]
    for key in ids:
        row,world=evaluate(u,key,'B','cubic17','U1_EMA600')
        post.append(dict(id=key,before=pre[key]['row'],after=row))
        write(W/(key+'.endpoints.json'),dict(before=pre[key]['world'],after=world.tolist()))
        status('ENDPOINT',id=key)
    write('OVERFIT_PROBE.json',dict(paired=post,monitor=curve,peak_GiB=train_peak,
          columns=['step','index1','index2','loss','native','bondi','grad_norm'],training=history))
    verify_ownership()

if __name__=='__main__':
    cfg=verify()
    with exclusive() as info:
        dev=setup(info)
        run(dev,cfg)
    fixed(U1,HASHES[U1])
    status('GPU_RELEASED',physical=info['physical'])
