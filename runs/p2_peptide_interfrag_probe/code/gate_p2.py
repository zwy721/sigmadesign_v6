"""Preflight on discarded in-memory networks. Production jobs always reload U1."""
from safety import *
import torch
from native import seed_everything,finite
from torch_geometric.data import Batch
from interfrag import named10,load
from covalent import objective
from device_p2 import verify_ownership

@torch.no_grad()
def compare(off,on,data,audit):
    off.eval();on.eval()
    bb=on.backbone
    ref=dict(off.backbone.named_parameters())
    live=dict(bb.named_parameters())
    outputs=[n for n in named10() if n.endswith('.6.weight')]
    changed=[n for n in ref if not torch.equal(ref[n],live[n])]
    check(set(changed)==set(outputs) and all(not live[n].any() for n in outputs),'weight diff')
    new=list(set(live)-set(ref))
    check(new==['distance_encoders.inter_fragments.bessel_fn.bessel_weights'],'radial basis')
    rows=[]
    bb.inter.max_residual=[]
    for mode in ('Bplus','C'):
        for j,k in enumerate(TRAIN):
            x=data[k][mode]
            b=Batch.from_data_list([x.graph.clone()]).to('cuda')
            z,t,r,_=off.denoiser._get_initial_states(b)
            seed_everything(SEED+j)
            shifted=off.denoiser._apply_transformations(z,b,t,r,r,t+.12*torch.randn_like(t))
            for label,pos in [('source',z),('displaced',shifted)]:
                vals=[]
                for net in (off,on):
                    seed_everything(SEED+5000+j)
                    batch=net.denoiser._update_batch(b.clone(),z,pos)
                    f,h=net(batch,z.new_tensor([.12]),return_both=True)
                    finite(f,h)
                    vals.append((f,h))
                errs=[(v-u).abs().max().item() for v,u in zip(*vals)]
                check(bb.inter.n>0,'inactive gate sample')
                if label=='source':
                    check(bb.inter.n==audit['rows'][audit['ids'].index(k)][mode]['spatial']['directed'],'edge count change')
                rows.append(dict(id=k,mode=mode,pose=label,edges=bb.inter.n,force=errs[0],scalar=errs[1]))
    residual=float(torch.stack(bb.inter.max_residual).max())
    check(len(bb.inter.max_residual)==len(rows)*8,'missing layer')
    bb.inter.max_residual=None
    return dict(rows=rows,force_max=max(q['force'] for q in rows),scalar_max=max(q['scalar'] for q in rows),
                max_branch_message=residual,changed=changed,added=new,existing_identical=len(ref)-len(changed))

def norms(v):
    vals=torch.stack(torch._foreach_norm(list(v)))
    finite(vals)
    return vals

def calibrate(off,on,data,conf):
    details={}
    for arm,mode in MODES.items():
        net=off if arm==ARMS[0] else on
        net.train()
        pars=list(net.backbone.parameters())
        rows=[]
        for j in range(0,8,2):
            seed_everything(SEED+8000+j)
            _,native,_,v,count=objective(net,[data[k][mode] for k in TRAIN[j:j+2]],1.,conf['loss']['bondi'],[.12,.20])
            check(count==2,'noise')
            def grad(y,retain):
                g=torch.autograd.grad(y,pars,retain_graph=retain)
                return norms(g).norm().item()
            rows.append(dict(pair=TRAIN[j:j+2],native=grad(native,True),cov=grad(v.sum(),False)))
        ratio=(sum(r['cov']**2 for r in rows)/sum(r['native']**2 for r in rows))**.5
        details[arm]=dict(rows=rows,ratio=conf['alpha']*ratio,individual_alpha=.25/ratio)
    pooled=(sum(r['cov']**2 for d in details.values() for r in d['rows'])/
            sum(r['native']**2 for d in details.values() for r in d['rows']))**.5
    return dict(method='P1 RMS ratio over 4 low-t pairs per arm. Common P1 weight held fixed to isolate edges and cuts.',
                times=[.12,.20],target=.25,seed=SEED+8000,alpha=conf['alpha'],by_arm=details,
                pooled_ratio=pooled*conf['alpha'],pooled_alpha=.25/pooled)

def wake(dev,x,conf):
    # The 32 matrices before a zero projection have dL/dW=0 until that projection moves.
    net=load(dev,True)
    named=dict(net.backbone.named_parameters())
    terminal=[k for k in named10() if k.endswith('.6.weight')]
    opt=torch.optim.AdamW([named[k] for k in terminal],lr=conf['lr'],weight_decay=conf['wd'])
    tests=[]
    for step in range(2):
        seed_everything(SEED+3800)
        net.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        loss,*_=objective(net,[x],conf['alpha'],conf['loss']['bondi'],[.13])
        torch.cuda.synchronize()
        mid=time.perf_counter()
        loss.backward()
        torch.cuda.synchronize()
        end=time.perf_counter()
        peak=torch.cuda.max_memory_allocated()/2**30
        gs=[p.grad for p in named.values()]
        check(all(t is not None for t in gs),'unconnected stress tensor')
        magnitudes=dict(zip(named,norms(gs).tolist()))
        branch={k:magnitudes[k] for k in named10()}
        live={k for k,v in branch.items() if v>0}
        tests.append(dict(pass_index=step,ms=(end-start)*1000,forward_ms=(mid-start)*1000,backward_ms=(end-mid)*1000,
            edges=net.backbone.inter.n,peak_GiB=peak,finite=len(gs),active=sum(v>0 for v in magnitudes.values()),
            active10=len(live),gradient10=branch,bessel_grad=magnitudes['distance_encoders.inter_fragments.bessel_fn.bessel_weights']))
        check(live==set(terminal if step==0 else named10()),'type 10 gradients '+str(len(live)))
        if not step:
            torch.nn.utils.clip_grad_norm_(net.backbone.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    return tests

def precheck(dev,data,conf):
    g=dict(passed=False,dormant=named10(),initial_sha=sha(U1),policy='projection update on disposable copy only')
    try:
        off=load(dev,False)
        on=load(dev,True)
        audit=read('CLEAVAGE_BPLUS_AUDIT.json')
        audit['ids']=conf['ids']
        a=compare(off,on,data,audit)
        g['equivalence']=a
        status('EQUIVALENCE',f=a['force_max'],h=a['scalar_max'])
        check(max(a['force_max'],a['scalar_max'],a['max_branch_message'])<=1e-5,'physical field drift')
        verify_ownership()
        conf['calibration']=calibrate(off,on,data,conf)
        status('RATIO',value=conf['calibration']['pooled_ratio'])
        check(.20<=conf['calibration']['pooled_ratio']<=.30,'gradient scale')
        del off,on
        import gc
        gc.collect()
        g['stress']={}
        for k in conf['stress']:
            g['stress'][k]=wake(dev,data[k]['Bplus'],conf)
            gc.collect()
            status('AWAKE',id=k,counts=[r['active10'] for r in g['stress'][k]])
        write('CONFIG.json',conf)
        g.update(passed=True,config_sha=sha(R/'CONFIG.json'))
    except BaseException as e:
        g['failure']=repr(e)
        raise
    finally:write('INTERFRAG_GATE.json',g)
