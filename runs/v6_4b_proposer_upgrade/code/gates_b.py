"""Training gates on cached features only. The ligand and the frozen encoder are never loaded."""
from common_b import read,write,state,oldread,RECIPES
from data4 import seed_all
from model4 import finite,IGNORE,nll,encode_targets
from recipe_b import augment,backprop,token_loss,model
from protein4 import rigid
from train4 import param_digest
import numpy as np
import torch

def gates(cd,geo,store,dev):
    seed_all(642000)
    net=model(dev)
    cfg=read('CONFIG.json')
    t=dict(passed=False,updates=0,tests_on='first eight training records and synthetic sequences',parameters=sum(p.numel() for p in net.parameters()))
    write('UNIT_TESTS.json',t)
    try:
        assert t['parameters']==cfg['parameters'] and all(m.p==.20 for m in net.modules() if isinstance(m,torch.nn.Dropout))
        ids=cd.pockets[:8]
        x,mask,real=store.pack(ids,dev)
        v,y,_=cd.get(np.arange(8),dev)
        assert augment(net,(x,mask,real),0)[0] is x
        rng=torch.Generator().manual_seed(642000)
        def f(tokens,*packed):
            r,m,a=net(tokens,*packed)
            finite(r,a)
            return r,m
        with torch.no_grad():
            net.double()
            z=x.double()
            r0,m0=f(v,z,mask,real)
            t['SE3_FP64']=[]
            for _ in range(3):
                rot=z.clone()
                for j in range(8):
                    rot[j,:,128:131]=rigid({'pos':z[j,:,128:131].cpu()},rng)['pos'].to(dev)
                r1,m1=f(v,rot,mask,real)
                diff=float((r1-r0).abs().max())
                t['SE3_FP64'].append(diff)
                assert torch.equal(m0,m1) and diff<1e-10
            net.float()
            scores,support=f(v,x,mask,real)
            t['batch_1_vs_8']=[]
            for j,h in enumerate(ids):
                one,a=f(v[j:j+1],*store.pack([h],dev))
                gap=float((one-scores[j:j+1]).abs().max())
                t['batch_1_vs_8'].append(gap)
                assert torch.equal(a,support[j:j+1]) and gap<1e-5
            order=torch.argsort(net.rank).cpu().tolist()
            a0,_=encode_targets([[k]*6 for k in order[10:18]])
            a1,_=encode_targets([[k,k]+[order[-1]]*4 for k in order[10:18]])
            a0,a1=a0.to(dev),a1.to(dev)
            st=torch.cuda.get_rng_state()
            s0,u0=f(a0,x,mask,real)
            torch.cuda.set_rng_state(st)
            s1,u1=f(a1,x,mask,real)
            t['future_diff']=float((s0[:,:3]-s1[:,:3]).abs().max())
            assert t['future_diff']==0. and torch.equal(u0[:,:3],u1[:,:3])
            assert torch.equal(net.prefix(a0)[0][:,:3],net.prefix(a1)[0][:,:3]) and not torch.equal(s0[:,3:],s1[:,3:])
            # Include forced EOS, repeated cores, EOS as a valid choice and ignored padding.
            vs,ys=encode_targets([[order[0]]*10,[order[-1]]*2])
            s,a=f(vs.to(dev),None,None,torch.zeros(2,device=dev,dtype=torch.bool))
            scores,support,y=torch.cat([scores,s]),torch.cat([support,a]),torch.cat([y,ys.to(dev)])
            assert support[-2,-1].sum()==1 and (y==IGNORE).any()
        raw=scores.detach().requires_grad_()
        t0,s0=nll(raw,support,y)
        t1,s1=token_loss(raw,support,y,0.)
        delta=max(float((l-r).detach().abs().max()) for l,r in [(t0,t1),(s0,s1)])
        t['eps_0_max_abs_diff']=delta
        assert delta<1e-6
        tok,seq=token_loss(raw,support,y,.05)
        finite(tok,seq)
        seq.mean().backward()
        finite(raw.grad)
        t['illegal_gradient_max']=float(raw.grad[~support].abs().max())
        t['eps_005_loss']=float(seq.detach().mean())
        assert t['illegal_gradient_max']==0 and (raw.grad[y==IGNORE]==0).all() and (raw.grad.abs().sum()>0)
        assert tok[-2,-1]==0 and not tok[y==IGNORE].any()
        # Training-only transformations. Check continuous channels change but all
        # coordinates, atom chemistry and discrete IDs remain exact subsets.
        net.train()
        small=mask.clone()
        small[0,7:]=False
        aug,keep,_=augment(net,(x,small,real),1)
        assert torch.equal(aug,augment(net,(x,small,real),1)[0])
        assert not torch.equal(aug,augment(net,(x,small,real),2)[0])
        for j in range(8):
            n=int(small[j].sum());k=int(keep[j].sum())
            assert k==min(n,max(16,n-(n+5)//10))
            original={tuple(row) for row in x[j,small[j],128:143].cpu().tolist()}
            assert all(tuple(row) in original for row in aug[j,keep[j],128:143].cpu().tolist())
        t['augmentation_deterministic']=True
        raw_states=oldread('TRAINING_RESULTS.json')
        for tag in ['GEOM','Proposer_B']:
            z=model(dev,tag)
            assert param_digest(z)==raw_states[tag]['best']['digest']
            t['strict_'+tag]=True
        del z
        torch.cuda.reset_peak_memory_stats()
        largest=np.asarray(sorted(range(cd.n),key=lambda k:-len(store.one(cd.pockets[k])))[:16])
        for recipe in RECIPES:
            nc,ng=cfg['ratio'][recipe]
            net.zero_grad(set_to_none=True)
            loss=backprop(net,cd,geo,store,largest[:nc],[False]*(nc-1)+[True],np.arange(ng),1,dev)
            finite(loss)
            assert net.null_pocket.grad is not None and net.null_pocket.grad.abs().sum()>0
            t[recipe]=loss.tolist()
        t['memory_peak_GiB']=torch.cuda.max_memory_allocated()/2**30
        t['passed']=True
        state('2-gates','掩码平滑、SE(3)、因果、拼批、增广、权重及混合反传检查通过')
    finally:
        write('UNIT_TESTS.json',t)
