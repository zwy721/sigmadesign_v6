"""One frozen official evaluation. Results are never used for model or sampler changes."""
import traceback
from collections import Counter
from unittest.mock import patch
from decorate_pk import *

def models(z,dev):
    z.c.dev=dev
    enc,c0=z.c.models()
    head=model_v15.DecorationDecoder(enc.width)
    best=z.saved(ARM)
    assert best['arm']=='A' and best['step']==20000 and best['encoder']==sha(CKPT)
    head.load_state_dict(best['decoder'],strict=True)
    c1=linker.C1(enc.width)
    ck=z.saved(NEW)
    assert ck['step']==16000 and ck['stage']==2
    c1.load_state_dict(ck['decoder'],strict=True)
    for net in (enc,c0,c1,head):
        net.to(dev).eval().requires_grad_(False)
        assert all(not m.training for m in net.modules())
        assert all(not p.requires_grad and p.dtype==torch.float32 and torch.isfinite(p).all() for p in net.parameters())
    z.c.enc=enc
    z.c.dec=c0
    z.c.d=enc.native
    z.c.d.diffuser._so3_diffuser.set_device(dev)
    configure()
    return enc,c0,c1,head

def split_head(z,edge,direction):
    # Use identical native v5 pose / connector_features / template blocks for every arm.
    # The hybrid calls both decoders on the same frozen h. No bias or rescaling.
    def heads(s,ob,h):
        assert torch.equal(ob.pocket_pos,s.pk.xyz) and h.dtype==torch.float32
        linker.finite(h,'connector_features')
        z.c.dec=edge
        logits,options=z.c.heads(s,ob,h)
        if direction is not edge:
            z.c.dec=direction
            try:
                _,options=z.c.heads(s,ob,h)
            finally:
                z.c.dec=edge
        assert len(logits)==len(options)==len(s.atoms)
        assert logits.dtype==np.float32 and np.isfinite(logits).all()
        return logits,options
    return heads

def tests(z,c0,c1,enc,head,old,bank,older,pri):
    audit=dict(passed=False,priors_equal=len(pri),bank=len(bank.bodies),quarantine_920=True,
        training_steps=0,fp32=True,tf32=False,decoder_eval=True,threshold=0)
    try:
        s=z.sample(2); seed=SEEDS[0]; k=0
        t,u=z.prior(2,seed,False)
        o=z.c.pose(s,t,u,k)
        stream=z.basepath.move.rng(s.i,seed,k,'connection_frame')
        h=z.c.connector_features([o],[stream],k)[0][1]
        a=split_head(z,c0,c0)(s,o,h)
        b=split_head(z,c1,c1)(s,o,h)
        c=split_head(z,c1,c0)(s,o,h)
        assert np.array_equal(c[0],b[0]) and np.array_equal(np.concatenate(c[1]),np.concatenate(a[1]))
        assert not np.array_equal(b[0],a[0])
        audit.update(frame='v5 core.pose + connector_features',hybrid_edge_exact=True,hybrid_direction_exact=True)
        switch(z,older)
        r=next(r for r in old if r['gated']['success'] and r['id']==2)
        mol,x,f,occ,ports=reconstruct(z,r,OLD/'tmp/official/samples')
        assert occ
        pk=z.sample(2).pk
        result,_=predict(enc,head,mol,x,f,occ,pk,mol,True)
        assert result['chiral_nonzero']==result['occupied_edits']==0
        audit.update(armA_connected_check=result,port_flags_verified=True,passed=True)
        switch(z,bank)
    finally:
        write(R/'UNIT_TESTS.json',audit)

def assemble(z,name,jobs,pri,edge,direction):
    import tree_decode, rescore
    target=OUT/('samples_'+name)
    saved=R/('ASSEMBLY_'+name+'.json')
    if target.exists() and saved.exists():
        assert read(R/('TIMING_'+name+'.json'))['priors_matched']==147
        return read(saved),target
    if (OUT/'samples').exists():
        (OUT/'samples').rename(OUT/('incomplete_'+str(time.time_ns())))
    counters=Counter()
    solve=tree_decode.solve
    def measured(*args,**kwargs):
        tick=time.perf_counter()
        result=solve(*args,**kwargs)
        counters['dp_s']+=time.perf_counter()-tick
        counters['dp_calls']+=1
        return result
    triggers=[];batches=[];seconds={}
    z.c.dec=edge
    z.c.sample.cache_clear()
    with patch.object(tree_decode,'solve',measured),patch.object(z.basepath.move,'heads',split_head(z,edge,direction)):
        for arm in [MAIN,W1]:
            todo=jobs if arm==MAIN else triggers
            torch.cuda.synchronize()
            t0=time.perf_counter()
            for j in range(0,len(todo),4):
                progress('sampling',model=name,phase=arm,finished=j,total=len(todo))
                batch=todo[j:j+4]
                counters.clear()
                tick=time.perf_counter()
                res=z.simulate(batch,arm,False)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-tick
                batches.append(dict(phase=arm,first=j,jobs=batch,seconds=elapsed,dp_s=counters['dp_s'],
                                    calls=counters['dp_calls'],decode_ms=sum(v['row']['decode_ms'] for v in res)))
                for (i,sd),v in zip(batch,res,strict=True):
                    row=v['row']
                    assert (i,sd)==(row['id'],row['seed'])
                    if arm==MAIN:
                        assert row['init']==pri[i,sd]
                        if row.get('eligible') and not row['success']:triggers.append((i,sd))
                    else:
                        start=z.readj(z.loc(MAIN,i,sd))['row']
                        assert row['init']==start['terminal'] and start['init']==pri[i,sd]
                        assert start['eligible'] and not start['success']
                    for q in v['steps']:
                        assert q['reset_A']==0
                        if arm==MAIN:assert q['alpha']==0.
                    if row['complete']:assert row['steps']==(17 if arm==MAIN else 9)
                    z.dump(z.loc(arm,i,sd),v)
            torch.cuda.synchronize()
            seconds[arm]=time.perf_counter()-t0
    total=sum(seconds.values())
    dp=sum(b['dp_s'] for b in batches)
    timing=dict(model=name,priors_matched=len(pri),n_w1=len(triggers),main_s=seconds[MAIN],w1_s=seconds[W1],
                total_s=total,dp_s=dp,dp_fraction=dp/total,peak_GiB=torch.cuda.max_memory_allocated()/2**30,batches=batches)
    result=[]
    for i,seed in jobs:
        raw=z.readj(z.loc(MAIN,i,seed))['row']
        tail=z.readj(z.loc(W1,i,seed))['row'] if (i,seed) in triggers else None
        use=rescore.choose(raw,tail)
        result.append(dict(id=i,seed=seed,trigger=int(tail is not None),adopt=int(use),selected=W1 if use else MAIN,
                           raw=raw,suffix=tail,gated=tail if use else raw))
    write(R/('TIMING_'+name+'.json'),timing)
    write(saved,result)
    (OUT/'samples').rename(target)
    progress('assembled',model=name,success=sum(x['gated']['success'] for x in result),seconds=total)
    return result,target

def main():
    progress('input locks')
    z,jobs,old,bank,older=load_cpu()
    progress('GPU 4 UUID and FP32')
    dev=gpu()
    enc,c0,c1,head=models(z,dev)
    pri=priors(z,jobs,old)
    tests(z,c0,c1,enc,head,old,bank,older,pri)
    progress('gates passed',priors=len(pri))
    for name,(edge,direction) in zip(NAMES[:3],[(c0,c0),(c1,c1),(c1,c0)],strict=True):
        assemble(z,name,jobs,pri,edge,direction)
    # All endpoint decisions have been locked to disk before reference reconstruction.
    refs=references(z)
    for name in NAMES[:3]:
        score_arm(z,enc,head,name,read(R/('ASSEMBLY_'+name+'.json')),OUT/('samples_'+name),refs)
    switch(z,older)
    score_arm(z,enc,head,NAMES[-1],old,OLD/'tmp/official/samples',refs)
    progress('reference cores')
    truth_control(enc,head,refs)
    assert not torch.is_grad_enabled() and all(p.grad is None for m in (enc,c0,c1,head) for p in m.parameters())
    assert all(sha(R/'code'/n)==v for n,v in read(R/'INPUT_LOCK.json')['code'].items())
    write(R/'INFERENCE_DONE.json',dict(finished=now(),prior_matches=len(pri),scored_arms=NAMES,
          training_steps=0,device=4,official_cases=49,assembled=441,reused=147,truth=49))
    progress('GPU evaluation finished')

if __name__=='__main__':
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        progress('STOP',exception=type(exc).__name__,error=str(exc))
        raise SystemExit(1)
