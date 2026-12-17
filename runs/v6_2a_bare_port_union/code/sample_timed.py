"""Two independent zero-training replays with identical batch order and clocks."""
import sys,time,subprocess
from load_frozen import *

def device_load():
    return subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used,utilization.gpu',
                      '--format=csv,noheader,nounits'],text=True).strip()

def main(which):
    doc=read(R/'BANK_AUDIT.json')
    assert doc['static_gate'] and doc['chemistry_gate']
    preflight(which)
    ids=init(which)
    z=assembly.z
    z.c.dev=torch.device('cuda:0')
    enc,dec=z.c.models()
    z.c.enc=enc.to(z.c.dev).eval().requires_grad_(False)
    z.c.dec=dec.to(z.c.dev).eval().requires_grad_(False)
    z.c.d=enc.native
    z.c.d.diffuser._so3_diffuser.set_device(z.c.dev)
    configure()
    for model in [z.c.enc,z.c.dec,z.c.d]:
        assert not model.training
        for p in model.parameters():
            assert p.dtype==torch.float32 and not p.requires_grad
            finite(p,'frozen parameters')
    assert not torch.is_autocast_enabled() and torch.get_float32_matmul_precision()=='highest'
    priors={}
    saved_init={(r['id'],r['seed']):r['raw']['init'] for r in read(OLD/'ASSEMBLY.json')}
    jobs=[(i,seed) for i in ids for seed in SEEDS]
    assert len(jobs)==147 and list(saved_init)==jobs
    for i,seed in jobs:
        if i in UNLOCK:t,u=z.start(i,seed)
        else:
            fp=F/'official/prior'/f'{i}_{seed}.pt'
            assert sha(fp)==z.proto['priors'][fp.name]
            h=z.saved(fp)
            assert (h['i'],h['seed'])==(i,seed)
            t,u=h['T'],h['R']
        assert t.dtype==u.dtype==torch.float32
        assert z.hash_t(t,u)==saved_init[i,seed],(i,seed,'prior')
        z.validate(z.sample(i),t,u)
        priors[i,seed]=(t,u)
    def prior(i,seed,write):
        assert not write
        return tuple(x.clone() for x in priors[i,seed])
    z.prior=prior
    print(now(),'identical priors',len(priors),flush=True)
    import tree_decode
    # Timing wrappers forward the same arguments and return untouched results.
    predict=z.predict
    solve=tree_decode.solve
    perf=Counter(); final_logits={}
    def measure(*args,**kwargs):
        t=time.perf_counter()
        result=solve(*args,**kwargs)
        perf['dp_s']+=time.perf_counter()-t
        perf['dp_calls']+=1
        return result
    tree_decode.solve=measure
    def capture(tasks,k):
        values=predict(tasks,k)
        if k==17 and tasks[0].arm==assembly.BASELINE:
            for task,(scores,options) in zip(tasks,values,strict=True):
                if not np.isfinite(scores).all():raise FloatingPointError('C0 terminal')
                final_logits[task.i,task.seed]=scores.copy()
        return values
    z.predict=capture
    triggers=[];packs=[];summaries=[];evidence=[];times={}
    start_load=device_load()
    for arm in (assembly.BASELINE,assembly.SUFFIX):
        todo=jobs if arm==assembly.BASELINE else triggers
        torch.cuda.synchronize()
        start=time.perf_counter()
        for j in range(0,len(todo),4):
            batch=todo[j:j+4]
            perf.clear()
            tick=time.perf_counter()
            results=z.simulate(batch,arm,False)
            torch.cuda.synchronize()
            cost=time.perf_counter()-tick
            packs.append(dict(arm=arm,first=j,count=len(batch),jobs=batch,seconds=cost,
                 dp_s=perf['dp_s'],dp_calls=perf['dp_calls'],open_decode_ms=sum(q['row']['decode_ms'] for q in results)))
            for job,result in zip(batch,results,strict=True):
                row=result['row']
                i,seed=job
                assert job==(row['id'],row['seed'])
                z.dump(z.loc(arm,i,seed),result)
                if arm==assembly.BASELINE:
                    assert row['init']==saved_init[job]
                    if row.get('eligible') and not row['success']:triggers.append(job)
                print(now(),which,arm,i,seed,row['status'],row.get('connected'),row['success'],flush=True)
        torch.cuda.synchronize()
        times[arm]=time.perf_counter()-start
    total=sum(times.values())
    timing=dict(which=which,trajectories=len(jobs),matched_priors=len(priors),phase_s=times,wall_s=total,
        mean_s=total/len(jobs),sim_s=sum(p['seconds'] for p in packs),triggered=len(triggers),
        dp_s=sum(p['dp_s'] for p in packs),dp_calls=sum(p['dp_calls'] for p in packs),pack_count=len(packs),
        open_decode_s=sum(p['open_decode_ms'] for p in packs)*.001,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        gpu_MiB_and_util_before=start_load,gpu_MiB_and_util_after=device_load(),batches=packs)
    write(R/('TIMING_'+which+'.json'),timing)
    import rescore
    for i,seed in jobs:
        item=z.readj(z.loc(assembly.BASELINE,i,seed))
        raw=item['row']
        trigger=(i,seed) in triggers
        tail=z.readj(z.loc(assembly.SUFFIX,i,seed))['row'] if trigger else None
        use=rescore.choose(raw,tail)
        summaries.append(dict(id=i,seed=seed,trigger=int(trigger),adopt=int(use),
            selected=assembly.SUFFIX if use else assembly.BASELINE,raw=raw,suffix=tail,gated=tail if use else raw))
        evidence.append(dict(id=i,seed=seed,logit=final_logits[i,seed].tolist() if (i,seed) in final_logits else None,
            blocked=[a for a in item['audit'] if a['k']==17],fallbacks=item['fallbacks']))
    write(R/('ASSEMBLY.json' if which=='union' else 'ASSEMBLY_control.json'),summaries)
    write(R/('C0_'+which+'.json'),evidence)
    if which=='control':
        old=read(OLD/'ASSEMBLY.json')
        for h,v in zip(old,summaries,strict=True):
            assert (v['id'],v['seed'])==(h['id'],h['seed'])
            for key in ('raw','gated'):
                for k in ['init','connected','physical','success','output','terminal']:
                    assert h[key].get(k)==v[key].get(k),(v['id'],v['seed'],key,k)
    print(now(),'complete',which,len(summaries),total,'seconds',flush=True)
if __name__=='__main__':main(sys.argv[1])
