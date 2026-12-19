"""360 fixed slots. Only the task's chosen keys and the real, localized protein enter the frozen sampler."""
from base4 import *
from release4 import sealed
from train4 import restore
from draw4 import Generator,reject_class,proposal_seed
from data4 import Store
from backend4 import Engine,protocol,Pockets,Solver,to_world,gpu
from collections import Counter
import torch,time,numpy as np
from rdkit import Chem

def logrow(f,d):
    f.write(json.dumps(d,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda x:x.item())+'\n')
    f.flush()

def decide(generator,sol,tasklist,ref,cfg,doc):
    records={};names=doc['sampler']['groups'];sdlist=doc['seeds']
    with (R/'PROPOSALS.jsonl').open('x') as f:
        for name in names:
            fixed=name=='Reference-Bag'
            mode=name.removeprefix('Proposer-')
            jobs=[(i,t['pocket'],t['seed']) for i,t in enumerate(tasklist) if t['method']==name]
            assert len(jobs)==90
            for i,h,s in jobs:
                records[i]=dict(method=name,slot=i,pocket=h,seed=s,condition=mode,backend_target=h,
                    conditioning_id=None if fixed or mode=='Null' else generator.donors[h] if mode=='Donor' else h,
                    attempts=0,accepted=False,proposal_failures=[],proposal_s=0.)
            for k in range(1 if fixed else doc['retries']):
                if not jobs:break
                start=time.perf_counter()
                if fixed:bags=[tuple(ref[h]) for i,h,s in jobs]
                else:bags=generator.sample([(h,s) for i,h,s in jobs],mode,doc['temperature'],k)
                draw_s=(time.perf_counter()-start)/len(jobs)
                retry=[]
                for (i,h,s),bag in zip(jobs,bags,strict=True):
                    z=sol(bag,doc['solver_limit'],True)
                    reason=reject_class(z)
                    logrow(f,dict(slot=i,pocket=h,method=name,seed=s,attempt=k+1,
                        proposal_seed=None if fixed else proposal_seed(h,s,k),bag=bag,rejection=reason,
                        draw_batch_mean_s=draw_s,**z))
                    row=records[i]
                    row.update(attempts=k+1,bag=bag,accepted=not reason,layout_total=z['layout_total'])
                    row['proposal_s']+=draw_s+z['seconds']
                    if k==0:row.update(first_ok=int(not reason),first_bag=bag)
                    if reason:
                        row['proposal_failures'].append([reason,z['reason']]);retry.append((i,h,s))
                jobs=retry
            state('4-proposal',f'{name} 静态检查完成，{90-len(jobs)} / 90 个任务进入后端')
    assert set(records)==set(range(360))
    for t in records.values():
        assert t['attempts']<=8 and (t['accepted'] or t['attempts']==(1 if t['method']==names[-1] else 8))
    return [records[k] for k in range(360)]

def fail(row):
    return dict(status='fail_proposal',backend=0,trigger=0,adopt=0,raw_s=0.,w1_s=0.,connected=0,physical=0,
        bare_success=0,valid_bare=0,valid_final=0,added=0,success=0,strict=0,failure=sorted({v for v,t in row['proposal_failures']}))

def generate():
    assert (R/'logs/release4.exit').read_text().strip()=='0'
    doc,plan=sealed()
    tasks=read('TEST_TASKS.json');cfg=read('CONFIG.json')
    for source,name in [('donors','test_dev_DONORS.json'),('final','FINAL_SELECTION.json'),('bags','REFERENCE_BAGS.json'),('test_cache','CACHE_test_dev.json')]:
        assert tasks[source]==sha(R/name)
    assert tasks['slots']==[dict(pocket=r['pocket'],seed=k,method=m) for r in plan for k in doc['seeds'] for m in doc['sampler']['groups']]
    assert read('BACKEND_SMOKE_TEST.json')['passed']
    assert sha(R/'code/backend4.py')==read('BACKEND_SMOKE_TEST.json')['backend_code']
    store=Store(final=True)
    sol=Solver()
    dest=BIG/'denovo'
    assert not dest.exists()
    z,rc=protocol(dest/'run')
    dev=gpu('4-generation')
    model=restore(doc['recipe'],dev,doc['checkpoint']['sha256']).requires_grad_(False)
    assert model.mode==doc['features']
    generator=Generator(model,store,dev,cfg)
    tasks0=decide(generator,sol,tasks['slots'],read('REFERENCE_BAGS.json'),cfg,doc)
    del generator,model,store
    torch.cuda.empty_cache()
    write('PROPOSAL_DECISIONS.json',tasks0)
    source=Pockets(final=True)
    engine=Engine(sol,z,rc,dev)
    assert engine.identity==read('BACKEND_SMOKE_TEST.json')['before']
    t0=time.monotonic();success=Counter();calls=0
    with (R/'TASKS.jsonl').open('x') as fd:
        for i,job in enumerate(tasks0):
            start=time.monotonic()
            assert i==job['slot'] and job['pocket']==job['backend_target']
            h=job['pocket']
            if i%12==0:pk=source.get(h)
            assert plan[i//12]['pocket']==h
            folder=dest/f'slot_{i:03}'
            files={}
            if job['accepted']:
                keys=[sol.keys[t] for t in job['bag']]
                # No ground-truth frame, linker, direction, decoration, or witness argument.
                run,bare,full=engine.run(keys,{k:pk[k] for k in ('graph','element')},job['seed'],h,folder)
                calls+=1
                assert run['layout_total']==job['layout_total']
                assert run['valid_bare']==int(bare is not None) and run['valid_final']==int(full is not None)
                for label,m in [('bare',bare),('full',full)]:
                    if m is None:continue
                    world=to_world(m,pk['frame'])
                    assert np.isfinite(world.GetConformer().GetPositions()).all()
                    q=folder/(label+'.rdmol')
                    q.write_bytes(world.ToBinary(int(Chem.PropertyPickleOptions.CoordsAsDouble)))
                    files[label]=dict(path=str(q.relative_to(BIG)),sha256=sha(q))
                if run['success']:
                    assert run['bare_success'] and run['valid_final'] and run['physical']
                    c=run['final_contacts']
                    assert not any(c[k] for k in ('new_intra','new_protein','intra','protein','added_angles_lt85'))
                if run['bare_success'] and not run['success'] and run['status']=='fail_assembly':
                    run['status']='fail_final'
            else:run=fail(job)
            row=dict(**job,output=run,files=files,total_backend_s=time.monotonic()-start if job['accepted'] else 0.)
            success[job['method']]+=int(run['success'])
            logrow(fd,row)
            if (i+1)%12==0:
                state('4',f'已完成 {i+1} / 360，调用冻结后端 {calls} 次',seconds=time.monotonic()-t0,counts=success)
    engine.verify()
    assert sha(R/doc['checkpoint']['file'])==doc['checkpoint']['sha256']
    sealed()
    write('FROZEN_AFTER.json',dict(before=engine.identity,after=engine.fingers(),assets=assets(),backend_sha=sha(R/'BACKEND_LOCK.json'),
        test_tasks_sha=sha(R/'TEST_TASKS.json'),jobs_sha=sha(R/'TASKS.jsonl'),proposals_sha=sha(R/'PROPOSALS.jsonl'),
        tasks=360,calls=calls,total_elapsed_s=time.monotonic()-t0))
    state('4','360 个任务均有终态，已复核冻结模型与源码')
if __name__=='__main__':execute('4-generate',generate)
