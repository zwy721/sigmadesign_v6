"""Use the locked v6-4a Engine and proposal loop. Only the proposer and static solver change."""
from fixed_eval import R,A,U,V,F,C0,BIG,SEAL,sha,assets,state,execute,oldread,read,write,os,panel,snapshot,restore
from gpu4 import finger
from lock4 import prepare,source_lock,scoped_protocol,VM,SUFFIX,MAIN
from generate4 import logrow,decide,fail
from backend4 import Pockets,Engine,to_world,gpu
from data4 import Store
from witness_b import Solver
from draw4 import Generator
from collections import Counter
from pathlib import Path
import backend4
import torch,time,numpy as np
from rdkit import Chem

def protocol(directory):
    cfg=read('CONFIG.json')
    doc=oldread('BACKEND_LOCK.json')
    assert cfg['backend_sha']==sha(A/'BACKEND_LOCK.json')
    assert doc['hashes']==source_lock() and cfg['solver_sha']==sha(U/'code/witness_b.py')
    assert assets()==doc['assets']
    os.environ['OUT']=str(directory)
    os.environ['OFF']=str(R/'tmp/no_reference_access')
    assert prepare(directory)==doc['scoped_protocol_sha']
    import probe as z, rescore
    assert Path(z.__file__)==F/'code/probe.py' and Path(z.c.__file__)==VM/'core.py'
    assert z.O==directory and not z.rows
    assert z.proto==scoped_protocol() and z.cfg['final']['threshold']==.5
    assert z.proto['sources'][SUFFIX]==MAIN and SUFFIX in z.fixed and MAIN not in z.fixed
    assert z.c.ck==C0.relative_to(V)
    z.activate(MAIN)
    return z,rescore

def generate():
    assert (R/'logs/release.exit').read_text().strip()=='0'
    snapshot()
    doc,plan=panel()
    tests=read('WITNESS_UPGRADE_TESTS.json')
    tasks=read('TEST_TASKS.json')
    cfg=read('CONFIG.json')
    assert tests['passed'] and tasks['final']==tests['selection']==sha(R/(SEAL+'.json'))
    for key,n in [('donors','test_dev_DONORS.json'),('bags','REFERENCE_BAGS.json'),
                  ('test_cache','CACHE_test_dev.json'),('plans','TEST_REFERENCES.json')]:
        assert tasks[key]==sha(A/n)
    assert tasks['slots']==oldread('TEST_TASKS.json')['slots']
    assert tasks['slots']==[dict(pocket=r['pocket'],seed=k,method=m) for r in plan for k in doc['seeds'] for m in doc['sampler']['groups']]
    smoke=oldread('BACKEND_SMOKE_TEST.json')
    assert smoke['passed'] and sha(A/'code/backend4.py')==smoke['backend_code']
    backend4.read=oldread  # Engine consults only the frozen encoder + checkpoint + code locks.
    store=Store(final=True)
    assert not (R/'PROPOSALS.jsonl').exists()
    assert read('TEST_CACHE_AUDIT.json')['regenerated']==0
    sol=Solver()
    dest=BIG/'denovo'
    assert not dest.exists() and not (R/'TASKS.jsonl').exists()
    z,rc=protocol(dest/'run')
    dev=gpu('4-generation')
    model=restore(dev,doc['recipe'],doc['checkpoint']['sha256']).requires_grad_(False)
    assert model.mode==doc['features']
    digest=finger(model)
    generator=Generator(model,store,dev,cfg)
    tasks0=decide(generator,sol,tasks['slots'],oldread('REFERENCE_BAGS.json'),cfg,doc)
    expected={r['id']:r['new'] for r in tests['reference']['pairs']}
    for rec in tasks0:
        if rec['method']=='Reference-Bag':
            assert rec['accepted']==(expected[rec['pocket']]['status']=='feasible')
    assert finger(model)==digest
    del generator,model,store
    torch.cuda.empty_cache()
    write('PROPOSAL_DECISIONS.json',tasks0)
    source=Pockets(final=True)
    engine=Engine(sol,z,rc,dev)
    assert engine.identity==smoke['before']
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
    assert sha(U/doc['checkpoint']['file'])==doc['checkpoint']['sha256']
    panel()
    write('FROZEN_AFTER.json',dict(proposer_before_after=digest,before=engine.identity,after=engine.fingers(),assets=assets(),backend_sha=sha(A/'BACKEND_LOCK.json'),
        test_tasks_sha=sha(R/'TEST_TASKS.json'),jobs_sha=sha(R/'TASKS.jsonl'),proposals_sha=sha(R/'PROPOSALS.jsonl'),
        tasks=360,calls=calls,total_elapsed_s=time.monotonic()-t0))
    state('4','360 个任务均有终态，已复核冻结模型与源码')
if __name__=='__main__':execute('4-generate',generate)
