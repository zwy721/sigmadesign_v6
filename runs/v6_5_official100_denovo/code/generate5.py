"""Single-model worker. Only a hash, graph, element and independent seed enter the sampler."""
from common5 import *
from gpu5 import gpu,load_proteins,finger
from lock4 import prepare,source_lock,scoped_protocol,VM,SUFFIX,MAIN
from generate4 import logrow,fail
from backend4 import Engine,to_world
from data4 import Store
from witness_b import Solver
from draw4 import Generator,proposal_seed,reject_class
import backend4
import torch,numpy as np
from rdkit import Chem
def protocol(directory):
    cfg=read(ROOT/'CONFIG.json')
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


class ProteinStore(Store):
    def __init__(self):
        doc=read(ROOT/'protein/CACHE.json')
        p=EXT/'features.pt'
        assert sha(p)==doc['sha'] and doc['n']==100 and read(ROOT/'protein/UNIT_TESTS.json')['passed']
        self.data={k:v.numpy() for k,v in torch.load(p,weights_only=True,map_location='cpu').items()}
        self.donors={h:h for h in self.data}
        for h,v in self.data.items():
            assert v.dtype==np.float32 and np.isfinite(v).all() and hashlib.sha256(v.tobytes()).hexdigest()==doc['index'][h]['sha']
    def one(self,h):return self.data[h]

def restore(dev,name):
    from model4 import get_model
    from train4 import param_digest
    _,_,src,tag,h=ARMS[name]
    p=src/('best_'+tag+'.pt')
    assert sha(p)==h
    ck=torch.load(p,weights_only=True,map_location='cpu')
    assert ck['tag']==tag and ck['config']==sha(src/'CONFIG.json')
    model=get_model('EqV2')
    if name=='R1_CD_Reg':
        for m in model.modules():
            if isinstance(m,torch.nn.Dropout):m.p=.20
    model.load_state_dict(ck['weights'],strict=True)
    assert param_digest(model)==ck['digest']
    return model.eval().requires_grad_(False).to(dev)

def propose(gen,sol,plan,cfg):
    name=R.name
    tasks=[dict(method=name,id=row['id'],pocket=row['pocket'],backend_target=row['pocket'],slot=10*row['id']+j,
        seed=sd,attempts=0,accepted=False,proposal_failures=[],proposal_s=0.) for row in plan for j,sd in enumerate(SEEDS)]
    assert len(tasks)==1000
    with (R/'PROPOSALS.jsonl').open('x') as f:
        for start in range(0,1000,100):
            jobs=tasks[start:start+100]
            for k in range(8):
                if not jobs:break
                t=time.monotonic()
                bags=gen.sample([(r['pocket'],r['seed']) for r in jobs],'Real',ARMS[name][1],k)
                dt=(time.monotonic()-t)/len(jobs)
                retry=[]
                for r,bag in zip(jobs,bags,strict=True):
                    z=sol(bag,25000,True)
                    reason=reject_class(z)
                    logrow(f,dict(slot=r['slot'],id=r['id'],pocket=r['pocket'],seed=r['seed'],attempt=k+1,
                        proposal_seed=proposal_seed(r['pocket'],r['seed'],k),bag=bag,rejection=reason,draw_batch_mean_s=dt,**z))
                    r.update(attempts=k+1,bag=bag,accepted=not reason,layout_total=z['layout_total'])
                    r['proposal_s']+=dt+z['seconds']
                    if k==0:r.update(first_ok=int(not reason),first_bag=bag)
                    if reason:
                        r['proposal_failures'].append([reason,z['reason']]);retry.append(r)
                    else:assert z['witness'] and 2<=len(bag)<=10 and z['layout_total']<=250000
                jobs=retry
            state('1-propose',f'{name} 已完成 {start+100} 个槽位的确定性提议筛选')
    assert all(t['accepted'] or t['attempts']==8 for t in tasks)
    return tasks

def generate():
    name=R.name
    dev=gpu(ARMS[name][0]);bind()
    cfg=read(ROOT/'CONFIG.json')
    assert cfg==config() and sha(ROOT/'CONFIG.json')==read(ROOT/'STAGE0_SEAL.json')['config']
    plan=read(ROOT/'SLOTS.json')['pockets']
    assert sha(ROOT/'SLOTS.json')==read(ROOT/'STAGE0_SEAL.json')['slots']
    assert read(ROOT/'SLOTS.json')['seeds']==SEEDS
    smoke=oldread('BACKEND_SMOKE_TEST.json')
    assert smoke['passed'] and sha(A/'code/backend4.py')==smoke['backend_code']
    backend4.read=oldread
    store=ProteinStore()
    assert len(store.data)==100 and set(store.data)=={p['pocket'] for p in plan}
    sol=Solver()
    assert len(sol.keys)==2183 and '920/C1CCCCCCCCC1' not in sol.keys
    dest=BIG/'denovo'
    assert not dest.exists() and not (R/'TASKS.jsonl').exists()
    z,rc=protocol(dest/'run')
    model=restore(dev,name)
    fp=finger(model)
    generator=Generator(model,store,dev,cfg)
    tasks0=propose(generator,sol,plan,cfg)
    assert finger(model)==fp
    del generator,model,store
    torch.cuda.empty_cache()
    write('PROPOSAL_DECISIONS.json',tasks0)
    source=load_proteins()
    engine=Engine(sol,z,rc,dev)
    assert engine.identity==smoke['before']
    t0=time.monotonic();success=Counter();calls=0
    with (R/'TASKS.jsonl').open('x') as fd:
        for i,job in enumerate(tasks0):
            start=time.monotonic()
            assert i==job['slot'] and job['pocket']==job['backend_target']==plan[i//10]['pocket']
            h=job['pocket'];pk=source[h]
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

            if (i+1)%10==0:
                state('1-3d',f'{name} 已完成 {i+1} / 1000，调用冻结后端 {calls} 次',seconds=time.monotonic()-t0,counts=success)
    engine.verify()
    assert lock_inputs()==read(ROOT/'INPUT_LOCK.json')
    write('FROZEN_AFTER.json',dict(proposer_before_after=fp,before=engine.identity,after=engine.fingers(),backend_sha=sha(A/'BACKEND_LOCK.json'),
        jobs_sha=sha(R/'TASKS.jsonl'),proposals_sha=sha(R/'PROPOSALS.jsonl'),tasks=1000,calls=calls,total_elapsed_s=time.monotonic()-t0))
    state('1',f'{name} 的 1000 个任务均有终态，已复核冻结模型与源码','COMPLETED')
if __name__=='__main__':execute('1-generation',generate)
