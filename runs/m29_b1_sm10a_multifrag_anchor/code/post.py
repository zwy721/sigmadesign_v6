"""The only transition from selection to development inference."""
from safety import *
from control import exclusive,verify,UUID,ownership
import subprocess,time,concurrent.futures as futures
from watch267 import conflict
def locked():
    gate=read('GATE0.json')
    check(gate['passed'] and read('CONFIG.json')['devices']==list(UUID.values()),'gate/device')
    fixed(R/'CONFIG.json',gate['config'])
    fixed(R/'CODE_LOCK.json',read('CONFIG.json')['code'])
    d=read('DECISION_LOCK.json')
    fixed(R/'VALIDATION.json',d['curve_sha'])
    fixed(R/'CONFIG.json',d['config_sha'])
    v=read('VALIDATION.json')
    check([x['step'] for x in v]==list(range(0,6001,1000)),'validation budget')
    eligible=[]
    for x in v[1:]:
        check(x['score']==.5*(x['V2']['median']+x['V3']['rmsd']),'score drift')
        if all(x['V1'][k]/v[0]['V1'][k]<=1.05 for k in ('pose','trajectory')):eligible.append(x)
    best=min(eligible,key=lambda x:(x['score'],x['step']))
    check(all(d[k]==val for k,val in best.items()),'winner mismatch')
    fixed(TMP/d['file'],d['sha256'])
    for f,h in read('ACCEPTANCE_PLAN.json')['baseline_sha'].items():fixed(M28/f,h)
    return d
def setup():
    rank=int(os.environ['B1_RANK'])
    ownership(rank)
    uuid=list(UUID.values())[rank]
    check(os.environ['CUDA_VISIBLE_DEVICES']==uuid and 'torch' not in sys.modules,'isolation')
    import torch
    from gate import precision
    precision(False)
    p=torch.cuda.get_device_properties(0)
    check(torch.cuda.device_count()==1 and 'GPU-'+str(p.uuid).removeprefix('GPU-')==uuid,'selftest')
    torch.cuda.set_per_process_memory_fraction(64*2**30/p.total_memory)
    check(torch.arange(5.,device='cuda').square().sum()==30,'selftest')
    torch.set_grad_enabled(False)
    check(torch.cuda.mem_get_info()[0]>=76*2**30,'nonempty card')
    key=Path(sys.argv[0]).stem
    write(TMP/f'{key}_device{rank}.json',dict(rank=rank,physical=list(UUID)[rank],uuid=uuid,pid=os.getpid(),
        ema=read('DECISION_LOCK.json')['sha256'],fp32=True))
    print('BLIND_DEVICE',rank,uuid,os.getpid(),flush=True)
    return rank
def run():
    verify()
    locked()
    check(not os.environ['CUDA_VISIBLE_DEVICES'],'parent')
    for f,h in read('BLIND_CODE_LOCK.json').items():fixed(Path(f),h)
    def task(cmd,env):
        subprocess.run([sys.executable,'-Bu','code/'+cmd+'.py'],env=env,check=True)
    task('prepare29',os.environ)
    for name in ['crystal','develop']:
        while True:
            with exclusive() as env:
                jobs=[]
                try:
                    for rank,uuid in enumerate(UUID.values()):
                        gpu=dict(env,CUDA_VISIBLE_DEVICES=uuid,B1_RANK=str(rank),OUT=str(TMP/f'engine_{rank}'))
                        jobs.append(subprocess.Popen([sys.executable,'-Bu',f'code/{name}.py'],env=gpu))
                    while any(j.poll() is None for j in jobs):
                        check(all(j.poll() in (0,None) for j in jobs),'failed shard '+name)
                        other=conflict(os.getpid())
                        if other:
                            status('BLIND_CONFLICT',physical=other)
                            break
                        time.sleep(2)
                    else:
                        check(all(j.wait()==0 for j in jobs),'incomplete stage '+name)
                        status('BLIND_COMPLETE',name=name)
                        break
                finally:
                    for j in jobs:
                        if j.poll() is None:j.terminate()
                    for j in jobs:j.wait()
            time.sleep(20)
    for name in ['scoring29','report29']:task(name,os.environ)
if __name__=='__main__':run()
