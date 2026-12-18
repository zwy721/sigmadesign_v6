"""Only rerun the validation sampler and regenerate reports after the W1 check fix."""
import run as job
from metrics_c1 import *
from report_c1 import report
import traceback,time

def main():
    assert __debug__ and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    prev=read(JOB/'incident_3d/STATE.json')
    assert prev['step']==20000 and prev['detail']['failed_phase']=='3D'
    for p,h in [('DIAGNOSTICS.json','e2d6af8b96c0126fb685a5e06dd8fc26472cf4a9e0fd01dc1ebacac44755ba65'),
                ('CONFIG.json','bfd79ed2bc4b25a80331df3a1c7959a62113d91f15133b902cad3142cf79ccd2'),
                ('UNIT_TESTS.json','c11ab3d4bf905c4cbc5ce91dc4a9c51375b11fcab4069593d8fa658f89ca4fcb')]:
        assert sha(JOB/p)==h
    assert read(JOB/'UNIT_TESTS.json')['passed']
    result=read(JOB/'DIAGNOSTICS.json')
    assert result['validation']==read(JOB/'VALIDATION.json') and len(result['validation'])==18
    job.history.extend(result['validation'])
    job.state.update(stage=2,step=20000,total_steps=20000,best_step=16000,best_score=prev['best_score'],
                     training_pid=prev['pid'],started=prev['started'],recovered='incident_3d')
    job.start-=time.time()-datetime.datetime.fromisoformat(prev['started']).timestamp()
    job.progress('check_sampling_inputs')
    assert verify()==read(JOB/'CONFIG.json')['inputs']
    for spec,s in zip(job.specs,result['stages'],strict=True):
        assert spec['steps']==s['steps'] and sha(BIG/spec['best'])==s['sha256']
    assert sha(JOB/'best_linker_c1.pt')==result['stages'][1]['sha256']
    data=Data()
    assert panel(data)==read(JOB/'CONFIG.json')['sampler']['ids']
    z=setup_sampler(data)
    dev=job.setup_gpu()
    job.progress('sampling_preflight_passed')
    enc=FrozenEncoder(CKPT,Path(os.environ['SIGMADOCK_CACHE']),dev).eval().requires_grad_(False)
    nets={'C0':baseline(enc.width,dev),'C1':job.load_best(C1(enc.width).to(dev),job.specs[1])}
    assert all(p.dtype==torch.float32 for m in [enc,*nets.values()] for p in m.parameters())
    result['sampling']=simulate(data,z,enc,nets,job.progress)
    torch.cuda.synchronize()
    before=BIG/'sampler/samples'/MAIN
    current=z.O/'samples_C0'/MAIN
    matched=[]
    for i in panel(data):
        p=f'{i}_{SIM_SEED}.json'
        a,b=[read(root/p)['row'] for root in (before,current)]
        assert a['init']==b['init']
        if all(a.get(k)==b.get(k) for k in ['terminal','output','connected','physical','success']):matched.append(i)
    result['sampling_recovery']=dict(reason='W1 starts at the terminal state of MAIN; validate prior and terminal separately',
        preserved_original='incident_3d',original_C0_reproduced=len(matched),trajectory_path=str(z.O))
    result['peak_GiB']=max(1.663,torch.cuda.max_memory_allocated()/2**30)
    result['wall_seconds']=round(time.monotonic()-job.start,2)
    save(JOB/'RESULTS_C1.json',result)
    report(result)
    job.progress('complete',stages=result['stages'],C0_main_reproduced=len(matched))
if __name__=='__main__':
    try:main()
    except BaseException as e:
        job.progress('stopped',failed_phase=job.state.get('phase'),error=repr(e))
        traceback.print_exc()
        raise
