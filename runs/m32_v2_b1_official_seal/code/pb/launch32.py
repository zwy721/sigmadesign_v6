from safety import *
from lease32 import lease,monitor,Busy
import subprocess,signal,csv
def inputs():
    fixed(R/'GENERATION_LOCK_CD100.json',read(TMP/'cd_released.json')['lock'])
    check(read(TMP/'cd_released.json')['released'] and len(read('CASE_INDEX.json')['cases'])==3,'CD release')
    a=read('PB_INPUTS.json')
    fixed(R/'PB_PROTOCOL.json',a['protocol'])
    fixed(W/'inputs.json',a['sha256'])
    fixed(R/'code/pb/prepare32.py',a['preprocessor'])
    f=M27/'DIAG_PER_COMPLEX.csv'
    fixed(f,'419b1fe44d81519c7c0fff46de596cac61a16e33465a1babb692f4136769efb5')
    orig={key(z['id'],int(z['seed'])):z['prior_sha256'] for z in csv.DictReader(f.open()) if z['experiment']=='B0-2' and z['pool']=='20' and z['group']=='G1' and z['model']=='SigmaDock_orig'}
    check(len(orig)==600,'G1 prior list')
    pin(W/'prior_orig.json',orig)
    code={k:sha(R/'code'/k) for k in ['pb_gpu.sh','pb/launch32.py','pb/worker32.py','pb/prepare.sh','pb/prepare32.py','pb/safety.py','pb/run.sh','network.py','lease32.py','env.sh']}
    pin(W/'generation_code.json',code)
    for f in ('jobs','generated'):(W/f).mkdir(exist_ok=True)
    return code
def pool(m,cards):
    live=[]
    try:
        for i,d in cards.items():
            env=dict(os.environ,PB_MODE=m,CARD=i,CUDA_VISIBLE_DEVICES=d['uuid'],CAP_MIB='65536',U1_INFERENCE='1')
            with (R/'logs'/f'dock_{m}_{i}.log').open('a') as f:
                live.append(subprocess.Popen([sys.executable,'-Bu','code/pb/worker32.py'],env=env,stdout=f,stderr=f))
            status('PB_GPU',model=m,card=i,worker=live[-1].pid)
        while live:
            if (R/'STOP.json').exists():raise SystemExit(1)
            for proc in live[:]:
                rc=proc.poll()
                if rc is None:continue
                live.remove(proc)
                if rc:raise RuntimeError(m+' worker failed '+str(rc))
            time.sleep(4)
            monitor(cards)
    finally:
        for p in live:
            if p.poll() is None:p.terminate()
        for p in live:p.wait()
def seal(code,jobs):
    tables={}
    for m in ['B1','orig']:
        rows=tables[m]={}
        for i,keys in enumerate(jobs):
            records=[]
            for k,s in keys:
                d=path(m,k,s)
                r=read(d/'pred.json')
                fixed(d/'pred.sdf',r['sha'])
                check((r['id'],r['seed'],r['model'])==(k,s,m),'record')
                rows[key(k,s)]=r
                records.append(r)
            done=read(W/'jobs'/f'{m}_{i}.done')
            check(done['digest']==digest(records) and done['n']==len(records),'PB receipt')
        check(len(rows)==6140,'PB coverage')
    for k,s in tables['orig'].items():
        b=tables['B1'][k]
        check((s['draw'],s['fragments'])==(b['draw'],b['fragments']),'pairing '+k)
    for f,h in code.items():fixed(R/'code'/f,h)
    pin(W/'predictions.json',tables)
    write('GENERATION_LOCK_PB308.json',dict(time=now(),code=code,inputs=sha(R/'PB_INPUTS.json'),protocol=sha(R/'PB_PROTOCOL.json'),
        checkpoints=dict(B1=MODEL_SHA,orig=PLAN['orig_sha']),identical_rigid_draws=6140,prior_checks=dict(orig=600,B1=600),
        seeds=list(range(20)),n_per_model=6140,models=dict(B1='G2',orig='G1'),sha256=sha(W/'predictions.json'),
        output_digest={m:digest(t) for m,t in tables.items()},precision='FP32',tf32=False,independent_processes=True))
def main():
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    check(MODE=='launch' and not os.environ['CUDA_VISIBLE_DEVICES'],'CPU launcher')
    code=inputs()
    jobs=read(W/'inputs.json')['jobs']
    while not (R/'GENERATION_LOCK_PB308.json').exists():
        try:
            with lease('PB308') as cards:
                devices=read('DEVICES.json')
                for i in cards:devices[i].update(workers=1,cap_each_MiB=65536)
                devices['sessions'][-1].update(workers_per_card=1,cap_each_MiB=65536)
                devices['sessions'][0].update(workers_per_card=3,cap_each_MiB=16384)
                write('DEVICES.json',devices)
                for m in ['B1','orig']:
                    if not all((W/'jobs'/f'{m}_{i}.done').exists() for i in range(len(jobs))):pool(m,cards)
                seal(code,jobs)
        except Busy as e:status('YIELD',device=str(e))
    fixed(W/'predictions.json',read('GENERATION_LOCK_PB308.json')['sha256'])
    cd=read('GENERATION_LOCK_CD100.json')
    pin('GENERATION_LOCK.json',dict(cd,cd_sha=sha(R/'GENERATION_LOCK_CD100.json'),pb_sha=sha(R/'GENERATION_LOCK_PB308.json'),
                                cases_sha=sha(R/'CASE_INDEX.json'),devices_sha=sha(R/'DEVICES.json')))
    write(TMP/'released.json',dict(time=now(),lock=sha(R/'GENERATION_LOCK.json'),released=True))
    status('ALL_SEALED')
if __name__=='__main__':guard(main,'pb_supervisor')
