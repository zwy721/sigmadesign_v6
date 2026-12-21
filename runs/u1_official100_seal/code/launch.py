"""Locks are held by the CPU supervisor until both panels are committed."""
from safety import *
from protocol import ARMS,SEEDS
import subprocess,contextlib,signal
from runtime import cards,free,busy
@contextlib.contextmanager
def acquire():
    locks={}
    try:
        while not locks:
            for row in sorted(cards()):
                i,name,u,total,avail,use=row
                if i not in ('3','4') or not free(row):continue
                p=LOCKS/f'gpu_{i}.lock'
                try:fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
                except FileExistsError:continue
                receipt=dict(physical=i,name=name,uuid=u,free_MiB=int(avail),pid=os.getpid(),task=R.name,time=now())
                with os.fdopen(fd,'w') as f:
                    ino=os.fstat(f.fileno()).st_ino
                    json.dump(receipt,f)
                locks[i]=(p,ino,receipt)
                again=next(x for x in cards() if x[0]==i)
                if again[2]!=u or not free(again):
                    if p.stat().st_ino==ino:p.unlink()
                    del locks[i]
            if not locks:
                status('WAIT_FREE_3_OR_4')
                time.sleep(30)
        yield [v[-1] for v in locks.values()]
    finally:
        for p,ino,_ in locks.values():
            if p.exists() and p.stat().st_ino==ino:p.unlink()
def lock_generation():
    cfg=read('CONFIG.json')
    slots=[]
    audits={}
    receipts={}
    for panel in 'BC':
        done=read(TMP/(panel+'_done.json'))
        check(done['config']==sha(R/'CONFIG.json') and done['model']==MODEL_SHA,'panel drift')
        a=audits[panel]=read(TMP/('audit_'+panel+'.json'))
        check(a['loads']==[MODEL.name] and (panel!='C' or 'R1' in a['hooks']),'loading audit')
        receipts[panel]=digest(done)
        for p,h in done['files'].items():fixed(TMP/p,h)
        for s in range(1000):
            folder=TMP/panel/f'{s:04}'
            for m in ('NN','A3'):
                p=folder/(m+'.json')
                doc=read(p)
                check([doc[k] for k in ['slot','pocket','seed','panel','mode']]==
                      [s,cfg['pockets'][s//10]['pocket'],SEEDS[s%10],panel,m],'slot mismatch')
                rec=dict(arm=f'{panel}_U1_{m}_D2',slot=s,id=s//10,seed=SEEDS[s%10],decision_sha=sha(p))
                if panel=='C':rec['proposal_sha']=sha(folder/'proposal.json')
                for d,row in doc['results'].items():
                    o=row['output']
                    f=row['files'].get('full')
                    if o['success']:check(f is not None,'missing accepted molecule')
                    if f:fixed(TMP/f['path'],f['sha256'])
                    rec[d]=dict(status=o['status'],success=o['success'],strict=o['strict'],
                                world_sha256=f['sha256'] if f else None)
                slots.append(rec)
    check(len(slots)==4000 and len(set((v['arm'],v['slot']) for v in slots))==4000,'slot coverage')
    fixed(MODEL,MODEL_SHA)
    if (R/'STOP.json').is_file():raise SystemExit(1)
    write('GENERATION_LOCK.json',dict(time=now(),checkpoint=MODEL_SHA,config=sha(R/'CONFIG.json'),
        gate=sha(R/'UNIT_TESTS.json'),workers=audits,journals=receipts,slots=slots,
        code={k:sha(R/'code'/k) for k in ['gpu.sh','env.sh','launch.py','infer.py','protocol.py','safety.py']}))
    status('SEALED',slots=len(slots),digest=sha(R/'GENERATION_LOCK.json'))
def supervise(devices):
    active={}
    def run(panel):
        info=devices[-1] if panel=='C' else devices[0]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=info['uuid'],PANEL=panel,CARD=info['physical'],
                 OUT=str(TMP/('engine_'+panel)),U1_INFERENCE='1',U1_MODEL=MODEL.name)
        err=TMP/(panel+'_error.json')
        if err.exists():err.replace(TMP/(panel+'_error_'+str(time.time_ns())+'.json'))
        with (R/f'logs/{panel}.log').open('a') as f:
            active[panel]=subprocess.Popen([sys.executable,'-B','-u','code/infer.py'],env=env,stdout=f,stderr=f)
        status('WORKER_STARTED',panel=panel,card=info['physical'],worker=active[panel].pid)
    pending=[k for k in 'BC' if not (TMP/(k+'_done.json')).exists()]
    try:
        while active or pending:
            if (R/'STOP.json').exists():raise SystemExit(1)
            if pending and len(active)<len(devices) and (pending[0]=='B' or (R/'UNIT_TESTS.json').exists()):
                run(pending.pop(0))
            for k,proc in list(active.items()):
                rc=proc.poll()
                if rc is None:continue
                del active[k]
                if (R/'STOP.json').exists():raise SystemExit(1)
                if rc or not (TMP/(k+'_done.json')).exists():
                    p=TMP/(k+'_error.json')
                    err=read(p) if p.is_file() else dict(kind='worker_exit',detail='return code '+str(rc))
                    n=recover('GPU/'+err['kind'],err['detail'],k)
                    status('RECOVER',panel=k,kind=err['kind'],attempt=n)
                    time.sleep(12*n)
                    pending.insert(0,k)
            time.sleep(1)
        lock_generation()
        check(not any(uid==d['uuid'] for uid,pid in busy() for d in devices),'GPU process still active')
    finally:
        for p in active.values():
            if p.poll() is None:p.terminate()
        for p in active.values():p.wait()
def launch():
    check(not os.environ.get('CUDA_VISIBLE_DEVICES') and not PANEL,'supervisor must run CPU-only')
    if not (R/'RECOVERY.json').exists():write('RECOVERY.json',[])
    if (R/'GENERATION_LOCK.json').exists():
        status('ALREADY_LOCKED')
        return
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    while True:
        rc=subprocess.call([sys.executable,'-B','-u','code/protocol.py'])
        if (R/'STOP.json').exists():raise SystemExit(1)
        if not rc:break
        err=read(TMP/'prepare_error.json')
        recover('prepare/'+err['kind'],err['detail'],'CPU')
    with acquire() as devices:
        write('DEVICES.json',devices)
        supervise(devices)
    write(TMP/'released.json',dict(time=now(),lock=sha(R/'GENERATION_LOCK.json'),released=True))
    status('ALL_GPU_RELEASED')
if __name__=='__main__':guard(launch,'supervisor')
