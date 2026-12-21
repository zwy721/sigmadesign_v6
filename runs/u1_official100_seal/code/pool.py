"""Slot-level task parallelism for C. A slot belongs to exactly one OS file lock.
No process sees a second CUDA device. GPU 3 joins after B, GPU 4 can join independently.
"""
from safety import *
from runtime import free,cards,busy
import subprocess,signal
from collections import Counter
T=TMP/'team'
N=3
def claim():
    for s in range(1000):
        if (R/'STOP.json').exists():raise SystemExit(1)
        if (T/f'{s:04}.done').exists():continue
        with (T/f'{s:04}.lock').open('a') as f:
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if not (T/f'{s:04}.done').exists():yield s
def commit(s,journal):
    p=T/f'{s:04}.done'
    check(not p.exists() and len(journal)==3 and all(k.startswith(f'C/{s:04}/') for k in journal),'disjoint writers')
    write(p,dict(worker=WORKER,hashes=journal))
def worker_group(card,uid):
    T.mkdir(exist_ok=True)
    workers={}
    def run(w):
        env=dict(os.environ,PANEL='C',CARD=card,CUDA_VISIBLE_DEVICES=uid,
                 U1_INFERENCE='1',U1_MODEL=MODEL.name,U1_CPU_DISPATCH_ID=w,OUT=str(T/('engine_'+w)))
        env['OUT']=str(TMP/('engine_'+w))
        with (R/'logs'/(w+'.log')).open('a') as stream:
            workers[w]=subprocess.Popen([sys.executable,'-B','-u','code/infer.py'],env=env,stdout=stream,stderr=stream)
        write(T/('pids_'+card+'.json'),[p.pid for p in workers.values()])
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    try:
        for j in range(N):run('C'+card+'_'+str(j))
        print('C workers',card,uid,read(T/('pids_'+card+'.json')),flush=True)
        while workers:
            if (R/'STOP.json').exists():raise SystemExit(1)
            for w,proc in list(workers.items()):
                rc=proc.poll()
                if rc is None:continue
                if (R/'STOP.json').exists():raise SystemExit(1)
                if rc:
                    error=TMP/(w+'_error.json')
                    detail=read(error) if error.is_file() else dict(kind='exit',detail=str(rc))
                    recover('C/'+detail['kind'],detail['detail'],w)
                    run(w)
                else:del workers[w]
            time.sleep(1)
    finally:
        for p in workers.values():
            if p.poll() is None:p.terminate()
        for p in workers.values():p.wait()
    check(not any(u==uid for u,p in busy()),'panel still running')
    write(T/('finished_'+card+'.json'),dict(uuid=uid,time=now()))
def lead():
    card=os.environ['CARD']
    uid=os.environ['CUDA_VISIBLE_DEVICES']
    worker_group(card,uid)
    if (T/'helper4.json').is_file() and card!='4':
        while not (T/'finished_4.json').exists():
            if (R/'STOP.json').exists():raise SystemExit(1)
            if not (LOCKS/'gpu_4.lock').exists():break
            time.sleep(1)
    if not all((T/f'{i:04}.done').is_file() for i in range(1000)):
        worker_group(card,uid)
    count=Counter()
    files={}
    for s in range(1000):
        row=read(T/f'{s:04}.done')
        count[row['worker']]+=1
        files.update(row['hashes'])
    check(len(files)==3000,'panel C coverage')
    audit={k:read(TMP/('audit_'+k+'.json')) for k in count}
    check(all(x['loads']==[MODEL.name] and 'R1' in x['hooks'] for x in audit.values()),'C worker isolation')
    info=dict(loads=[MODEL.name],hooks=hook_test(),uuid=uid,workers=audit,counts=count,pool_sha=sha(R/'code/pool.py'))
    write(TMP/'audit_C.json',info)
    write(TMP/'C_done.json',dict(config=sha(R/'CONFIG.json'),model=MODEL_SHA,files=files))
    status('PANEL_DONE',panel='C',counts=count)
def helper():
    check(PANEL=='C' and not WORKER and not os.environ['CUDA_VISIBLE_DEVICES'],'helper preconditions')
    dev=read('DEVICES.json')
    check(len(dev)==1 and dev[0]['physical']=='3' and read(LOCKS/'gpu_3.lock')==dev[0],'primary GPU lock')
    check(read('UNIT_TESTS.json')['passed'] and not (R/'GENERATION_LOCK.json').exists(),'gate')
    T.mkdir(exist_ok=True)
    r=next(x for x in cards() if x[0]=='4')
    if not free(r):
        print('GPU 4 is occupied. Preserve the primary worker.',flush=True)
        return
    p=LOCKS/'gpu_4.lock'
    try:fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    except FileExistsError:return
    info=dict(physical='4',name=r[1],uuid=r[2],free_MiB=int(r[4]),pid=os.getpid(),task=R.name,time=now())
    with os.fdopen(fd,'w') as f:
        ino=os.fstat(f.fileno()).st_ino
        json.dump(info,f)
    try:
        if not free(next(x for x in cards() if x[0]=='4')):return
        write(T/'helper4.json',info)
        write('DEVICE_4.json',info)
        worker_group('4',r[2])
        while not (R/'GENERATION_LOCK.json').is_file():
            if (R/'STOP.json').exists() or not (LOCKS/'gpu_3.lock').exists():raise SystemExit(1)
            time.sleep(1)
    finally:
        if p.exists() and p.stat().st_ino==ino:p.unlink()
    write(T/'released4.json',dict(time=now(),generation_lock=sha(R/'GENERATION_LOCK.json')))
    print('GPU 4 released',flush=True)
if __name__=='__main__':guard(helper,'helper4')
