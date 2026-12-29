"""Exclusive CD100 generation with checkpointed worker journals."""
from safety import *
from protocol import ARMS,SEEDS
from collections import Counter
import subprocess,signal
from lease32 import lease,monitor,Busy
def submit(p,w,d,gate=False):
    card=w[1]
    env=dict(os.environ,PANEL=p,CARD=card,M25_WORKER=w,CUDA_VISIBLE_DEVICES=d['uuid'],
             CAP_MIB=str(d['cap_each_MiB']),GATE_ONLY=str(int(gate)),U1_INFERENCE='1',
             U1_MODEL=MODEL.name,OUT=str(TMP/('engine_'+w)))
    for path in [TMP/(w+'_error.json'),TMP/(w+'.ready')]:
        if path.exists():path.replace(TMP/(path.name+'.'+str(time.time_ns())))
    with (R/'logs'/('gate.log' if gate else w+'.log')).open('a') as log:
        proc=subprocess.Popen([sys.executable,'-B','-u','code/infer.py'],env=env,stdout=log,stderr=log)
    status('GATE' if gate else 'START',worker=w,card=card,pid_worker=proc.pid)
    return proc
def retry(w,rc):
    if (R/'STOP.json').exists():raise SystemExit(1)
    p=TMP/(w+'_error.json')
    e=read(p) if p.is_file() else dict(kind='worker_exit',detail='exit '+str(rc))
    status('RECOVERY',worker=w,kind=e['kind'])
    n=recover(w+'/'+e['kind'],e['detail'],w)
    if e['kind'] not in ('RuntimeError','OutOfMemoryError','worker_exit','OSError','TimeoutError','BrokenPipeError'):
        raise SystemExit(75)
    time.sleep(6*n)
def panel(group,info):
    folder=TMP/('slots_'+group)
    folder.mkdir(exist_ok=True)
    live={}
    def start(w):live[w]=submit(group,w,info[w[1]])
    def ready(w,proc):
        p=TMP/(w+'.ready')
        return p.is_file() and read(p)['pid']==proc.pid
    try:
        for card,x in info.items():
            for j in range(x['workers']):start(group+card+'_'+str(j))
        while live:
            if (R/'STOP.json').exists():raise SystemExit(1)
            for w,proc in list(live.items()):
                rc=proc.poll()
                if rc is None:continue
                del live[w]
                if rc:
                    retry(w,rc)
                    start(w)
            if group=='C' and live and all(ready(w,p) for w,p in live.items()):break
            time.sleep(3)
            monitor(info)
        count=Counter()
        files={}
        for s in range(1000):
            x=read(folder/f'{s:04}.done')
            check(x['config']==sha(R/'CONFIG.json'),'slot config')
            count[x['worker']]+=1
            files.update(x['hashes'])
        check(len(files)==(2000 if group=='B' else 3000),'journal coverage')
        audits={k:read(TMP/('audit_'+k+'.json')) for k in count}
        check(all(x['loads']==[MODEL.name] and (group!='C' or 'R1' in x['hooks']) for x in audits.values()),'load audit')
        write(TMP/('audit_'+group+'.json'),dict(loads=[MODEL.name],hooks=next(iter(audits.values()))['hooks'],
              workers=audits,counts=count))
        write(TMP/(group+'_done.json'),dict(files=files,config=sha(R/'CONFIG.json'),model=MODEL_SHA))
        status('PANEL_DONE',panel=group,counts=count)
        if group=='C':
            lock_generation()
            for proc in live.values():proc.wait(timeout=60)
    finally:
        for p in live.values():
            if p.poll() is None:p.terminate()
        for p in live.values():p.wait()
def lock_generation():
    cfg=read('CONFIG.json')
    slots=[]
    largest=0.
    nfiles=0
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
                rec=dict(arm=f'{panel}_B1_{m}_D2',slot=s,id=s//10,seed=SEEDS[s%10],decision_sha=sha(p))
                if panel=='C':rec['proposal_sha']=sha(folder/'proposal.json')
                for d,row in doc['results'].items():
                    o=row['output']
                    f=row['files'].get('full')
                    if o['success']:check(f is not None,'missing accepted molecule')
                    for field in row['files'].values():
                        fixed(TMP/field['path'],field['sha256'])
                        check(field['writeback_A']<1e-12,'unverified world molecule')
                        largest=max(largest,field['writeback_A'])
                        nfiles+=1
                    rec[d]=dict(status=o['status'],success=o['success'],strict=o['strict'],
                                world_sha256=f['sha256'] if f else None)
                slots.append(rec)
    check(len(slots)==4000 and len(set((v['arm'],v['slot']) for v in slots))==4000,'slot coverage')
    fixed(MODEL,MODEL_SHA)
    if (R/'STOP.json').is_file():raise SystemExit(1)
    write('GENERATION_LOCK_CD100.json',dict(time=now(),checkpoint=MODEL_SHA,config=sha(R/'CONFIG.json'),
        gate=sha(R/'VERIFY.json'),workers=audits,journals=receipts,slots=slots,max_writeback_A=largest,world_files=nfiles,
        code={k:sha(R/'code'/k) for k in ['gpu.sh','env.sh','launch.py','infer.py','protocol.py','safety.py','pool.py','generate.sh','network.py','lease32.py','pb_index.py','locked.py','cases32.py']}))
    status('SEALED',slots=len(slots),digest=sha(R/'GENERATION_LOCK_CD100.json'))
def launch():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and not PANEL,'CPU supervisor')
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    if not (R/'RECOVERY.json').exists():write('RECOVERY.json',[])
    check(not (R/'GENERATION_LOCK_CD100.json').exists(),'already sealed')
    fixed(MODEL,MODEL_SHA)
    subprocess.run([sys.executable,'-B','-u','code/protocol.py'],check=True)
    plans={}
    for arm in ARMS:
        subprocess.run([sys.executable,'-B','-u','code/infer.py'],check=True,env=dict(os.environ,PANEL=arm[0],TEST_ARM=arm))
        plans[arm]=read(TMP/(arm+'.hooks'))
    pin(TMP/'hook_tests.json',plans)
    code={k:sha(R/'code'/k) for k in ['gpu.sh','env.sh','launch.py','infer.py','protocol.py','safety.py','pool.py','generate.sh','network.py','lease32.py','pb_index.py','locked.py','cases32.py']}
    pin(TMP/'generation_code.json',code)
    while True:
        try:
            with lease('CD100') as info:
                first=next(iter(info))
                w='B'+first+'_0'
                while not (R/'VERIFY.json').exists():
                    proc=submit('B',w,info[first],True)
                    rc=proc.wait()
                    if rc:retry(w,rc)
                check(read('VERIFY.json')['passed'] and read('VERIFY.json')['code']==code,'Gate-0')
                for p in 'BC':
                    if p=='B' and (TMP/'B_done.json').is_file():continue
                    panel(p,info)
            break
        except Busy as e:
            status('FOREIGN_GPU_YIELD',physical=str(e))
            if (R/'GENERATION_LOCK_CD100.json').exists():break
    write(TMP/'cd_released.json',dict(time=now(),lock=sha(R/'GENERATION_LOCK_CD100.json'),released=True))
    subprocess.run([sys.executable,'-Bu','code/cases32.py'],check=True)
    status('CD_FINALIZED')
if __name__=='__main__':guard(launch,'supervisor')
