from safety import *
import subprocess,contextlib
def query(q,*args):
    return subprocess.check_output(['nvidia-smi',*args,'--query-'+q,'--format=csv,noheader,nounits'],text=True).strip()
def apps(u):return set(query('compute-apps=pid','-i',u).splitlines())
def candidates():
    for line in query('gpu=index,uuid,name,memory.total,memory.used,utilization.gpu').splitlines():
        i,u,g,m,busy,util=line.split(', ')
        if 'A100' in g and '80GB' in g and int(m)>=80000 and int(busy)<10 and int(util)==0 and not apps(u):yield i,u
def paths(i,u):return [LOCKS/f'gpu_{s}.lock' for s in (i,u)]
def owner():
    u=os.environ['CUDA_VISIBLE_DEVICES']
    for p in paths(os.environ['CARD'],u):
        d=read(p)
        check(d['uuid']==u and d['pid']==int(os.environ['PARENT34']) and d['task']==R.name,'lost GPU lock')
@contextlib.contextmanager
def acquire():
    held=[]
    cards={}
    try:
        while not cards:
            for i,u in candidates():
                if any(p.exists() for p in paths(i,u)):continue
                try:
                    for p in paths(i,u):
                        with p.open('x') as f:
                            held.append((p,os.fstat(f.fileno()).st_ino))
                            json.dump(dict(uuid=u,physical=i,task=R.name,pid=os.getpid()),f)
                except FileExistsError:continue
                if (i,u) in candidates():cards[i]=u
            if not cards:time.sleep(15)
        yield cards
    finally:
        for p,ino in held:
            if p.exists() and p.stat().st_ino==ino:p.unlink()
def run(cards,phase,count,log):
    children=[]
    try:
        for j in range(count):
            for i,u in cards.items():
                env=dict(os.environ,CARD=i,CUDA_VISIBLE_DEVICES=u,PARENT34=str(os.getpid()),OUT=str(TMP/f'engine_{phase}_{i}_{j}'))
                children.append(subprocess.Popen([sys.executable,'-Bu','code/worker.py',phase],env=env,stdout=log,stderr=subprocess.STDOUT))
        ids={str(p.pid) for p in children}
        status('START',phase=phase,devices=cards,pids=sorted(ids))
        while True:
            check(all(p.poll() in (0,None) for p in children),'worker failed '+phase)
            if all(p.poll()==0 for p in children):break
            for u in cards.values():check(not apps(u)-ids,'external GPU use')
            time.sleep(4)
    finally:
        for p in children:
            if p.poll() is None:p.terminate()
        for p in children:p.wait()
    status('COMPLETE',phase=phase)

def main():
    check(not os.environ['CUDA_VISIBLE_DEVICES'] and not (R/'FINAL_CHECKS.json').exists(),'launch')
    fixed(START,W_SHA)
    plan=read(BL/'plan.json')
    check(plan['initial_archive_min_A']>.1 and len(plan['receptors'])==307,'inputs')
    root=BL/'queue'
    devices=read('DEVICES.json') if (R/'DEVICES.json').exists() else dict(META,leases=[])
    with acquire() as cards,(TMP/'logs/gpu.log').open('a') as log:
        lease=dict(cards=cards,start=time.time())
        devices['leases'].append(lease)
        write('DEVICES.json',devices)
        run(cards,'gate',1,log)
        g=[read(root/'gate'/f'{i}.json') for i in range(22)]
        check(Counter(x['job']['panel'] for x in g[:20])=={'B':10,'C':10},'CD gate')
        check(len(set(k for x in g[20:] for k,s in x['job']))==10,'PB replay')
        gate=dict(plan,cd_main_replay=g[:20],pb_replay=g[20:],landlock_read_file=True,ref_sdf_probe='EACCES',passed=True)
        write('GATE0.json',gate)
        for phase,n,total in [('cd',3,2000),('pb',1,655)]:
            if phase=='cd' and (TMP/'cd_complete.json').exists():
                old=read(TMP/'cd_complete.json')['hashes']
                check(len(old)==total,'CD coverage')
                for i,h in enumerate(old):
                    path=root/phase/f'{i}.json'
                    fixed(path,h)
                    lock=read(path)
                    r=lock['job']
                    fixed(CD/'slots'/r['panel']/str(r['slot'])/'summary.json',lock['output'])
                status('REUSE_CD',verified=total)
                continue
            if phase=='pb':
                check(all((loc(k,s)/'meta.json').exists() for k in plan['receptors'] for s in range(20,40)),'extended inputs')
            run(cards,phase,n,log)
            receipts=[sha(root/phase/f'{i}.json') for i in range(total)]
            write(TMP/(phase+'_complete.json'),dict(seconds=time.time()-lease['start'],tasks=total,hashes=receipts))
        lease['end']=time.time()
        write('DEVICES.json',devices)
    status('RELEASED')
from collections import Counter
if __name__=='__main__':main()
